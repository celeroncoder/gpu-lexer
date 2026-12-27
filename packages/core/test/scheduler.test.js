import assert from "node:assert/strict";
import test from "node:test";

import { createInspectableRuntime as createRuntime } from "../src/inspect.js";
import { prepareTreeSource, releaseTreePrepared } from "../src/prepare-tree.js";

const syntax = { number: 3, keyword: 4, operator: 8 };
const BLOCK_PARTS = 32;

// What the GPU finds in the sources: where their parts start, their table, and each part's text by its
// place among the labels, where a source starts on a block.
function layOut(sources) {
  const table = new Uint32Array(sources.length * 8);
  const parts = [];
  const bits = [];
  let units = 0;
  for (const [index, source] of sources.entries()) {
    const prepared = prepareTreeSource(source);
    const [, ranges, , count] = prepared;
    const block = parts.length / BLOCK_PARTS;
    table.set([units, units + source.length, bits.length, count, block, Math.ceil(count / BLOCK_PARTS)], index * 8);
    for (let part = 0; part < count; part++) {
      bits.push(units + ranges[part * 2]);
      parts.push(source.slice(ranges[part * 2], ranges[part * 2 + 1]));
    }
    releaseTreePrepared(prepared);
    while (parts.length % BLOCK_PARTS) parts.push("");
    units += source.length + 32 & -32;
  }
  const starts = new Int32Array(units / 32);
  for (const bit of bits) starts[bit >> 5] |= 1 << bit;
  return { starts, table, parts, blocks: parts.length / BLOCK_PARTS };
}

const classOf = (text) => /^\d/.test(text) ? syntax.number : /^[^\w\s]/.test(text) ? syntax.operator : 0;

function createTestRuntime(runOverride) {
  const calls = [];
  const run = runOverride ?? (async (sources, consume) => {
    calls.push(sources);
    const { starts, table, parts, blocks } = layOut(sources);
    consume(starts, Uint8Array.from(parts, classOf), table, 0, blocks);
  });
  return { runtime: createRuntime({ run }), calls };
}

test("concurrent requests are coalesced into one tree runner call", async () => {
  const { runtime, calls } = createTestRuntime();
  const results = await Promise.all([runtime.parse("a + 1"), runtime.parse("b * 2")]);
  assert.deepEqual(calls, [["a + 1", "b * 2"]]);
  assert.deepEqual(results.map((spans) => spans.at(-1).end), [5, 5]);
});

test("a single request reaches the runner alone", async () => {
  const { runtime, calls } = createTestRuntime();
  await runtime.parse("const answer = 42");
  assert.deepEqual(calls, [["const answer = 42"]]);
});

test("mapped labels are consumed synchronously inside the runner callback", async () => {
  let consumed = false;
  const { runtime } = createTestRuntime(async (sources, consume) => {
    const { starts, table } = layOut(sources);
    const labels = Uint8Array.of(syntax.keyword);
    consume(starts, labels, table, 0, 1);
    // The buffer behind the labels is unmapped as soon as the callback returns.
    labels.fill(0);
    consumed = true;
  });
  const spans = await runtime.parse("value");
  assert.equal(consumed, true);
  assert.equal(spans[0].type, "keyword");
});

test("labels that arrive in chunks rebuild the same spans as labels that arrive whole", async () => {
  const sources = ["let total = 10 + 20 + 30; ".repeat(12), "x", "a   +   b * 42 - c / 7 + d\n".repeat(9), "9 ".repeat(80)];
  // Lower the confidence of some parts so that merged spans carry a minimum across chunks.
  const label = (text, part) => classOf(text) | (part % 5 === 0 ? 6 : 15) << 4;
  const chunkedBy = (size) => createTestRuntime(async (batch, consume) => {
    const { starts, table, parts, blocks } = layOut(batch);
    const labels = Uint8Array.from(parts, label);
    for (let from = 0; from < blocks; from += size) {
      const to = Math.min(blocks, from + size);
      consume(starts, labels.slice(from * BLOCK_PARTS, to * BLOCK_PARTS), table, from, to);
    }
  });
  const parseAll = ({ runtime }) => Promise.all(sources.map((source) => runtime.parse(source)));
  const expected = await parseAll(chunkedBy(1000));
  assert.deepEqual(expected.map((spans) => spans.at(-1).end), sources.map(({ length }) => length));
  // Chunk boundaries fall inside requests, between them, and inside merged spans.
  for (const size of [1, 2, 3, 5]) assert.deepEqual(await parseAll(chunkedBy(size)), expected, `size ${size}`);
  assert.ok(expected[0].some((span) => span.confidence < 1));
});

test("parsing reconstructs merged source spans", async () => {
  const source = "value + 42";
  const { runtime } = createTestRuntime();
  const spans = await runtime.parse(source);
  assert.deepEqual(Object.keys(spans[0]), ["type", "start", "end", "confidence"]);
  assert.equal(spans.map((span) => source.slice(span.start, span.end)).join(""), source);
  assert.deepEqual(spans.map((span) => span.type), ["plain", "operator", "plain", "number"]);
});

test("a span reports the lowest confidence level among its merged parts", async () => {
  // "a b + c": words a, b at levels 15 and 9, operator at 3, word c at 15;
  // whitespace reports the top level and must not lower a span.
  const levels = { a: 15, b: 9, "+": 3, c: 15 };
  const source = "a b + c";
  const { runtime } = createTestRuntime(async (sources, consume) => {
    const { starts, table, parts, blocks } = layOut(sources);
    assert.deepEqual(parts.slice(0, 7), ["a", " ", "b", " ", "+", " ", "c"]);
    const labels = Uint8Array.from(parts, (text) => (text === "+" ? syntax.operator : 0) | (levels[text] ?? 15) << 4);
    consume(starts, labels, table, 0, blocks);
  });
  assert.deepEqual(await runtime.parse(source), [
    { type: "plain", start: 0, end: 4, confidence: 10 / 16 },
    { type: "operator", start: 4, end: 5, confidence: 4 / 16 },
    { type: "plain", start: 5, end: 7, confidence: 1 },
  ]);
});

test("the public module exports only parse", async () => {
  assert.deepEqual(Object.keys(await import("../src/index.js")), ["parse"]);
});

test("requests queued during a dispatch are flushed next", async () => {
  let releaseFirst;
  const firstRun = new Promise((resolve) => { releaseFirst = resolve; });
  let calls = 0;
  const { runtime } = createTestRuntime(async (sources, consume) => {
    calls += 1;
    if (calls === 1) await firstRun;
    const { starts, table, parts, blocks } = layOut(sources);
    consume(starts, new Uint8Array(parts.length), table, 0, blocks);
  });
  const first = runtime.parse("first");
  await new Promise((resolve) => queueMicrotask(resolve));
  const second = runtime.parse("second");
  releaseFirst();
  await Promise.all([first, second]);
  assert.equal(calls, 2);
});
