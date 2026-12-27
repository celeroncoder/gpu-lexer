import assert from "node:assert/strict";
import test from "node:test";

import { encodeSource } from "../src/gpu.js";
import { prepareTreeSource, releaseTreePrepared } from "../src/prepare-tree.js";
import { spansFromRanges, spansFromStarts } from "../src/spans.js";
import {
  runtimeTreeFeatureLayout, treeFeatureLayout, unreachableTreeFeatureRows,
} from "../src/tree-features.js";

test("simple tree parts keep words, spaces and CRLF but split every symbol", () => {
  const source = "wsl:${fp}\r\n café++";
  const prepared = prepareTreeSource(source);
  try {
    const [, ranges, streams, tokenCount] = prepared;
    const parts = Array.from({ length: tokenCount }, (_, index) =>
      source.slice(ranges[index * 2], ranges[index * 2 + 1]));
    assert.deepEqual(parts,
      ["wsl", ":", "$", "{", "fp", "}", "\r\n", " ", "café", "+", "+"]);
    assert.equal(parts.join(""), source);
    assert.deepEqual([...streams], [0, tokenCount]);
  } finally {
    releaseTreePrepared(prepared);
  }
});

test("non-ASCII spelling is normalized without changing source ranges", () => {
  const first = prepareTreeSource("café");
  const second = prepareTreeSource("caf_");
  try {
    assert.deepEqual(first[0], second[0]);
    assert.deepEqual([...first[1]], [0, 4]);
  } finally {
    releaseTreePrepared(first);
    releaseTreePrepared(second);
  }
});

test("sources reach the GPU as one byte for each code unit", () => {
  const encoder = new TextEncoder();
  const encode = (source) => {
    const bytes = new Uint8Array(source.length);
    encodeSource(encoder, source, bytes);
    return String.fromCharCode(...bytes);
  };
  const ascii = String.fromCharCode(...new Uint8Array(128).keys());
  assert.equal(encode(ascii), ascii);
  assert.equal(encode("caf\u00e9 = \u6f22\u5b57;"), "caf_ = __;");
  // A pair of surrogates is two code units, and a lone one is still one.
  assert.equal(encode("a\u{1f600}b\ud800c\udc00"), "a__b_c_");
  // UTF-8 may fill the bytes before the source ends.
  assert.equal(encode("\u00e9\u00e9ab"), "__ab");
});

test("spans from part starts match spans from ranges, whole or in chunks", () => {
  const sources = ["let total = 10 + 20;\r\n", "x", `${" ".repeat(90)}a${"+".repeat(70)}b`, "word ".repeat(60)];
  const blockParts = 32;
  const streams = [];
  const bits = [];
  const ranges = [];
  let units = 0;
  let blocks = 0;
  for (const source of sources) {
    const prepared = prepareTreeSource(source);
    const own = [...prepared[1]];
    releaseTreePrepared(prepared);
    streams.push(Uint32Array.of(units, units + source.length, 0, own.length / 2, blocks, Math.ceil(own.length / 64), 0, 0));
    for (let part = 0; part < own.length; part += 2) bits.push(units + own[part]);
    ranges.push(Uint32Array.from(own));
    units += source.length + 32 & -32;
    blocks += Math.ceil(own.length / 64);
  }
  const starts = new Int32Array(units / 32);
  for (const bit of bits) starts[bit >> 5] |= 1 << bit;
  // Classes and confidence levels that repeat, so spans cross blocks and chunks.
  const labels = Uint8Array.from({ length: blocks * blockParts }, (_, part) => (part >> 3) % 9 | (part % 7 + 9) << 4);
  for (const [index, stream] of streams.entries()) {
    const own = labels.slice(stream[4] * blockParts, (stream[4] + stream[5]) * blockParts);
    const expected = spansFromRanges(ranges[index], new Uint32Array(own.buffer));
    assert.equal(expected.at(-1).end, sources[index].length);
    for (const size of [1, 2, 3, 100]) {
      let state;
      for (let from = stream[4]; from < stream[4] + stream[5]; from += size) {
        const to = Math.min(from + size, stream[4] + stream[5]);
        state = spansFromStarts(starts, labels.subarray(from * blockParts), stream, from, to, state);
      }
      assert.deepEqual(state.spans, expected, `source ${index}, ${size} blocks at a time`);
    }
  }
});

test("runtime features omit only unreachable pair sentinel rows", () => {
  const training = treeFeatureLayout();
  const runtime = runtimeTreeFeatureLayout();
  assert.deepEqual(unreachableTreeFeatureRows(), [659, 674, 675, 690, 691, 723]);
  assert.equal(runtime.inputSize, training.inputSize - 6);
  assert.equal(runtime.previousPair, 659);
  assert.equal(runtime.nextPair, 673);
  assert.equal(runtime.previousSymbolPair, 687);
  assert.equal(runtime.nextSymbolPair, 718);
});
