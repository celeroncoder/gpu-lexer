import assert from "node:assert/strict";
import test from "node:test";
import { initialize, validate } from "wgslender";

import { promotedModel } from "../src/model.generated.js";
import { SYMBOL_PAIRS } from "../src/prepare-tree.js";
import { TREE_ENTRY_POINTS, TREE_PASSES, TREE_SHADER } from "../src/shader.min.generated.js";
import { createTreeShader } from "../src/tree-shader.js";

const entries = [
  "mark", "arrange", "describe", "local_states", "scan_blocks", "scan_prefixes",
  "mix_states", "tree_global", "tree_down", "classify",
];

test("the active tree architecture and generated shader compile", async () => {
  await initialize();
  const source = createTreeShader(promotedModel);
  for (const entry of entries) assert.match(source, new RegExp(`fn ${entry}\\(`));
  assert.equal(validate(source).valid, true);
  assert.equal(TREE_ENTRY_POINTS.length, entries.length);
  for (const entry of TREE_ENTRY_POINTS) assert.match(TREE_SHADER, new RegExp(`fn ${entry}\\(`));
  assert.equal(validate(TREE_SHADER).valid, true);
  // One shader serves every device, so labels do not depend on optional features.
  assert.doesNotMatch(TREE_SHADER, /enable |f16>|:f16/);
});

test("each pass compiles from only the lines it needs", async () => {
  await initialize();
  const lines = TREE_SHADER.split("\n");
  const passes = TREE_PASSES.split(" ");
  assert.equal(passes.length, lines.length);
  for (const entry of TREE_ENTRY_POINTS) {
    const code = lines.filter((_, line) => passes[line].includes(entry)).join("");
    assert.equal(validate(code).valid, true);
    assert.deepEqual([...code.matchAll(/@compute[^{]*?fn (\w+)\(/g)].map(([, name]) => name), [entry]);
  }
  // WGSL's own matrices make Metal compile a pass 12 ms longer.
  assert.doesNotMatch(TREE_SHADER, /mat\dx\d/);
});

test("the shader looks up every symbol pair", () => {
  const source = createTreeShader(promotedModel);
  const slots = /const PAIRS = array<u32, 16>\(([^)]*)\)/.exec(source)[1].split(", ").map(Number);
  const multiplier = Number(/PAIRS\[\(\(pair \* (\d+)u\) >> 10u\) & 15u\]/.exec(source)[1]);
  for (const [index, pair] of SYMBOL_PAIRS.entries()) {
    const characters = pair.charCodeAt(0) << 8 | pair.charCodeAt(1);
    assert.equal(slots[characters * multiplier >> 10 & 15], characters << 4 | index + 1, pair);
  }
  assert.equal(slots.filter(Boolean).length, SYMBOL_PAIRS.length);
});

test("obsolete tree formats are rejected", () => {
  assert.throws(() => createTreeShader({ ...promotedModel, formatVersion: 8 }), /incompatible/);
});
