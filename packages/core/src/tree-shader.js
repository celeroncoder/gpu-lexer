import { TREE_HIDDEN_SIZE } from "./constants.js";
import { runtimeTensorLayout, validTreeContext } from "./model-layout.js";
import { SYMBOL_PAIRS } from "./prepare-tree.js";
import {
  TREE_SECONDARY_HASH_BUCKETS, TREE_SYMBOL_PAIR_BUCKETS,
  isTreeFeatureVersion, runtimeTreeFeatureLayout, treeInputSize, treeScaleBuckets,
} from "./tree-features.js";

const BLOCK = 32;
const HIDDEN = TREE_HIDDEN_SIZE;
// States are vectors of four channels, QUADS of them for each part or tree node.
const QUADS = HIDDEN / 4;
// One thread for each vector of 16 parts, in passes that work on one block.
const LANES = QUADS * 16;
// A thread of the classifier computes four units for eight parts, so that every weight load serves all of them.
const SHARED = 8;
// Multiplier of a hash that sends every symbol pair to a different one of 16 slots.
const PAIR_HASH = 2473;
// The longest run of blocks that a thread of scan_prefixes reduces by itself.
const MAX_RUN = 32;
// The scan of the source works on this many words of 32 code units at a time.
export const SEGMENT_WORDS = 256;

export function createTreeShader(model) {
  const hidden = model.hiddenSize;
  const classifier = model.architecture.classifierDimensions;
  const auxiliary = model.architecture.auxiliaryStates.length;
  const outputs = model.outputSize;
  const hashBuckets = model.architecture.lexemeHashBuckets ?? 128;
  const featureVersion = model.featureVersion;
  const scaleBuckets = model.architecture.scaleBuckets;
  const feature = runtimeTreeFeatureLayout(hashBuckets, featureVersion);
  if (!validTreeContext(model) || model.model !== "hierarchical-tree" ||
      !isTreeFeatureVersion(featureVersion) || model.inputSize !== treeInputSize(hashBuckets, featureVersion) ||
      hidden !== HIDDEN || classifier < 1 || classifier > 256 ||
      model.architecture.tree !== "scale-aware-butterfly-binary" ||
      model.architecture.blockParts !== BLOCK || scaleBuckets !== treeScaleBuckets(featureVersion) ||
      (featureVersion >= 3 &&
        (model.architecture.secondaryLexemeHashBuckets !== TREE_SECONDARY_HASH_BUCKETS ||
         model.architecture.neighborSymbolHashBuckets !== TREE_SYMBOL_PAIR_BUCKETS))) {
    throw new Error("promoted hierarchical-tree model is incompatible with this runtime");
  }
  // Matrices are addressed by 4 by 4 tile, and vectors by vec4.
  const constants = runtimeTensorLayout(model).map(({ name, offset, scale, matrix }) => {
    const constant = name.replace(/[A-Z]/g, "_$&").toUpperCase();
    return matrix
      ? `const ${constant} = ${offset / 16}u;\nconst ${constant}_SCALE = f32(${Math.fround(scale)});`
      : `const ${constant} = ${offset / 4}u;`;
  }).join("\n");
  const inputQuads = QUADS * 2 + auxiliary / 4;
  const unitQuads = classifier / 4;
  const scoreQuads = Math.ceil(outputs / 4);
  const eight = Array.from({ length: SHARED }, (_, index) => index);
  // Each pair has a slot of its own, with its characters and its code. A test checks that none collide.
  const pairs = new Uint32Array(16);
  for (const [index, pair] of SYMBOL_PAIRS.entries()) {
    const characters = pair.charCodeAt(0) << 8 | pair.charCodeAt(1);
    pairs[characters * PAIR_HASH >> 10 & 15] = characters << 4 | index + 1;
  }
  const classifierLanes = Math.max(64, classifier);
  // Adds a row of the embeddings to one half of the sums.
  const add = (sums, row) => `{ let row = FEATURE_EMBEDDING + (${row}); ${sums} += vec4<u32>(matrices[row][half * 2u], matrices[row][half * 2u + 1u]); }`;
  const hashFeatures = `
  if ((packed & 3u) == 0u) {
    ${add("low", `${feature.primaryHash}u + ((packed >> 19u) & ${Math.min(255, hashBuckets - 1)}u)`)} rows++;${featureVersion >= 3 ? `
    ${add("low", `${feature.secondaryHash}u + ((context >> 15u) & 127u)`)} rows++;` : ""}
  }`;
  const symbolPairFeatures = `
  let previous_symbol_pair = (context >> 22u) & 31u;
  let next_symbol_pair = context >> 27u;
  if (previous_symbol_pair != 0u) { ${add("high", `${feature.previousSymbolPair - 1}u + previous_symbol_pair`)} rows++; }
  if (next_symbol_pair != 0u) { ${add("high", `${feature.nextSymbolPair - 1}u + next_symbol_pair`)} rows++; }`;
  const four = eight.slice(0, 4);

  return /* wgsl */ `
struct Params { words: u32, stream_count: u32, block_capacity: u32, chunk: u32, chunk_count: u32, }
// Each source is a stream. The host sets where its text starts and ends, and arrange() the rest. Part
// first_part + n of the text is part 32 * block_start + n: the parts of a stream start on a block.
struct TreeStream {
  text_start: u32, text_end: u32, first_part: u32, part_count: u32,
  block_start: u32, block_count: u32, tree_offset: u32, tree_power: u32,
}
// Sources as bytes: ASCII as it is, 95 for every other code unit, and 255 between sources.
@group(0) @binding(0) var<storage, read> text: array<u32>;
// A bit for each code unit that starts a part, then for each 32 of them the parts before them in their segment.
@group(0) @binding(1) var<storage, read_write> starts: array<u32>;
// The parts before each segment.
@group(0) @binding(2) var<storage, read_write> segments: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read_write> stream_table: array<TreeStream>;
// Workgroups for the passes over all blocks, then for those over a chunk of them.
@group(0) @binding(5) var<storage, read_write> dispatches: array<u32, 6>;
@group(0) @binding(6) var<storage, read_write> features: array<vec2<u32>>;
// For each block a bit for each part that is not whitespace, and the stream.
@group(0) @binding(7) var<storage, read_write> block_table: array<array<atomic<u32>, 2>>;
// Integer weights, which 16 bits hold exactly, in 4 by 4 tiles. Products are scaled after they are summed.
@group(0) @binding(8) var<storage, read> matrices: array<array<vec2<u32>, 4>>;
@group(0) @binding(9) var<storage, read> vectors: array<vec4<f32>>;
// Each part's local state before its tanh, then the leaf that replaces it.
@group(0) @binding(10) var<storage, read_write> leaf_states: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> tree_up_states: array<vec2<u32>>;
// First each block's affine step and incoming states, then the global tree on its way down.
@group(0) @binding(12) var<storage, read_write> scratch: array<vec4<f32>>;
// The tree context and the label of each part of the chunk being classified.
@group(0) @binding(13) var<storage, read_write> contexts: array<vec2<u32>>;
@group(0) @binding(14) var<storage, read_write> labels: array<u32>;
// The tables again, for the passes that only read them: what decides whether a barrier is reached may
// only come from memory that cannot change.
@group(0) @binding(15) var<storage, read> streams: array<TreeStream>;
@group(0) @binding(16) var<storage, read> blocks: array<vec2<u32>>;

${constants}
const NONE = 0xffffffffu;
// The most workgroups WebGPU allows along one side of a dispatch.
const WIDEST = 65535u;

// The passes over a block use these again and again, because less workgroup memory lets a GPU run more
// workgroups at a time. local_tree holds a tree of ${BLOCK * 2 - 1} nodes, or whatever the pass says.
var<workgroup> local_tree: array<vec2<u32>, ${BLOCK * 2 * QUADS}>;
// Two sets of states for a block.
var<workgroup> states: array<vec2<u32>, ${BLOCK * 2 * QUADS}>;
var<workgroup> scan_keep: array<vec4<f32>, ${BLOCK * QUADS}>;
var<workgroup> scan_sum: array<vec4<f32>, ${BLOCK * QUADS}>;
var<workgroup> classifier_inputs: array<vec2<u32>, ${BLOCK * inputQuads}>;
var<workgroup> classifier_units: array<vec2<u32>, ${BLOCK * unitQuads}>;
var<workgroup> part_counts: array<u32, ${SEGMENT_WORDS}>;

fn flat_group(id: vec3<u32>) -> u32 { return id.x + id.y * WIDEST; }
fn sigmoid(value: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-value)); }
// Four channels in 16 bits each, without the optional shader-f16 feature.
fn load(value: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(value.x), unpack2x16float(value.y)); }
fn store(value: vec4<f32>) -> vec2<u32> { return vec2<u32>(pack2x16float(value.xy), pack2x16float(value.zw)); }
// The same for channels between -1 and 1, with an error of at most 1/65534 everywhere. Halves lose more
// near 1, where most local states are.
fn load_unit(value: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16snorm(value.x), unpack2x16snorm(value.y)); }
fn store_unit(value: vec4<f32>) -> vec2<u32> { return vec2<u32>(pack2x16snorm(value.xy), pack2x16snorm(value.zw)); }
// The columns of a 4 by 4 matrix. A shader that uses WGSL's own matrices takes 12 ms longer to compile on Metal.
struct Tile { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, }
fn tile(index: u32) -> Tile {
  let value = matrices[index];
  return Tile(load(value[0]), load(value[1]), load(value[2]), load(value[3]));
}
fn apply(m: Tile, v: vec4<f32>) -> vec4<f32> { return m.a * v.x + m.b * v.y + m.c * v.z + m.d * v.w; }

${scanStages(pairs)}
struct Block { part_start: u32, part_count: u32, styled_parts: u32, stream: TreeStream, }
fn block_total() -> u32 {
  let last = streams[params.stream_count - 1u];
  return last.block_start + last.block_count;
}
fn chunk_blocks() -> u32 { return (block_total() + params.chunk_count - 1u) / params.chunk_count; }
fn styled(block: u32) -> u32 { return blocks[block].x; }
fn load_block(index: u32) -> Block {
  let stream = streams[blocks[index].y];
  let first = (index - stream.block_start) * ${BLOCK}u;
  return Block(index * ${BLOCK}u, min(${BLOCK}u, stream.part_count - first), styled(index), stream);
}

// Sums half of a part's feature embeddings into local_tree. Their weights are bytes from 0 to 31, sixteen too
// high, so a word adds four channels at once, and has room for eight rows.
fn embed(part: u32, slot: u32, half: u32) {
  let packed = features[part].x;
  let context = features[part].y;
  var low = vec4<u32>();
  var high = vec4<u32>();
  var rows = 4u;
  ${add("low", "packed & 3u")}
  ${add("low", "4u + ((packed >> 2u) & 7u)")}
  ${add("low", "12u + ((packed >> 5u) & 127u)")}
  ${add("low", "140u + ((packed >> 12u) & 127u)")}${hashBuckets ? hashFeatures : ""}
  let previous_pair = (context >> 7u) & 15u;
  let next_pair = (context >> 11u) & 15u;
  if (previous_pair != 0u) { ${add("low", `${feature.previousPair - 1}u + previous_pair`)} rows++; }
  if (next_pair != 0u) { ${add("low", `${feature.nextPair - 1}u + next_pair`)} rows++; }
  // No part has more than five flags.
  for (var flags = context & 127u; flags != 0u; flags &= flags - 1u) { ${add("high", `${feature.flags}u + firstTrailingBit(flags)`)} rows++; }${featureVersion >= 3 ? symbolPairFeatures : ""}
  let shifts = vec4<u32>(0u, 8u, 16u, 24u);
  for (var q = 0u; q < ${QUADS / 2}u; q++) {
    let sum = ((vec4<u32>(low[q]) >> shifts) & vec4<u32>(255u)) + ((vec4<u32>(high[q]) >> shifts) & vec4<u32>(255u));
    local_tree[slot * ${QUADS}u + half * ${QUADS / 2}u + q] = store(vec4<f32>(sum) - f32(rows * 16u));
  }
}

// The nearest part outside the block that is not whitespace, before or after it.
fn nearest_styled(index: u32, stream: TreeStream, after: bool) -> u32 {
  if (after) {
    for (var other = index + 1u; other < stream.block_start + stream.block_count; other++) {
      if (styled(other) != 0u) { return other * ${BLOCK}u + firstTrailingBit(styled(other)); }
    }
  } else {
    for (var other = index; other > stream.block_start; other--) {
      if (styled(other - 1u) != 0u) { return (other - 1u) * ${BLOCK}u + firstLeadingBit(styled(other - 1u)); }
    }
  }
  return NONE;
}

// The parts whose features a block needs: its own, then the two parts before the block, the two after it, and
// its nearest styled parts outside it.
fn raw_part(slot: u32, index: u32, block: Block) -> u32 {
  if (slot < ${BLOCK}u) { return select(NONE, block.part_start + slot, slot < block.part_count); }
  if (slot < ${BLOCK + 2}u) {
    return select(NONE, block.part_start + slot - ${BLOCK + 2}u, index > block.stream.block_start);
  }
  if (slot < ${BLOCK + 4}u) {
    let part = block.part_start + block.part_count + slot - ${BLOCK + 2}u;
    return select(NONE, part, part < block.stream.block_start * ${BLOCK}u + block.stream.part_count);
  }
  return nearest_styled(index, block.stream, slot == ${BLOCK + 5}u);
}

fn load_states(block: Block, lane: u32) {
  for (var at = lane; at < block.part_count * ${QUADS}u; at += ${LANES}u) {
    states[at] = leaf_states[block.part_start * ${QUADS}u + at];
  }
  workgroupBarrier();
}

// Turns the block's states into how each part moves a running state s: s += gate * (target - s). The
// gate is the sigmoid's distance from one, because 16 bits hold a small number more precisely than one
// close to one. local_tree gets the gates, then the targets.
fn find_updates(part_count: u32, lane: u32) {
  // Each thread computes four channels for two parts, so every weight load serves both.
  let first = lane / ${QUADS}u * ${QUADS * 2}u;
  let second = first + ${QUADS}u;
  let q = lane % ${QUADS}u;
  if (first < part_count * ${QUADS}u) {
    var first_input = vec4<f32>();
    var second_input = vec4<f32>();
    var first_gate = vec4<f32>();
    var second_gate = vec4<f32>();
    for (var c = 0u; c < ${QUADS}u; c++) {
      let input = tile(STATE_INPUT + q * ${QUADS}u + c);
      let gate = tile(STATE_GATE + q * ${QUADS}u + c);
      let first_state = load_unit(states[first + c]);
      let second_state = load_unit(states[second + c]);
      first_input += apply(input, first_state);
      second_input += apply(input, second_state);
      first_gate += apply(gate, first_state);
      second_gate += apply(gate, second_state);
    }
    let input_bias = vectors[STATE_INPUT_BIAS + q];
    let gate_bias = vectors[STATE_GATE_BIAS + q];
    local_tree[${BLOCK * QUADS}u + first + q] = store(tanh(first_input * STATE_INPUT_SCALE + input_bias));
    local_tree[${BLOCK * QUADS}u + second + q] = store(tanh(second_input * STATE_INPUT_SCALE + input_bias));
    local_tree[first + q] = store(sigmoid(-first_gate * STATE_GATE_SCALE - gate_bias));
    local_tree[second + q] = store(sigmoid(-second_gate * STATE_GATE_SCALE - gate_bias));
  }
  workgroupBarrier();
}

// Moves a running state past a part.
fn move_state(state: vec4<f32>, at: u32) -> vec4<f32> {
  return state + load(local_tree[at]) * (load(local_tree[${BLOCK * QUADS}u + at]) - state);
}

// Finds each part's local state, from a five-part window and the nearest styled part on either side.
@compute @workgroup_size(${LANES})
fn local_states(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= block_total()) { return; }
  let block = load_block(index);
  // Each thread sums half the channels of a part.
  if (lane < ${(BLOCK + 6) * 2}u) {
    let part = raw_part(lane / 2u, index, block);
    // Slots without a part stay zero, as workgroup memory starts out.
    if (part != NONE) { embed(part, lane / 2u, lane % 2u); }
  }
  workgroupBarrier();
  // Each thread computes half the channels of a part.
  if (lane < block.part_count * 2u) {
    let part = lane / 2u;
    let q = lane % 2u * 4u;
    ${four.map((i) => `var sum${i} = vec4<f32>();`).join(" ")}
    for (var d = 0u; d < 5u; d++) {
      var slot = part + d - 2u;
      if (part + d < 2u) { slot = ${BLOCK}u + part + d; }
      else if (slot >= block.part_count) { slot += ${BLOCK + 2}u - block.part_count; }
      let at = slot * ${QUADS}u + q;
      let scale = LOCAL_OFFSET_SCALE + d * ${QUADS}u + q;
      ${four.map((i) => `sum${i} += load(local_tree[at + ${i}u]) * vectors[scale + ${i}u];`).join("\n      ")}
    }
    let before = block.styled_parts & ((1u << part) - 1u);
    let after = block.styled_parts & ~((2u << part) - 1u);
    let previous = select(firstLeadingBit(before), ${BLOCK + 4}u, before == 0u) * ${QUADS}u + q;
    let next = select(firstTrailingBit(after), ${BLOCK + 5}u, after == 0u) * ${QUADS}u + q;
    let at = part * ${QUADS}u + q;
    ${four.map((i) => `{
      sum${i} += load(local_tree[previous + ${i}u]) * vectors[LOCAL_NONSPACE_SCALE + q + ${i}u] +
        load(local_tree[next + ${i}u]) * vectors[LOCAL_NONSPACE_SCALE + ${QUADS + i}u + q];
      leaf_states[block.part_start * ${QUADS}u + at + ${i}u] =
        store_unit(tanh(sum${i} * FEATURE_EMBEDDING_SCALE + vectors[LEAF_BIAS + q + ${i}u]));
    }`).join("\n    ")}
  }
}

// Reduces each block to one affine step in either direction: state * keep + sum.
@compute @workgroup_size(${LANES})
fn scan_blocks(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= block_total()) { return; }
  let block = load_block(index);
  load_states(block, lane);
  find_updates(block.part_count, lane);
  // Each direction takes the block in two halves. The states' memory is free for their results.
  let q = lane % ${QUADS}u;
  let half = lane / ${QUADS}u;
  if (lane < ${QUADS * 4}u) {
    let begin = half % 2u * ${BLOCK / 2}u;
    let end = min(begin + ${BLOCK / 2}u, block.part_count);
    var keep = vec4<f32>(1.0);
    var state = vec4<f32>();
    for (var i = begin; i < end; i++) {
      let at = select(i, begin + end - 1u - i, half >= 2u) * ${QUADS}u + q;
      keep -= keep * load(local_tree[at]);
      state = move_state(state, at);
    }
    let bits = bitcast<vec4<u32>>(state);
    states[lane * 2u] = bits.xy;
    states[lane * 2u + 1u] = bits.zw;
    // Both directions keep the same share.
    if (half < 2u) {
      let keep_bits = bitcast<vec4<u32>>(keep);
      states[${BLOCK * QUADS}u + lane * 2u] = keep_bits.xy;
      states[${BLOCK * QUADS + 1}u + lane * 2u] = keep_bits.zw;
    }
  }
  workgroupBarrier();
  if (lane < ${QUADS}u) {
    let first_keep = half_result(states[${BLOCK * QUADS}u + q * 2u], states[${BLOCK * QUADS + 1}u + q * 2u]);
    let second_keep = half_result(states[${(BLOCK + 2) * QUADS}u + q * 2u], states[${(BLOCK + 2) * QUADS + 1}u + q * 2u]);
    ${["first", "second", "last", "early"].map((name, i) => `let ${name} = half_result(states[${i * QUADS * 2}u + q * 2u], states[${i * QUADS * 2}u + q * 2u + 1u]);`).join("\n    ")}
    let out = (index * ${QUADS}u + q) * 4u;
    scratch[out] = first_keep * second_keep;
    scratch[out + 1u] = second_keep * first + second;
    scratch[out + 2u] = first_keep * early + last;
  }
}
fn half_result(low: vec2<u32>, high: vec2<u32>) -> vec4<f32> { return bitcast<vec4<f32>>(vec4<u32>(low, high)); }

fn scan_slot(stream: TreeStream, position: u32, reverse: u32, q: u32) -> u32 {
  return ((stream.block_start + select(position, stream.block_count - 1u - position, reverse == 1u)) * ${QUADS}u + q) * 4u;
}

// Replaces each block's sums with the states that reach the block. One workgroup for each direction of
// a stream takes 32 runs of blocks at a time: it reduces each run, scans the runs, and then walks each
// run again with the state that reaches it.
@compute @workgroup_size(${BLOCK * QUADS})
fn scan_prefixes(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.stream_count * 2u) { return; }
  let stream = streams[index / 2u];
  let reverse = index & 1u;
  let q = lane % ${QUADS}u;
  let row = lane / ${QUADS}u;
  let run = clamp((stream.block_count + ${BLOCK - 1}u) / ${BLOCK}u, 1u, ${MAX_RUN}u);
  var carry = vec4<f32>();
  for (var chunk = 0u; chunk < stream.block_count; chunk += ${BLOCK}u * run) {
    let begin = chunk + row * run;
    let to = min(begin + run, stream.block_count);
    var keep = vec4<f32>(1.0);
    var sum = vec4<f32>();
    // Reads four blocks at a time, so their loads overlap.
    for (var position = begin; position < to; position += 1u) {
      ${[0].map((i) => `let at${i} = scan_slot(stream, position + ${i}u, reverse, q);
      let keep${i} = scratch[at${i}];
      let sum${i} = scratch[at${i} + 1u + reverse];`).join("\n      ")}
      ${[0].map((i) => `if (position + ${i}u < to) { sum = keep${i} * sum + sum${i}; keep *= keep${i}; }`).join("\n      ")}
    }
    scan_keep[lane] = keep;
    scan_sum[lane] = sum;
    for (var step = 1u; step < ${BLOCK}u; step *= 2u) {
      workgroupBarrier();
      var previous_keep = vec4<f32>(1.0);
      var previous_sum = vec4<f32>();
      if (row >= step) { previous_keep = scan_keep[lane - step * ${QUADS}u]; previous_sum = scan_sum[lane - step * ${QUADS}u]; }
      workgroupBarrier();
      sum += keep * previous_sum;
      keep *= previous_keep;
      scan_keep[lane] = keep;
      scan_sum[lane] = sum;
    }
    workgroupBarrier();
    var state = carry;
    if (row > 0u) { state = scan_keep[lane - ${QUADS}u] * carry + scan_sum[lane - ${QUADS}u]; }
    for (var position = begin; position < to; position += 1u) {
      ${[0].map((i) => `let at${i} = scan_slot(stream, position + ${i}u, reverse, q);
      let keep${i} = scratch[at${i}];
      let sum${i} = scratch[at${i} + 1u + reverse];`).join("\n      ")}
      ${[0].map((i) => `if (position + ${i}u < to) { scratch[at${i} + 1u + reverse] = state; state = keep${i} * state + sum${i}; }`).join("\n      ")}
    }
    let last = ${(BLOCK - 1) * QUADS}u + q;
    carry = scan_keep[last] * carry + scan_sum[last];
    workgroupBarrier();
  }
}

// Runs the incoming states through each block, and mixes them into its leaves.
@compute @workgroup_size(${LANES})
fn mix_states(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= block_total()) { return; }
  let block = load_block(index);
  let first_leaf = block.part_start * ${QUADS}u;
  load_states(block, lane);
  find_updates(block.part_count, lane);
  let q = lane % ${QUADS}u;
  // Each part's forward states come first in states, and then its backward ones.
  if (lane < ${QUADS * 2}u) {
    let reverse = lane / ${QUADS}u;
    var state = scratch[(index * ${QUADS}u + q) * 4u + 1u + reverse];
    for (var i = 0u; i < block.part_count; i++) {
      let at = select(i, block.part_count - 1u - i, reverse == 1u) * ${QUADS}u + q;
      state = move_state(state, at);
      states[reverse * ${BLOCK * QUADS}u + at] = store(state);
    }
  }
  workgroupBarrier();
  let first = lane / ${QUADS}u * ${QUADS * 2}u;
  let second = first + ${QUADS}u;
  if (first < block.part_count * ${QUADS}u) {
    var first_sum = vec4<f32>();
    var second_sum = vec4<f32>();
    for (var c = 0u; c < ${QUADS}u; c++) {
      let forward = tile(STATE_MIX + q * ${QUADS * 2}u + c);
      let backward = tile(STATE_MIX + q * ${QUADS * 2}u + ${QUADS}u + c);
      first_sum += apply(forward, load(states[first + c])) + apply(backward, load(states[${BLOCK * QUADS}u + first + c]));
      second_sum += apply(forward, load(states[second + c])) + apply(backward, load(states[${BLOCK * QUADS}u + second + c]));
    }
    let bias = vectors[STATE_MIX_BIAS + q];
    let first_result = store(tanh(first_sum * STATE_MIX_SCALE + load_unit(leaf_states[first_leaf + first + q]) + bias));
    leaf_states[first_leaf + first + q] = first_result;
    if (second < block.part_count * ${QUADS}u) {
      let second_result = store(tanh(second_sum * STATE_MIX_SCALE + load_unit(leaf_states[first_leaf + second + q]) + bias));
      leaf_states[first_leaf + second + q] = second_result;
    }
  }
}

// Channel h mixes with channel h ^ 2^depth: inside a vector at the first two depths, else in another, and
// from depth ${Math.log2(HIDDEN) - 1} on always half the channels away.
fn partner_quad(q: u32, depth: u32) -> u32 { return q ^ ((1u << min(depth, ${Math.log2(HIDDEN) - 1}u)) >> 2u); }
fn partner_order(value: vec4<f32>, depth: u32) -> vec4<f32> {
  if (depth == 0u) { return value.yxwz; }
  if (depth == 1u) { return value.zwxy; }
  return value;
}
fn local_cross(node: u32, q: u32, depth: u32) -> vec4<f32> {
  return partner_order(load(local_tree[node * ${QUADS}u + partner_quad(q, depth)]), depth);
}
// Above the blocks, depth is at least 5, so the partner is always half the channels away.
fn global_cross(node: u32, q: u32) -> vec4<f32> { return load(tree_up_states[node * ${QUADS}u + (q ^ ${QUADS / 2}u)]); }

struct MergeWeights { own_left: vec4<f32>, own_right: vec4<f32>, cross_left: vec4<f32>, cross_right: vec4<f32>, bias: vec4<f32>, }
fn merge_weights(q: u32, depth: u32) -> MergeWeights {
  let scale = min(depth, ${scaleBuckets - 1}u) * ${QUADS}u + q;
  return MergeWeights(vectors[MERGE_OWN_LEFT + scale], vectors[MERGE_OWN_RIGHT + scale],
    vectors[MERGE_CROSS_LEFT + scale], vectors[MERGE_CROSS_RIGHT + scale], vectors[MERGE_BIAS + scale]);
}
fn merge_state(w: MergeWeights, left: vec4<f32>, right: vec4<f32>, left_cross: vec4<f32>, right_cross: vec4<f32>, q: u32) -> vec4<f32> {
  let mixed = tanh(left * w.own_left + right * w.own_right + left_cross * w.cross_left + right_cross * w.cross_right + w.bias);
  return (mixed + select(right, left, q < ${QUADS / 2}u)) * 0.5;
}

struct DescendWeights {
  own_parent: vec4<f32>, own_self: vec4<f32>, own_sibling: vec4<f32>,
  cross_parent: vec4<f32>, cross_self: vec4<f32>, cross_sibling: vec4<f32>,
  left_bias: vec4<f32>, right_bias: vec4<f32>, skip: vec4<f32>,
}
fn descend_weights(q: u32, depth: u32) -> DescendWeights {
  let scale = min(depth, ${scaleBuckets - 1}u) * ${QUADS}u + q;
  return DescendWeights(vectors[DOWN_OWN_PARENT + scale], vectors[DOWN_OWN_SELF + scale], vectors[DOWN_OWN_SIBLING + scale],
    vectors[DOWN_CROSS_PARENT + scale], vectors[DOWN_CROSS_SELF + scale], vectors[DOWN_CROSS_SIBLING + scale],
    vectors[DOWN_LEFT_BIAS + scale], vectors[DOWN_RIGHT_BIAS + scale], sigmoid(vectors[DOWN_SKIP + scale]));
}
fn descend_state(
  w: DescendWeights, bias: vec4<f32>, parent: vec4<f32>, own: vec4<f32>, sibling: vec4<f32>,
  parent_cross: vec4<f32>, own_cross: vec4<f32>, sibling_cross: vec4<f32>,
) -> vec4<f32> {
  let mixed = tanh(
    parent * w.own_parent + own * w.own_self + sibling * w.own_sibling +
    parent_cross * w.cross_parent + own_cross * w.cross_self + sibling_cross * w.cross_sibling + bias
  );
  return mix(mixed, parent, w.skip);
}

// Fills local_tree from up to ${BLOCK} nodes at node ${BLOCK - 1} to their root at node 0. The nodes are the parts of a
// block, or the top of a stream's tree, base levels above its parts.
fn climb(part_count: u32, lane: u32, base: u32) {
  workgroupBarrier();
  var width = ${BLOCK / 2}u;
  var valid = part_count;
  for (var depth = 0u; depth < ${Math.log2(BLOCK)}u; depth++) {
    let q = lane % ${QUADS}u;
    let weights = merge_weights(q, base + depth);
    for (var at = lane; at < width * ${QUADS}u; at += ${LANES}u) {
      let child = at / ${QUADS}u * 2u;
      let left = width * 2u - 1u + child;
      var merged = vec4<f32>();
      if (child < valid) {
        merged = load(local_tree[left * ${QUADS}u + q]);
        if (child + 1u < valid) {
          merged = merge_state(weights, merged, load(local_tree[(left + 1u) * ${QUADS}u + q]),
            local_cross(left, q, base + depth), local_cross(left + 1u, q, base + depth), q);
        }
      }
      local_tree[(width - 1u) * ${QUADS}u + at] = store(merged);
    }
    workgroupBarrier();
    width /= 2u;
    valid = (valid + 1u) / 2u;
  }
}

// Descends from the first state in states to the nodes that climb() started from, and leaves them in the
// second half of states.
// The way down has a tree of its own, because a level reads its own nodes on the way up. The halves of
// states hold its levels in turn.
fn descend(part_count: u32, lane: u32, base: u32) {
  workgroupBarrier();
  let q = lane % ${QUADS}u;
  let row = lane / ${QUADS}u;
  // A thread computes both children of a node.
  let child = row * 2u;
  var depth = ${Math.log2(BLOCK) - 1}u;
  var above = 0u;
  for (var width = 1u; width < ${BLOCK}u; width *= 2u) {
    let below = ${BLOCK * QUADS}u - above;
    let child_span = ${BLOCK / 2}u / width;
    let valid = (part_count + child_span - 1u) / child_span;
    if (child < valid) {
      let partner = partner_quad(q, base + depth);
      let own = (width * 2u - 1u + child) * ${QUADS}u;
      let parent = load_unit(states[above + row * ${QUADS}u + q]);
      var first = parent;
      var second = parent;
      if (child + 1u < valid) {
        let weights = descend_weights(q, base + depth);
        let parent_cross = partner_order(load_unit(states[above + row * ${QUADS}u + partner]), base + depth);
        let left = load(local_tree[own + q]);
        let right = load(local_tree[own + ${QUADS}u + q]);
        let left_cross = partner_order(load(local_tree[own + partner]), base + depth);
        let right_cross = partner_order(load(local_tree[own + ${QUADS}u + partner]), base + depth);
        first = descend_state(weights, weights.left_bias, parent, left, right, parent_cross, left_cross, right_cross);
        second = descend_state(weights, weights.right_bias, parent, right, left, parent_cross, right_cross, left_cross);
      }
      let at = child * ${QUADS}u + q;
      states[below + at] = store_unit(first);
      states[below + at + ${QUADS}u] = store_unit(second);
    }
    workgroupBarrier();
    above = below;
    depth--;
  }
}

// Climbs from the block roots of a stream to the root of the stream, then descends again. The top ${BLOCK}
// nodes are done in workgroup memory, like a block.
@compute @workgroup_size(256)
fn tree_global(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.stream_count) { return; }
  let stream = streams[index];
  let q = lane % ${QUADS}u;
  let first_child = lane / ${QUADS}u * 2u;
  var valid = stream.block_count;
  var depth = ${Math.log2(BLOCK)}u;
  // Takes four nodes at a time, so their loads overlap.
  for (var width = stream.tree_power / 2u; width >= ${BLOCK}u; width /= 2u) {
    let weights = merge_weights(q, depth);
    for (var child = first_child; child < valid; child += ${256 / QUADS * 2}u) {
      ${[0].map((i) => `let left${i} = stream.tree_offset + width * 2u - 1u + child + ${i * 256 / QUADS * 2}u;
      let first${i} = load(tree_up_states[left${i} * ${QUADS}u + q]);
      let second${i} = load(tree_up_states[(left${i} + 1u) * ${QUADS}u + q]);
      let first_cross${i} = global_cross(left${i}, q);
      let second_cross${i} = global_cross(left${i} + 1u, q);`).join("\n      ")}
      ${[0].map((i) => `if (child + ${i * 256 / QUADS * 2}u < valid) {
        let merged = select(first${i}, merge_state(weights, first${i}, second${i}, first_cross${i}, second_cross${i}, q), child + ${i * 256 / QUADS * 2 + 1}u < valid);
        tree_up_states[(stream.tree_offset + width - 1u + child / 2u + ${i * 256 / QUADS}u) * ${QUADS}u + q] = store(merged);
      }`).join("\n      ")}
    }
    storageBarrier(); workgroupBarrier();
    valid = (valid + 1u) / 2u;
    depth++;
  }
  let top = (stream.tree_offset + min(stream.tree_power, ${BLOCK}u) - 1u) * ${QUADS}u;
  if (lane < valid * ${QUADS}u) { local_tree[${(BLOCK - 1) * QUADS}u + lane] = tree_up_states[top + lane]; }
  // Half of the threads are enough for these.
  let tree_lane = select(lane, NONE, lane >= ${LANES}u);
  climb(valid, tree_lane, depth);
  if (lane < ${QUADS}u) { states[lane] = store_unit(load(local_tree[lane])); }
  descend(valid, tree_lane, depth);
  if (lane < valid * ${QUADS}u) { scratch[top + lane] = load_unit(states[${BLOCK * QUADS}u + lane]); }
  storageBarrier(); workgroupBarrier();
  for (var width = ${BLOCK}u; width < stream.tree_power; width *= 2u) {
    depth--;
    let weights = descend_weights(q, depth);
    let child_span = stream.tree_power / (width * 2u);
    valid = (stream.block_count + child_span - 1u) / child_span;
    for (var child = first_child; child < valid; child += ${256 / QUADS * 2}u) {
      ${[0].map((i) => `let node${i} = stream.tree_offset + width - 1u + child / 2u + ${i * 256 / QUADS}u;
      let left${i} = stream.tree_offset + width * 2u - 1u + child + ${i * 256 / QUADS * 2}u;
      let parent${i} = scratch[node${i} * ${QUADS}u + q];
      let parent_cross${i} = scratch[node${i} * ${QUADS}u + (q ^ ${QUADS / 2}u)];
      let first${i} = load(tree_up_states[left${i} * ${QUADS}u + q]);
      let second${i} = load(tree_up_states[(left${i} + 1u) * ${QUADS}u + q]);
      let first_cross${i} = global_cross(left${i}, q);
      let second_cross${i} = global_cross(left${i} + 1u, q);`).join("\n      ")}
      ${[0].map((i) => `if (child + ${i * 256 / QUADS * 2 + 1}u < valid) {
        scratch[left${i} * ${QUADS}u + q] = descend_state(weights, weights.left_bias, parent${i}, first${i}, second${i}, parent_cross${i}, first_cross${i}, second_cross${i});
        scratch[(left${i} + 1u) * ${QUADS}u + q] = descend_state(weights, weights.right_bias, parent${i}, second${i}, first${i}, parent_cross${i}, second_cross${i}, first_cross${i});
      } else if (child + ${i * 256 / QUADS * 2}u < valid) { scratch[left${i} * ${QUADS}u + q] = parent${i}; }`).join("\n      ")}
    }
    storageBarrier(); workgroupBarrier();
  }
}

// Runs twice. Before tree_global, when params.chunk is NONE, it climbs from the leaves of every block to its
// root. Later it climbs again in each chunk of blocks, because storing the nodes would take more memory,
// and descends to the tree context of each part. One pass for both saves compiling another.
@compute @workgroup_size(${LANES})
fn tree_down(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let climbing = params.chunk == NONE;
  let first_block = select(params.chunk * chunk_blocks(), 0u, climbing);
  let index = first_block + flat_group(group);
  if (index >= block_total() || (!climbing && index >= first_block + chunk_blocks())) { return; }
  let block = load_block(index);
  for (var at = lane; at < block.part_count * ${QUADS}u; at += ${LANES}u) {
    local_tree[${(BLOCK - 1) * QUADS}u + at] = leaf_states[block.part_start * ${QUADS}u + at];
  }
  climb(block.part_count, lane, 0u);
  let root = (block.stream.tree_offset + block.stream.tree_power - 1u + index - block.stream.block_start) * ${QUADS}u;
  if (climbing) {
    if (lane < ${QUADS}u) { tree_up_states[root + lane] = local_tree[lane]; }
    return;
  }
  if (lane < ${QUADS}u) { states[lane] = store_unit(scratch[root + lane]); }
  descend(block.part_count, lane, 0u);
  let out = (index - first_block) * ${BLOCK * inputQuads}u;
  let count = countOneBits(block.styled_parts);
  for (var at = lane; at < block.part_count * ${QUADS * 2}u; at += ${LANES}u) {
    let part = at / ${QUADS * 2}u;
    if (((block.styled_parts >> part) & 1u) == 0u) { continue; }
    let slot = countOneBits(block.styled_parts & ((1u << part) - 1u));
    let q = at % ${QUADS}u;
    var value = leaf_states[(block.part_start + part) * ${QUADS}u + q];
    if ((at & ${QUADS}u) != 0u) { value = store(load_unit(states[${BLOCK * QUADS}u + part * ${QUADS}u + q])); }
    local_tree[slot * ${QUADS * 2}u + at % ${QUADS * 2}u] = value;
    contexts[out + slot * ${inputQuads}u + at % ${QUADS * 2}u] = value;
  }
  workgroupBarrier();
  for (var task = lane; task < count * ${auxiliary / 4}u; task += ${LANES}u) {
    let slot = task / ${auxiliary / 4}u;
    let q = task % ${auxiliary / 4}u;
    var value = vec4<f32>();
    for (var c = 0u; c < ${QUADS * 2}u; c++) { value += apply(tile(AUXILIARY_OUTPUT + q * ${QUADS * 2}u + c), load(local_tree[slot * ${QUADS * 2}u + c])); }
    contexts[out + slot * ${inputQuads}u + ${QUADS * 2}u + q] = store(sigmoid(value * AUXILIARY_OUTPUT_SCALE + vectors[AUXILIARY_BIAS + q]));
  }
}

// Classifies the block's styled parts. They are packed together first, so whitespace leaves few threads
// idle. Its two arrays take all of the 16 KiB that WebGPU guarantees, so the inputs' array is used again
// for the scores and for the labels.
@compute @workgroup_size(${classifierLanes})
fn classify(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let first_block = params.chunk * chunk_blocks();
  let index = first_block + flat_group(group);
  if (index >= min(block_total(), first_block + chunk_blocks())) { return; }
  let block = load_block(index);
  let count = countOneBits(block.styled_parts);
  for (var at = lane; at < count * ${inputQuads}u; at += ${classifierLanes}u) {
    classifier_inputs[at] = contexts[(index - first_block) * ${BLOCK * inputQuads}u + at];
  }
  workgroupBarrier();
  for (var task = lane; task < (count + ${SHARED - 1}u) / ${SHARED}u * ${unitQuads}u; task += ${classifierLanes}u) {
    let q = task % ${unitQuads}u;
    let slot = task / ${unitQuads}u * ${SHARED}u;
    let input = slot * ${inputQuads}u;
    ${eight.map((i) => `var sum${i} = vec4<f32>();`).join("\n    ")}
    for (var c = 0u; c < ${inputQuads}u; c++) {
      let weights = tile(CLASSIFIER_INPUT + q * ${inputQuads}u + c);
      ${eight.map((i) => `sum${i} += apply(weights, load(classifier_inputs[input + ${i * inputQuads}u + c]));`).join("\n      ")}
    }
    let at = slot * ${unitQuads}u + q;
    let bias = vectors[CLASSIFIER_BIAS + q];
    ${eight.map((i) => `classifier_units[at + ${i * unitQuads}u] = store(tanh(sum${i} * CLASSIFIER_INPUT_SCALE + bias));`).join("\n    ")}
  }
  workgroupBarrier();
  for (var task = lane; task < count * ${scoreQuads}u; task += ${classifierLanes}u) {
    let row = task % ${scoreQuads}u;
    let slot = task / ${scoreQuads}u;
    var score = vec4<f32>();
    for (var c = 0u; c < ${unitQuads}u; c++) {
      score += apply(tile(OUTPUT + row * ${unitQuads}u + c), load(classifier_units[slot * ${unitQuads}u + c]));
    }
    score = score * OUTPUT_SCALE + vectors[OUTPUT_BIAS + row];
    let at = slot * ${inputQuads}u + row * 2u;
    classifier_inputs[at] = bitcast<vec2<u32>>(score.xy);
    classifier_inputs[at + 1u] = bitcast<vec2<u32>>(score.zw);
  }
  workgroupBarrier();
  // Whitespace is never classified and reports the top level.
  var label = 240u;
  let part = lane % ${BLOCK}u;
  let is_part = lane < block.part_count;
  if (is_part && ((block.styled_parts >> part) & 1u) == 1u) {
    // The class needs four bits of its label byte. The other four carry the
    // selected class's softmax probability in sixteenths, rounded down.
    let at = countOneBits(block.styled_parts & ((1u << part) - 1u)) * ${inputQuads}u;
    var scores: array<f32, ${outputs}>;
    var selected = 0u;
    for (var output = 0u; output < ${outputs}u; output++) {
      scores[output] = bitcast<f32>(classifier_inputs[at + output / 2u][output & 1u]);
      if (scores[output] > scores[selected]) { selected = output; }
    }
    var total = 0.0;
    for (var output = 0u; output < ${outputs}u; output++) { total += exp(scores[output] - scores[selected]); }
    label = selected | (min(15u, u32(16.0 / total)) << 4u);
  }
  workgroupBarrier();
  if (is_part) { classifier_inputs[lane].x = label; }
  workgroupBarrier();
  if (lane < ${BLOCK / 4}u) {
    labels[(index - first_block) * ${BLOCK / 4}u + lane] = classifier_inputs[lane * 4u].x | (classifier_inputs[lane * 4u + 1u].x << 8u) |
      (classifier_inputs[lane * 4u + 2u].x << 16u) | (classifier_inputs[lane * 4u + 3u].x << 24u);
  }
}
`;
}

// The passes that find the parts of the sources and their features, exactly as prepare-tree.js does.
const scanStages = (pairs) => `
// A set high bit for each byte of value that is at least limit. Text bytes are below 128, or 255 between sources.
fn at_least(value: u32, limit: u32) -> u32 { return (value | 0x80808080u) - limit * 0x01010101u; }
fn within(value: u32, begin: u32, to: u32) -> u32 { return at_least(value, begin) & ~at_least(value, to) & 0x80808080u; }
// High bits for word characters, horizontal whitespace, newlines and carriage returns among four code units.
fn kinds(value: u32) -> vec4<u32> {
  let line_feed = within(value, 10u, 11u);
  let carriage_return = within(value, 13u, 14u);
  return vec4<u32>(
    within(value | 0x20202020u, 97u, 123u) | within(value, 48u, 58u) | within(value, 95u, 96u),
    within(value, 32u, 33u) | (within(value, 9u, 13u) & ~line_feed), line_feed | carriage_return, carriage_return);
}

// Finds where parts start, and counts them.
@compute @workgroup_size(${SEGMENT_WORDS})
fn mark(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let segment = flat_group(group);
  let word = segment * ${SEGMENT_WORDS}u + lane;
  var bits = 0u;
  if (word < params.words) {
    // The four masks for 32 code units, and the last bits of the masks before them.
    var masks = vec4<u32>();
    var symbols = 0u;
    for (var i = 0u; i < 8u; i++) {
      let value = text[word * 8u + i];
      let found = kinds(value);
      masks |= (((found >> vec4<u32>(7u)) * 0x01020408u) >> vec4<u32>(24u)) << vec4<u32>(i * 4u);
      symbols |= ((((~(found.x | found.y | found.z | value) & 0x80808080u) >> 7u) * 0x01020408u) >> 24u) << (i * 4u);
    }
    var before = vec4<u32>();
    if (word > 0u) { before = kinds(text[word * 8u - 1u]) >> vec4<u32>(31u); }
    before |= masks << vec4<u32>(1u);
    // A line feed belongs to the carriage return before it.
    bits = symbols | (masks.x & ~before.x) | (masks.y & ~before.y) | (masks.z & (masks.w | ~before.w));
    starts[word] = bits;
    // There are never more blocks than words, so this clears the table for describe().
    atomicStore(&block_table[word][0], 0u);
  }
  var sum = countOneBits(bits);
  part_counts[lane] = sum;
  for (var step = 1u; step < ${SEGMENT_WORDS}u; step *= 2u) {
    workgroupBarrier();
    var previous = 0u;
    if (lane >= step) { previous = part_counts[lane - step]; }
    workgroupBarrier();
    sum += previous;
    part_counts[lane] = sum;
  }
  if (word < params.words) { starts[params.words + word] = sum - countOneBits(bits); }
  if (lane == ${SEGMENT_WORDS - 1}u) { segments[segment] = sum; }
}

fn parts_before(word: u32) -> u32 { return segments[word / ${SEGMENT_WORDS}u] + starts[params.words + word]; }

// Adds up the counts, and lays out the blocks and the trees.
@compute @workgroup_size(1)
fn arrange() {
  var total = 0u;
  for (var segment = 0u; segment * ${SEGMENT_WORDS}u < params.words; segment++) {
    let count = segments[segment];
    segments[segment] = total;
    total += count;
  }
  var block = 0u;
  var node = 0u;
  var first = 0u;
  for (var index = 0u; index < params.stream_count; index++) {
    var end = total;
    if (index + 1u < params.stream_count) { end = parts_before(stream_table[index + 1u].text_start / 32u); }
    let count = (end - first + ${BLOCK - 1}u) / ${BLOCK}u;
    let power = 1u << (32u - countLeadingZeros(count - 1u));
    stream_table[index].first_part = first;
    stream_table[index].part_count = end - first;
    stream_table[index].block_start = block;
    stream_table[index].block_count = count;
    stream_table[index].tree_offset = node;
    stream_table[index].tree_power = power;
    first = end;
    block += count;
    node += power * 2u - 1u;
  }
  // If the parts do not fit, the host makes room for them and starts again.
  if (block > params.block_capacity) { block = 0u; }
  let chunk = (block + params.chunk_count - 1u) / params.chunk_count;
  dispatches = array<u32, 6>(min(block, WIDEST), (block + WIDEST - 1u) / WIDEST, 1u, chunk, 1u, 1u);
}

// The four words of text from near_start on, which describe() loads together.
var<private> near: vec4<u32>;
var<private> near_start: u32;
fn text_word(index: u32) -> u32 {
  if (index - near_start < 4u) { return near[index - near_start]; }
  return text[index];
}
fn code_unit(at: u32) -> u32 { return (text_word(at / 4u) >> (at % 4u * 8u)) & 255u; }
fn kind_of(code: u32) -> u32 {
  if ((code | 32u) - 97u < 26u || code - 48u < 10u || code == 95u) { return 0u; }
  if (code == 32u || code - 9u < 5u) { return select(1u, 2u, code == 10u || code == 13u); }
  return 3u;
}
const PAIRS = array<u32, 16>(${pairs.join(", ")});
fn pair_code(left: u32, right: u32) -> u32 {
  let pair = (left << 8u) | right;
  let slot = PAIRS[((pair * ${PAIR_HASH}u) >> 10u) & 15u];
  return select(0u, slot & 15u, (slot >> 4u) == pair);
}
fn pair_hash(left: u32, right: u32) -> u32 { return 1u + (((left + 1u) * 131u) ^ right) % 31u; }

// Computes the features of each part. There is a thread for each code unit, and those where no part starts
// stop at once.
@compute @workgroup_size(64)
fn describe(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let begin = flat_group(group) * 64u + lane;
  let word = begin / 32u;
  if (word >= params.words) { return; }
  let starting = starts[word];
  let bit = begin % 32u;
  if (((starting >> bit) & 1u) == 0u) { return; }
  // From the code unit before the part, up to at least eleven after its start.
  near_start = max(begin / 4u, 1u) - 1u;
  near = vec4<u32>(text[near_start], text[near_start + 1u], text[near_start + 2u], text[near_start + 3u]);
  // The last stream that starts at or before this word.
  var low = 0u;
  for (var high = params.stream_count; high - low > 1u;) {
    let middle = (low + high) / 2u;
    if (streams[middle].text_start <= word * 32u) { low = middle; } else { high = middle; }
  }
  let stream = streams[low];
  let part = stream.block_start * ${BLOCK}u + parts_before(word) - stream.first_part +
    countOneBits(starting & ((1u << bit) - 1u));
  // The part ends where the next one starts, or the text does.
  var next_word = word;
  var next_bits = starting & (0xfffffffeu << bit);
  while (next_bits == 0u && (next_word + 1u) * 32u < stream.text_end) { next_word++; next_bits = starts[next_word]; }
  var end = stream.text_end;
  if (next_bits != 0u) { end = min(end, next_word * 32u + firstTrailingBit(next_bits)); }
  let first = code_unit(begin);
  let last = code_unit(end - 1u);
  let kind = kind_of(first);
  var packed = kind | (min(7u, firstLeadingBit(end - begin)) << 2u) | (first << 5u) | (last << 12u);
  var context = 0u;
  if (kind == 0u) {
    var hash = 2166136261u;
    var second_hash = 0x9e3779b9u;
    var codes = text_word(begin / 4u) >> (begin % 4u * 8u);
    for (var at = begin; at < end; at++) {
      if (at % 4u == 0u) { codes = text_word(at / 4u); }
      let code = codes & 255u;
      codes >>= 8u;
      hash = (hash ^ code) * 16777619u;
      second_hash = (second_hash ^ code) * 2246822519u;
      if (code == 95u) { context |= 8u; } else if (code >= 97u) { context |= 1u; } else if (code >= 65u) { context |= 2u; } else { context |= 4u; }
    }
    packed |= (hash & 255u) << 19u;
    context |= (second_hash & 127u) << 15u;
  } else if (kind == 1u) {
    for (var at = begin; at < end; at++) { if (code_unit(at) == 9u) { context |= 32u; } }
  } else if (first == 92u) { context |= 64u; }
  // A line's first part, or its first after whitespace.
  var line_start = begin == stream.text_start;
  if (!line_start) {
    let previous = code_unit(begin - 1u);
    let previous_kind = kind_of(previous);
    if (kind == 3u || previous_kind == 3u) {
      context |= pair_hash(previous, first) << 22u;
      if (kind == previous_kind) { context |= pair_code(previous, first) << 7u; }
    }
    var at = begin - 1u;
    if (previous_kind == 1u) { while (at > stream.text_start && kind_of(code_unit(at)) == 1u) { at--; } }
    let before = kind_of(code_unit(at));
    line_start = before == 2u || before == 1u;
  }
  if (line_start) { context |= 16u; }
  if (end < stream.text_end) {
    let next = code_unit(end);
    let next_kind = kind_of(next);
    if (kind == 3u || next_kind == 3u) {
      context |= pair_hash(last, next) << 27u;
      if (kind == next_kind) { context |= pair_code(last, next) << 11u; }
    }
  }
  features[part] = vec2<u32>(packed, context);
  if (kind == 0u || kind == 3u) {
    let ignored = atomicOr(&block_table[part / ${BLOCK}u][0], 1u << (part % ${BLOCK}u));
  }
  if (part % ${BLOCK}u == 0u) { atomicStore(&block_table[part / ${BLOCK}u][1], low); }
}
`;
