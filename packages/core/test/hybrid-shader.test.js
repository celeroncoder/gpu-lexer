import assert from "node:assert/strict";
import test from "node:test";
import { initialize, validate } from "wgslender";
import { BUFFER_CONTEXTS, BUFFER_LABELS, BUFFER_LEAF_STATES, BUFFER_READBACK, BUFFER_SCRATCH } from "../src/gpu.js";
import { createInspectableRuntime as createRuntime } from "../src/inspect.js";
import { runtimeTensorLayout } from "../src/model-layout.js";
import { CLASSIFIER_INPUT_BYTES } from "../src/shader.min.generated.js";
import { createTreeShader } from "../src/tree-shader.js";
import { promotedModel } from "../src/model.generated.js";
import { treeInputSize } from "../src/tree-features.js";

const entries = ["mark", "arrange", "describe", "local_states", "scan_blocks", "scan_prefixes",
  "mix_states", "tree_global", "tree_down", "classify"];

function fixture(hiddenSize = 32, bits = 6, hybrid = true, featureVersion = 2) {
  const h = hiddenSize;
  const hashBuckets = featureVersion >= 3 ? 256 : 128;
  const scaleBuckets = featureVersion >= 3 ? 12 : 8;
  const inputSize = treeInputSize(hashBuckets, featureVersion);
  const lengths = {
    featureEmbedding: inputSize * h, neighborScale: 3 * h, leafBias: h,
    ...(hybrid ? {
      localOffsetScale: 5 * h, localNonspaceScale: 2 * h,
      stateInput: h * h, stateInputBias: h, stateGate: h * h, stateGateBias: h,
      stateMix: h * 2 * h, stateMixBias: h,
    } : {}),
    ...Object.fromEntries(["mergeOwnLeft", "mergeOwnRight", "mergeCrossLeft", "mergeCrossRight", "mergeBias",
      "downOwnParent", "downOwnSelf", "downOwnSibling", "downCrossParent", "downCrossSelf",
      "downCrossSibling", "downSkip", "downLeftBias", "downRightBias"].map((name) => [name, scaleBuckets * h])),
    classifierInput: 16 * (h * 2 + 4), classifierBias: 16, output: 9 * 16, outputBias: 9,
    auxiliaryOutput: 4 * h * 2, auxiliaryBias: 4,
  };
  let parameterCount = 0;
  const tensors = Object.entries(lengths).map(([name, length]) => {
    const tensor = { name, length, offset: parameterCount, scale: 0.01 };
    parameterCount += length;
    return tensor;
  });
  return {
    model: "hierarchical-tree", formatVersion: hybrid ? 9 : 8, featureVersion,
    inputSize, hiddenSize, outputSize: 9,
    config: { treeContext: hybrid ? "hybrid" : "tree" },
    architecture: {
      direction: "bidirectional", tree: "scale-aware-butterfly-binary", blockParts: 32, scaleBuckets,
      classifierDimensions: 16, auxiliaryStates: ["a", "b", "c", "d"], classifierAuxiliaryStates: true,
      lexemeHashBuckets: hashBuckets,
      ...(featureVersion >= 3 ? { secondaryLexemeHashBuckets: 128, neighborSymbolHashBuckets: 32 } : {}),
      ...(hybrid ? { context: "local-affine-tree", localRadius: 2 } : {}),
    },
    quantization: { type: `symmetric-int${bits}-per-tensor`, bits, parameterCount, tensors },
    weightEncoding: "signed-symbol-v1", weights: "A".repeat(parameterCount),
  };
}

test("feature-v3 collision features and 12 scales produce valid WGSL", async () => {
  await initialize();
  const shader = createTreeShader(fixture(32, 6, true, 3));
  const result = validate(shader);
  assert.equal(result.valid, true, result.diagnostics.map(({ message }) => message).join("; "));
  assert.match(shader, /context >> 15u/);
  assert.match(shader, /context >> 22u/);
  assert.match(shader, /context >> 27u/);
});

test("format9 hybrid WGSL validates within WebGPU's guaranteed limits", async () => {
  await initialize();
  const model = fixture();
  const shader = createTreeShader(model);
  for (const entry of entries) assert.match(shader, new RegExp(`fn ${entry}\\(`));
  const result = validate(shader);
  assert.equal(result.valid, true, result.diagnostics.map(({ message }) => message).join("; "));
  assert.match(shader, /@workgroup_size\(256\)\s+fn tree_global/);
  assert.equal(runtimeTensorLayout(model).some(({ name }) => name === "neighborScale"), false);
  // Every pass must fit 16 KiB of workgroup memory and 256 threads, for the promoted model too.
  for (const source of [shader, createTreeShader(promotedModel)]) {
    const bytes = Object.fromEntries([...source.matchAll(/var<workgroup> (\w+): array<(vec4<f32>|vec2<u32>|u32), (\d+)>/g)]
      .map(([, name, type, length]) => [name, length * { "vec4<f32>": 16, "vec2<u32>": 8, u32: 4 }[type]]));
    assert.equal(Object.keys(bytes).length, source.match(/var<workgroup>/g).length);
    const passes = {
      mark: ["part_counts"],
      local_states: ["local_tree"],
      scan_blocks: ["states", "local_tree"],
      scan_prefixes: ["scan_keep", "scan_sum"],
      mix_states: ["states", "local_tree"],
      tree_global: ["states", "local_tree"],
      tree_down: ["states", "local_tree"],
      classify: ["classifier_inputs", "classifier_units"],
    };
    for (const [entry, names] of Object.entries(passes)) {
      const total = names.reduce((sum, name) => sum + bytes[name], 0);
      assert.ok(total <= 16_384, `${entry} uses ${total} bytes of workgroup memory`);
    }
    // Every array is listed above.
    assert.deepEqual(new Set(Object.values(passes).flat()), new Set(Object.keys(bytes)));
    for (const [, threads] of source.matchAll(/@workgroup_size\((\d+)\)/g)) assert.ok(threads <= 256);
  }
});

test("format9 is opt-in and rejects mismatched metadata or hybrid tensors", () => {
  const mutations = [
    (m) => { m.architecture.context = "tree"; },
    (m) => { m.architecture.localRadius = 1; },
    (m) => { m.formatVersion = 8; },
    (m) => { m.quantization.tensors = m.quantization.tensors.filter(({ name }) => name !== "stateGate"); },
    (m) => { m.quantization.tensors.find(({ name }) => name === "stateMix").length--; },
    (m) => { m.hiddenSize = 64; },
  ];
  for (const mutate of mutations) {
    const model = fixture();
    mutate(model);
    assert.throws(() => createTreeShader(model), /incompatible|invalid hybrid/);
  }
});

test("classifier heads need unit counts that fill whole vec4 loads", () => {
  const classifier = fixture();
  classifier.architecture.classifierDimensions = 18;
  for (const [name, length] of [["classifierInput", 18 * 68], ["classifierBias", 18], ["output", 9 * 18]]) {
    classifier.quantization.tensors.find((tensor) => tensor.name === name).length = length;
  }
  assert.throws(() => createTreeShader(classifier), /multiple of four/);
  const auxiliary = fixture();
  auxiliary.architecture.auxiliaryStates = ["a", "b", "c"];
  for (const [name, length] of [["classifierInput", 16 * 67], ["auxiliaryOutput", 3 * 64], ["auxiliaryBias", 3]]) {
    auxiliary.quantization.tensors.find((tensor) => tensor.name === name).length = length;
  }
  assert.throws(() => createTreeShader(auxiliary), /multiple of four/);
});

test("runtime hybrid metadata does not require training-only config", () => {
  const model = fixture();
  delete model.config;
  assert.doesNotThrow(() => createTreeShader(model));
});

// A device that only records what it is asked to do. It answers the first readback as if arrange() had
// given each source the number of blocks in blocksOf.
function fakeDevice(blocksOf) {
  const dispatches = [];
  const bindGroups = [];
  const modules = [];
  const params = [];
  let submissions = 0;
  return {
    limits: { maxBufferSize: Infinity }, features: new Set(),
    dispatches, bindGroups, modules, params, get submissions() { return submissions; },
    queue: {
      writeBuffer(buffer, offset, data) {
        if (data.length % 8 === 0 && buffer.usage & 128) buffer.table = Uint32Array.from(data);
        if (buffer.usage & 64) params.push([offset, ...data]);
      },
      submit() { submissions += 1; },
    },
    createShaderModule({ code }) { modules.push(code); return {}; },
    async createComputePipelineAsync({ compute: { entryPoint } }) {
      return { entryPoint, getBindGroupLayout() { return entryPoint; } };
    },
    createBuffer({ size, usage }) {
      return { size, usage, mapState: "unmapped", destroy() {},
        async mapAsync() { this.mapState = "mapped"; },
        getMappedRange() {
          const range = new ArrayBuffer(size);
          if (this.table) new Uint32Array(range).set(this.table);
          return range;
        },
        unmap() { this.mapState = "unmapped"; } };
    },
    createBindGroup(descriptor) { bindGroups.push(descriptor); return descriptor; },
    createCommandEncoder() {
      return {
        beginComputePass() {
          let entry;
          return { setPipeline(p) { entry = p.entryPoint; }, setBindGroup() {},
            dispatchWorkgroups(x, y) { dispatches.push([entry, x * y]); },
            dispatchWorkgroupsIndirect(_, offset) { dispatches.push([entry, `indirect ${offset}`]); }, end() {} };
        },
        copyBufferToBuffer(source, _, target) {
          if (!source.table) return;
          target.table = source.table.slice();
          let block = 0;
          for (const [index, count] of blocksOf.entries()) {
            target.table.set([block, count], index * 8 + 4);
            block += count;
          }
        },
        finish() { return {}; },
      };
    },
  };
}

test("tree runtime wires the active hybrid passes and reuses buffers", async () => {
  const device = fakeDevice([2, 1]);
  const runner = createRuntime({ device });
  const seen = [];
  await runner.run(["a ".repeat(30), "b"], (starts, labels, table, from, to) =>
    seen.push([starts.length, [...table], from, to]));
  // 60 code units take 64 bytes and one takes 32. Up to three blocks, so three workgroups.
  const table = [0, 60, 0, 0, 0, 2, 0, 0, 64, 65, 0, 0, 2, 1, 0, 0];
  assert.deepEqual(seen, [[3, table, 0, 3]]);
  assert.deepEqual(device.dispatches, [
    ["a", 1], ["b", 1], ["c", 2], ["d", 3], ["e", 3], ["f", 4],
    // The tree pass climbs all blocks before the global tree, and descends after it.
    ["g", 3], ["i", 3], ["h", 2], ["i", 3], ["j", 3],
  ]);
  assert.equal(device.submissions, 2);
  // Climbing has parameters of its own, so both can go in one submission.
  assert.deepEqual(device.params, [[0, 3, 2, 3, 0, 1], [0, 3, 2, 3, 0xffff_ffff, 1]]);
  assert.equal(device.modules.length, 10);
  assert.match(device.modules[5], /fn f\(/);
  assert.equal(device.bindGroups.length, 11);
  for (const group of device.bindGroups) {
    // The WebGPU baseline allows at most 8 storage buffers per stage.
    assert.ok(group.entries.filter(({ binding }) => binding !== 3).length <= 8);
  }
  assert.equal(runner.buffers[BUFFER_SCRATCH].size, 3 * 32 * 16);
  assert.equal(runner.buffers[BUFFER_LEAF_STATES].size, 3 * 32 * 32 * 2);
  assert.equal(runner.buffers[BUFFER_CONTEXTS].size, 3 * 32 * CLASSIFIER_INPUT_BYTES);
  await runner.run(["a ".repeat(30), "b"], () => {});
  assert.equal(device.bindGroups.length, 11);
  await runner.run(["a ".repeat(3000), "b"], () => {});
  assert.ok(device.bindGroups.length > 11);
});

test("the classifier's inputs fill their buffer exactly", () => {
  // A smaller buffer only shows in blocks without whitespace, because writes past the end are dropped.
  const source = createTreeShader(promotedModel);
  const vectors = Number(/var<workgroup> classifier_inputs: array<vec2<u32>, (\d+)>/.exec(source)[1]);
  assert.equal(CLASSIFIER_INPUT_BYTES * 32, vectors * 8);
  assert.match(source, new RegExp(`let out = \\(index - first_block\\) \\* ${vectors}u;`));
  assert.match(source, new RegExp(`contexts\\[\\(index - first_block\\) \\* ${vectors}u \\+ at\\]`));
});

test("large batches classify in chunks, each with its own readback", async () => {
  const units = 1 << 20;
  const blocks = 5000;
  const device = fakeDevice([blocks]);
  const runner = createRuntime({ device });
  const seen = [];
  const consume = (_starts, labels, _table, from, to) => seen.push([labels.length, from, to]);
  await runner.run(["a".repeat(units)], consume);
  // The GPU counts the blocks of a batch this large, so all but the stages over text and sources are indirect.
  assert.deepEqual(device.dispatches.slice(0, 9), [
    ["a", 129], ["b", 1], ["c", 16385], ["d", "indirect 0"], ["e", "indirect 0"], ["f", 2],
    ["g", "indirect 0"], ["i", "indirect 0"], ["h", 1],
  ]);
  // Sixteen chunks, each a descent and a classification.
  assert.deepEqual(device.dispatches.slice(9),
    Array.from({ length: 16 }, () => [["i", "indirect 12"], ["j", "indirect 12"]]).flat());
  assert.equal(device.submissions, 3 + 16);
  assert.deepEqual(device.params.slice(2), Array.from({ length: 15 }, (_, chunk) => [12, chunk + 1]));
  // Only one chunk's classifier inputs are kept at a time. A block has room for 64 code units at first.
  const capacity = (units >> 6) + 1;
  const chunkCapacity = Math.ceil(capacity / 16);
  assert.equal(runner.buffers[BUFFER_LABELS].size >= chunkCapacity * 32, true);
  assert.ok(runner.buffers[BUFFER_CONTEXTS].size < capacity * 32 * CLASSIFIER_INPUT_BYTES / 8);
  // Chunks cover every block once, in order.
  const chunk = Math.ceil(blocks / 16);
  assert.deepEqual(seen, Array.from({ length: 16 }, (_, index) =>
    [chunkCapacity * 32, index * chunk, Math.min(blocks, (index + 1) * chunk)]));
  assert.deepEqual([0, 15, 16].map((index) => runner.buffers[BUFFER_READBACK + index] !== undefined), [true, true, false]);
  // Readback buffers are not bound, so allocating them keeps the bind groups.
  assert.equal(device.bindGroups.length, 11);
});

test("a batch with more blocks than expected runs again with room for them", async () => {
  const units = 1 << 20;
  const device = fakeDevice([units / 32]);
  const runner = createRuntime({ device });
  let covered = 0;
  await runner.run([";".repeat(units)], (_starts, _labels, _table, from, to) => {
    assert.equal(from, covered);
    covered = to;
  });
  assert.equal(covered, units / 32);
  assert.equal(device.submissions, 2 * (3 + 16));
  assert.ok(runner.buffers[BUFFER_LEAF_STATES].size >= units * 32 * 2);
  for (let slot = BUFFER_READBACK; slot < runner.buffers.length; slot++) assert.equal(runner.buffers[slot].mapState, "unmapped");
  // The room is kept, so the next batch runs once.
  await runner.run([";".repeat(units)], () => {});
  assert.equal(device.submissions, 3 * (3 + 16));
});
