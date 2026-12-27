import { CLASSIFIER_INPUT_BYTES, TREE_ENTRY_POINTS, TREE_PASSES, TREE_SHADER } from "./shader.min.generated.js";
import { spansFromStarts } from "./spans.js";
import { TREE_HIDDEN_SIZE as HIDDEN_SIZE } from "./constants.js";

const MAP_READ = 1;
const COPY_SRC = 4;
const COPY_DST = 8;
const UNIFORM = 64;
const STORAGE = 128;
const INDIRECT = 256;
const BLOCK_PARTS = 32;
const WORD_UNITS = 32;
const SEGMENT_WORDS = 256;
// Words for each stream, as declared in the shader.
const STREAM_STRIDE = 8;
const STREAM_BLOCK_START = 4;
const STREAM_BLOCK_COUNT = 5;
// Batches up to this many code units get a block for each 32 of them, which always suffices, and dispatch
// that many workgroups. Larger ones guess, and dispatch as many as the GPU counts.
const SMALL_TEXT = 1 << 16;
// A batch is submitted without waiting for the end of the turn once it has this many code units.
const MAX_BATCH_UNITS = 1 << 22;
const CHUNK_UNITS = 1 << 14;
const MAX_CHUNKS = 16;

// Slots in the order of the shader's binding numbers. The shader binds the
// stream and block tables twice.
export const BUFFER_TEXT = 0;
export const BUFFER_STARTS = 1;
export const BUFFER_SEGMENTS = 2;
export const BUFFER_PARAMS = 3;
export const BUFFER_STREAMS = 4;
export const BUFFER_DISPATCHES = 5;
export const BUFFER_FEATURES = 6;
export const BUFFER_BLOCKS = 7;
const BUFFER_MATRICES = 8;
const BUFFER_VECTORS = 9;
export const BUFFER_LEAF_STATES = 10;
export const BUFFER_TREE_UP = 11;
export const BUFFER_SCRATCH = 12;
export const BUFFER_CONTEXTS = 13;
export const BUFFER_LABELS = 14;
const BUFFER_CLIMB_PARAMS = 15;
export const BUFFER_READBACK = 17;
const BINDINGS = [
  [0, 1, 2, 3, 7],
  [1, 2, 3, 4, 5],
  [0, 1, 2, 3, 6, 7, 15],
  [3, 6, 8, 9, 10, 15, 16],
  [3, 8, 9, 10, 12, 15, 16],
  [3, 12, 15],
  [3, 8, 9, 10, 12, 15, 16],
  [3, 9, 11, 12, 15],
  [3, 8, 9, 10, 11, 12, 13, 15, 16],
  [3, 8, 9, 13, 14, 15, 16],
];
// tree_down also climbs the trees of all blocks before tree_global, when this is its chunk.
const TREE_DOWN = 8;
const CLIMB = 10;
const NO_CHUNK = 0xffffffff;
// The stages of each submission, then those of each chunk of blocks. A GPU starts on the first while the
// rest is still being recorded. A submission costs time too, so a batch of one chunk makes only two.
const SUBMISSIONS = [[0, 1, 2], [3, 4, 5], [6, CLIMB, 7]];
const CHUNK_STAGES = [TREE_DOWN, 9];
const SINGLE_SUBMISSIONS = [[0, 1, 2]];
const SINGLE_CHUNK_STAGES = [3, 4, 5, 6, CLIMB, 7, TREE_DOWN, 9];

// This module must not import the weights: the entry point imports them after
// it, which puts the weight string at the end of the bundle. Brotli then codes
// the code and the weights as two runs instead of switching models twice,
// which saves about 180 bytes.
export function createRuntime(
  prepareWeights,
  gpu = globalThis.navigator?.gpu,
  device,
  shader = TREE_SHADER,
  runOverride,
) {
  let initializing;
  let pipelines;
  let bindGroups = [];
  let blockCapacity = 0;
  let staging = new Uint8Array();
  const buffers = [];
  const queue = [];
  const encoder = new TextEncoder();
  let queuedUnits = 0;
  let scheduled = false;
  let flushing = false;
  const run = runOverride ?? runGpu;

  // Gets the device and starts the compiler. A batch waits for each stage's pipeline when it reaches it,
  // so the first one runs its first stages while the rest still compiles.
  async function initialize() {
    if (initializing) return initializing;

    initializing = (async () => {
      if (!device) {
        if (!gpu) throw new Error("WebGPU unavailable");
        const adapter = await gpu.requestAdapter();
        if (!adapter) throw new Error("WebGPU unavailable");
        const requiredLimits = {};
        for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
          requiredLimits[name] = adapter.limits[name];
        }
        device = await adapter.requestDevice({ requiredLimits });
      }

      // Each pass gets a module with only the lines it needs, because a browser processes all of a module
      // again for each pipeline.
      const lines = shader.split("\n");
      const passes = TREE_PASSES.split(" ");
      const compiling = Array.from(TREE_ENTRY_POINTS, (entryPoint) => device.createComputePipelineAsync({
        layout: "auto",
        compute: {
          module: device.createShaderModule({ code: lines.filter((_, line) => passes[line].includes(entryPoint)).join("") }),
          entryPoint,
        },
      }));
      pipelines = compiling;
      // After a failure the next batch starts over.
      Promise.all(compiling).then((compiled) => { pipelines = compiled; }, () => { initializing = undefined; });
      // Expanding the weights overlaps the compiler.
      prepareWeights().forEach((weights, index) => {
        const buffer = device.createBuffer({ size: weights.byteLength, usage: STORAGE | COPY_DST });
        device.queue.writeBuffer(buffer, 0, weights);
        buffers[BUFFER_MATRICES + index] = buffer;
      });
    })();

    try {
      await initializing;
    } catch (error) {
      initializing = undefined;
      throw error;
    }
  }

  // Labels every part of the sources, and calls consume(starts, labels, streams, from, to) for each run
  // of blocks [from, to) as it arrives. The first bit of starts belongs to the first code unit of the
  // first source; each source begins at a multiple of 32, which texts holds.
  async function runGpu(sources, consume) {
    await initialize();
    const streams = new Uint32Array(sources.length * STREAM_STRIDE);
    let units = 0;
    let blockLimit = 0;
    for (let index = 0; index < sources.length; index++) {
      const { length } = sources[index];
      streams[index * STREAM_STRIDE] = units;
      streams[index * STREAM_STRIDE + 1] = units + length;
      // At least one byte separates two sources.
      units += length + WORD_UNITS & -WORD_UNITS;
      blockLimit += Math.ceil(length / BLOCK_PARTS);
    }
    if (staging.length < units) staging = new Uint8Array(growCapacity(units, Infinity));
    for (let index = 0; index < sources.length; index++) {
      const from = streams[index * STREAM_STRIDE];
      const to = streams[index * STREAM_STRIDE + 1];
      encodeSource(encoder, sources[index], staging.subarray(from, to));
      staging.fill(255, to, streams[(index + 1) * STREAM_STRIDE] ?? units);
    }

    const small = units <= SMALL_TEXT;
    // Real code has a part for each two to four code units.
    blockCapacity = Math.max(blockCapacity, small ? blockLimit : Math.min(blockLimit, (units >> 6) + sources.length));
    for (;;) {
      const blockCount = await classify(units, streams, small && blockLimit, consume);
      if (blockCount <= blockCapacity) return;
      blockCapacity = blockCount;
    }
  }

  async function classify(units, streams, workgroups, consume) {
    const words = units / WORD_UNITS;
    const segments = Math.ceil(words / SEGMENT_WORDS);
    const streamCount = streams.length / STREAM_STRIDE;
    const chunkCount = Math.min(MAX_CHUNKS, Math.ceil(units / CHUNK_UNITS));
    const chunkCapacity = Math.ceil((workgroups || blockCapacity) / chunkCount);
    const textBuffer = ensureBuffer(BUFFER_TEXT, units, STORAGE | COPY_DST);
    const startsBuffer = ensureBuffer(BUFFER_STARTS, words * 8, STORAGE | COPY_SRC);
    ensureBuffer(BUFFER_SEGMENTS, segments * 4, STORAGE);
    const paramsBuffer = ensureBuffer(BUFFER_PARAMS, 32, UNIFORM | COPY_DST);
    const climbParamsBuffer = ensureBuffer(BUFFER_CLIMB_PARAMS, 32, UNIFORM | COPY_DST);
    const streamBuffer = ensureBuffer(BUFFER_STREAMS, streams.byteLength, STORAGE | COPY_SRC | COPY_DST);
    const dispatchBuffer = ensureBuffer(BUFFER_DISPATCHES, 24, STORAGE | INDIRECT);
    ensureBuffer(BUFFER_FEATURES, blockCapacity * BLOCK_PARTS * 8, STORAGE);
    ensureBuffer(BUFFER_BLOCKS, words * 8, STORAGE);
    ensureBuffer(BUFFER_LEAF_STATES, blockCapacity * BLOCK_PARTS * HIDDEN_SIZE * 2, STORAGE);
    // A tree has fewer than four nodes for each block.
    ensureBuffer(BUFFER_TREE_UP, blockCapacity * 4 * HIDDEN_SIZE * 2, STORAGE);
    ensureBuffer(BUFFER_SCRATCH, blockCapacity * HIDDEN_SIZE * 16, STORAGE);
    // The classifier's inputs and the labels are only kept for the chunk being classified.
    ensureBuffer(BUFFER_CONTEXTS, chunkCapacity * BLOCK_PARTS * CLASSIFIER_INPUT_BYTES, STORAGE);
    const labelBuffer = ensureBuffer(BUFFER_LABELS, chunkCapacity * BLOCK_PARTS, STORAGE | COPY_SRC);

    device.queue.writeBuffer(textBuffer, 0, staging, 0, units);
    device.queue.writeBuffer(streamBuffer, 0, streams);
    // Workgroups for each stage. Zero leaves the number to the GPU, which counts the blocks.
    const chunkWorkgroups = workgroups && chunkCapacity;
    const counts = [segments, 1, Math.ceil(words / 2), workgroups, workgroups, streamCount * 2, workgroups, streamCount,
      chunkWorkgroups, chunkWorkgroups, workgroups];
    const submit = async (stages, copy) => {
      const compiled = [];
      for (const stage of stages) compiled.push(await pipelines[stage === CLIMB ? TREE_DOWN : stage]);
      const commands = device.createCommandEncoder();
      const pass = commands.beginComputePass();
      for (const [index, stage] of stages.entries()) {
        pass.setPipeline(compiled[index]);
        pass.setBindGroup(0, bindGroups[stage] ??= createBindGroup(compiled[index], stage));
        const count = counts[stage];
        if (count) {
          const x = Math.min(65_535, count);
          pass.dispatchWorkgroups(x, Math.ceil(count / x));
        } else pass.dispatchWorkgroupsIndirect(dispatchBuffer, CHUNK_STAGES.includes(stage) ? 12 : 0);
      }
      pass.end();
      copy?.(commands);
      device.queue.submit([commands.finish()]);
    };
    // Each chunk has its own readback, so its spans are built while the GPU classifies the next. The
    // first also carries the streams and where the parts start.
    const chunks = [];
    const labelBytes = chunkCapacity * BLOCK_PARTS;
    const headBytes = streams.byteLength + words * 4;
    device.queue.writeBuffer(paramsBuffer, 0, Uint32Array.of(words, streamCount, blockCapacity, 0, chunkCount));
    device.queue.writeBuffer(climbParamsBuffer, 0,
      Uint32Array.of(words, streamCount, blockCapacity, NO_CHUNK, chunkCount));
    const single = chunkCount === 1;
    try {
      for (const stages of single ? SINGLE_SUBMISSIONS : SUBMISSIONS) await submit(stages);
      for (let chunk = 0; chunk < chunkCount; chunk++) {
        const head = chunk ? 0 : headBytes;
        const readBuffer = ensureBuffer(BUFFER_READBACK + chunk, head + labelBytes, MAP_READ | COPY_DST);
        if (chunk) device.queue.writeBuffer(paramsBuffer, 12, Uint32Array.of(chunk));
        await submit(single ? SINGLE_CHUNK_STAGES : CHUNK_STAGES, (commands) => {
          if (!chunk) {
            commands.copyBufferToBuffer(streamBuffer, 0, readBuffer, 0, streams.byteLength);
            commands.copyBufferToBuffer(startsBuffer, 0, readBuffer, streams.byteLength, words * 4);
          }
          commands.copyBufferToBuffer(labelBuffer, 0, readBuffer, head, labelBytes);
        });
        const mapped = readBuffer.mapAsync(1);
        // The loop below reports a failure, unless an earlier one ended it.
        mapped.catch(() => {});
        chunks.push([readBuffer, mapped]);
      }
      let table;
      let starts;
      let blockCount;
      for (const [chunk, [readBuffer, mapped]] of chunks.entries()) {
        await mapped;
        const range = readBuffer.getMappedRange();
        if (!chunk) {
          // Later chunks still need these after this buffer is unmapped.
          table = new Uint32Array(range, 0, streams.length).slice();
          starts = new Int32Array(range, streams.byteLength, words).slice();
          blockCount = table.at(STREAM_BLOCK_START - STREAM_STRIDE) + table.at(STREAM_BLOCK_COUNT - STREAM_STRIDE);
          if (blockCount > blockCapacity) break;
        }
        const size = Math.ceil(blockCount / chunkCount);
        consume(starts, new Uint8Array(range, chunk ? 0 : headBytes, labelBytes), table,
          chunk * size, Math.min(blockCount, (chunk + 1) * size));
        readBuffer.unmap();
      }
      return blockCount;
    } finally {
      for (const [readBuffer] of chunks) if (readBuffer.mapState !== "unmapped") readBuffer.unmap();
    }
  }

  function ensureBuffer(slot, size, usage) {
    const current = buffers[slot];
    if (current?.size >= size) return current;
    const maximum = device.limits.maxBufferSize;
    if (size > maximum) throw new RangeError(`WebGPU buffer limit: ${size} > ${maximum}`);
    current?.destroy();
    // Readback buffers are never bound.
    if (slot < BUFFER_READBACK) bindGroups = [];
    return buffers[slot] = device.createBuffer({ size: growCapacity(size, maximum), usage });
  }

  function createBindGroup(pipeline, stage) {
    const slots = { 15: BUFFER_STREAMS, 16: BUFFER_BLOCKS, ...(stage === CLIMB && { 3: BUFFER_CLIMB_PARAMS }) };
    return device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: BINDINGS[stage === CLIMB ? TREE_DOWN : stage].map((binding) => ({
        binding, resource: { buffer: buffers[slots[binding] ?? binding] },
      })),
    });
  }

  function parse(source) {
    if (!source) return [];
    const promise = new Promise((resolve, reject) => queue.push([source, resolve, reject]));
    queuedUnits += source.length;
    if (queuedUnits >= MAX_BATCH_UNITS) void flush();
    else schedule();
    return promise;
  }

  function schedule() {
    if (scheduled || flushing) return;
    scheduled = true;
    queueMicrotask(() => void flush());
  }

  async function flush() {
    if (flushing || queue.length === 0) return;
    flushing = true;
    scheduled = false;
    const requests = queue.splice(0);
    queuedUnits = 0;
    let finished = 0;
    try {
      await run(requests.map(([source]) => source), (starts, labels, streams, from, to) => {
        // A chunk ends one or more sources and may leave the last one open.
        for (; finished < requests.length; finished++) {
          const request = requests[finished];
          const stream = streams.subarray(finished * STREAM_STRIDE, (finished + 1) * STREAM_STRIDE);
          const end = stream[STREAM_BLOCK_START] + stream[STREAM_BLOCK_COUNT];
          request[3] = spansFromStarts(starts, labels, stream, from, Math.min(to, end), request[3]);
          if (end > to) break;
          request[1](request[3].spans);
        }
      });
    } catch (error) {
      for (const request of requests) request[2](error);
    } finally {
      flushing = false;
      if (queue.length > 0) schedule();
    }
  }

  return {
    h: parse, i: () => initialize().then(() => Promise.all(pipelines)), r: run, e: ensureBuffer, b: buffers,
    get d() { return device; },
    get c() { return pipelines; },
    get q() { return bindGroups; },
  };
}

/** Write a source as one byte for each code unit. The features treat all that are not ASCII like "_". */
export function encodeSource(encoder, source, bytes) {
  // Only ASCII fits, because every other code unit takes more than a byte of UTF-8.
  if (encoder.encodeInto(source, bytes).read === source.length) return;
  for (let index = 0; index < source.length; index++) {
    const code = source.charCodeAt(index);
    bytes[index] = code > 127 ? 95 : code;
  }
}

// Round up to a sixteenth of the next power of two (at least 256 bytes): at
// most ~6% slack on large inputs instead of up to 2x, while steadily growing
// inputs still reallocate only after meaningful growth.
function growCapacity(minimum, maximum) {
  const step = Math.max(256, 2 ** (32 - Math.clz32(minimum - 1)) / 16);
  const size = Math.max(256, Math.ceil(minimum / step) * step);
  return size <= maximum ? size : Math.ceil(minimum / 4) * 4;
}
