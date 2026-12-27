import { BUFFER_LABELS } from "../../core/src/gpu.js";
import { createInspectableRuntime as createRuntime } from "../../core/src/inspect.js";
import { spansFromStarts } from "../../core/src/spans.js";
import { benchmarkLabelReadback } from "./readback.js";

const MAP_READ = 1;
const COPY_SRC = 4;
const COPY_DST = 8;
const QUERY_RESOLVE = 512;
const MAX_TIMESTAMPS = 4096;
// In the order of the runtime's pipelines.
const PASS_NAMES = [
  "mark", "arrange", "describe", "local_states", "scan_blocks", "scan_prefixes",
  "mix_states", "tree_global", "tree_down", "classify",
];

/** Benchmark-only phase profiler. Nothing in this module is bundled by core. */
export async function profileHighlight(source, {
  runner = createRuntime(),
  target,
  compareReadback = true,
  profileGpuPasses = false,
} = {}) {
  let started = performance.now();
  await runner.initialize();
  const initializationMs = performance.now() - started;
  if (!source) return { phases: { initializationMs }, spans: [] };

  const { device } = runner;
  const passTimer = profileGpuPasses && device.features?.has?.("timestamp-query") ? timePasses(runner) : null;
  const { queue } = device;
  const { submit } = queue;
  let submitted;
  queue.submit = (commands) => {
    submitted ??= performance.now();
    return submit.call(queue, commands);
  };
  let state;
  let tokens = 0;
  let lastChunk = 0;
  let labeled = 0;
  let reconstructionMs = 0;
  started = performance.now();
  try {
    await runner.run([source], (starts, labels, stream, from, to) => {
      labeled = performance.now();
      state = spansFromStarts(starts, labels, stream, from, to, state);
      reconstructionMs += performance.now() - labeled;
      lastChunk = state.part - tokens;
      tokens = state.part;
    });
  } finally {
    // The device's own method is on its prototype.
    delete queue.submit;
    passTimer?.stop();
  }
  const { spans } = state;
  const domStarted = performance.now();
  if (target) renderSpans(target, source, spans);
  const finished = performance.now();
  // Run experimental comparisons after the primary timing so their extra
  // pipelines and synchronization cannot contaminate the highlight total.
  // The label buffer keeps the last chunk only.
  const readbackComparison = compareReadback
    ? await benchmarkLabelReadback(device, runner.buffers[BUFFER_LABELS], lastChunk)
    : null;
  const gpuPasses = await passTimer?.read();
  return {
    tokens,
    spans: spans.length,
    phases: {
      initializationMs,
      // Text to bytes, buffers, and uploads.
      preparationMs: submitted - started,
      // Until the last labels arrive. Spans are rebuilt meanwhile, except those of the last chunk.
      gpuMs: labeled - submitted,
      ...(gpuPasses ? { gpuPasses } : {}),
      reconstructionMs,
      domMs: finished - domStarted,
      totalMs: finished - started,
    },
    readbackComparison,
  };
}

/** Give every dispatch a compute pass of its own with timestamps, until stopped. */
function timePasses({ device, pipelines }) {
  const querySet = device.createQuerySet({ type: "timestamp", count: MAX_TIMESTAMPS });
  const names = [];
  const { createCommandEncoder } = device;
  device.createCommandEncoder = (...options) => {
    const encoder = createCommandEncoder.apply(device, options);
    const { beginComputePass } = encoder;
    encoder.beginComputePass = () => {
      let pass;
      return {
        setPipeline(pipeline) {
          pass?.end();
          const index = names.push(PASS_NAMES[pipelines.indexOf(pipeline)]) - 1;
          pass = beginComputePass.call(encoder, {
            timestampWrites: { querySet, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 },
          });
          pass.setPipeline(pipeline);
        },
        setBindGroup: (...group) => pass.setBindGroup(...group),
        dispatchWorkgroups: (...counts) => pass.dispatchWorkgroups(...counts),
        dispatchWorkgroupsIndirect: (...at) => pass.dispatchWorkgroupsIndirect(...at),
        end: () => pass.end(),
      };
    };
    return encoder;
  };
  return {
    stop() { delete device.createCommandEncoder; },
    async read() {
      const size = names.length * 16;
      const resolved = device.createBuffer({ size, usage: QUERY_RESOLVE | COPY_SRC });
      const readback = device.createBuffer({ size, usage: MAP_READ | COPY_DST });
      const encoder = device.createCommandEncoder();
      encoder.resolveQuerySet(querySet, 0, names.length * 2, resolved, 0);
      encoder.copyBufferToBuffer(resolved, 0, readback, 0, size);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(1);
      const times = new BigUint64Array(readback.getMappedRange());
      const passes = {};
      for (const [index, name] of names.entries()) {
        passes[name] = (passes[name] ?? 0) + Number(times[index * 2 + 1] - times[index * 2]) / 1e6;
      }
      for (const resource of [querySet, resolved, readback]) resource.destroy();
      return passes;
    },
  };
}

function renderSpans(target, source, spans) {
  const fragment = document.createDocumentFragment();
  for (const span of spans) {
    const value = source.slice(span.start, span.end);
    if (span.type === "plain") fragment.append(document.createTextNode(value));
    else {
      const element = document.createElement("span");
      element.className = `syntax-${span.type}`;
      element.textContent = value;
      fragment.append(element);
    }
  }
  target.replaceChildren(fragment);
}
