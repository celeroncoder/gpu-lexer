import { createRuntime } from "./gpu.js";
import { preparePromotedWeights } from "./weights.js";

// Readable access to runtime internals for tests and the benchmark profiler.
// The public build never imports this module.
export function createInspectableRuntime(options = {}) {
  const runtime = createRuntime(
    preparePromotedWeights,
    options.gpu === undefined ? globalThis.navigator?.gpu : options.gpu,
    options.device,
    options.shader,
    options.run,
  );
  return {
    parse: runtime.h,
    initialize: runtime.i,
    run: runtime.r,
    ensureBuffer: runtime.e,
    buffers: runtime.b,
    get device() { return runtime.d; },
    get pipelines() { return runtime.c; },
    get bindGroups() { return runtime.q; },
  };
}
