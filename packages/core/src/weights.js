import { EMBEDDING_WEIGHTS, MATRIX_WEIGHTS, WEIGHT_RANGES, WEIGHTS } from "./model.runtime.generated.js";

/** Expand the promoted weight symbols into the half-float matrices, the embeddings
 * in bytes behind them, and the float vectors the shader reads. */
export function preparePromotedWeights() {
  const matrices = new Uint16Array(MATRIX_WEIGHTS + EMBEDDING_WEIGHTS / 2);
  const embeddings = new Uint8Array(matrices.buffer, MATRIX_WEIGHTS * 2);
  const vectors = new Float32Array(WEIGHTS.length - MATRIX_WEIGHTS - EMBEDDING_WEIGHTS);
  const integer = (index) => {
    const code = WEIGHTS.charCodeAt(index);
    const value = code >= 97 ? code - 71 : code >= 65 ? code - 65 : code >= 48 ? code + 4 : code === 45 ? 62 : 63;
    return value & 1 ? -(value + 1) / 2 : value / 2;
  };
  // The matrices hold whole numbers up to 32, which are easily packed as half floats.
  for (let index = 0; index < MATRIX_WEIGHTS; index++) {
    const value = integer(index);
    const size = Math.abs(value);
    const exponent = 31 - Math.clz32(size);
    if (size) matrices[index] = (value < 0) << 15 | exponent + 15 << 10 | size << 10 - exponent & 1023;
  }
  let index = MATRIX_WEIGHTS;
  // Sixteen more than their values, so that none is negative.
  for (; index < MATRIX_WEIGHTS + EMBEDDING_WEIGHTS; index++) embeddings[index - MATRIX_WEIGHTS] = integer(index) + 16;
  const start = index;
  for (let range = 0; range < WEIGHT_RANGES.length; range += 2) {
    for (const end = index + WEIGHT_RANGES[range]; index < end; index++) {
      vectors[index - start] = integer(index) * WEIGHT_RANGES[range + 1];
    }
  }
  return [matrices, vectors];
}
