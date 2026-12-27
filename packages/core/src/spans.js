import { syntaxClassNames } from "./constants.js";

// Each label byte holds the class in its low four bits and a confidence level
// in its high four. A span reports the lowest confidence among its parts.
//
// Parts [from, to) are appended to spans, continuing its last span, so a large
// source can be rebuilt in pieces as its labels arrive.
export function spansFromRanges(ranges, labels, labelOffset = 0, from = 0, to = ranges.length >> 1, spans = []) {
  // The open span's class and confidence level stay in integers; names and
  // fractions are only produced when a span starts or its confidence drops.
  let previous = spans[spans.length - 1];
  let type = previous ? syntaxClassNames.indexOf(previous.type) : -1;
  let level = previous ? previous.confidence * 16 - 1 : 0;
  for (let index = from; index < to; index++) {
    const start = ranges[index * 2];
    const labelIndex = labelOffset + index;
    const label = labels[labelIndex >> 2] >> ((labelIndex & 3) * 8) & 255;
    // Class codes without a name are plain.
    const next = (label & 15) < syntaxClassNames.length ? label & 15 : 0;
    if (next === type && previous.end === start) {
      previous.end = ranges[index * 2 + 1];
      if (label >> 4 < level) {
        level = label >> 4;
        previous.confidence = (level + 1) / 16;
      }
    } else {
      type = next;
      level = label >> 4;
      previous = { type: syntaxClassNames[type], start, end: ranges[index * 2 + 1], confidence: (level + 1) / 16 };
      spans.push(previous);
    }
  }
  return spans;
}

/**
 * Build the spans of the parts in blocks [from, to) of one stream, whose labels start at block from.
 *
 * starts has a bit for each code unit that starts a part. It must be an Int32Array, because engines keep
 * words above 2^31 as floating-point numbers. The parts of a stream cover its text, so a span ends where
 * the next one starts, and the last one ends with the text.
 */
export function spansFromStarts(starts, labels, stream, from, to, state) {
  const [textStart, textEnd, , partCount, blockStart] = stream;
  state ??= { spans: [], part: 0, next: textStart, type: -1, level: 0, start: 0 };
  // Between calls the state keeps the place after the last part's start, not the rest of its word:
  // a field that holds small integers and then a large one makes engines discard compiled code.
  let { spans, part, next, type, level, start } = state;
  let word = next >> 5;
  let bits = starts[word] & -1 << next;
  const base = (blockStart - from) * 32;
  const end = Math.min(partCount, (to - blockStart) * 32);
  while (part < end) {
    if (bits === 0) {
      bits = starts[++word];
      continue;
    }
    const label = labels[base + part++];
    if ((label & 15) !== type) {
      const at = (word << 5 | 31 - Math.clz32(bits & -bits)) - textStart;
      if (type >= 0) spans.push({ type: syntaxClassNames[type], start, end: at, confidence: (level + 1) / 16 });
      type = label & 15;
      level = label >> 4;
      start = at;
    } else if (label >> 4 < level) level = label >> 4;
    bits &= bits - 1;
  }
  next = bits === 0 ? word + 1 << 5 : word << 5 | 31 - Math.clz32(bits & -bits);
  if (part === partCount) {
    spans.push({ type: syntaxClassNames[type], start, end: textEnd - textStart, confidence: (level + 1) / 16 });
  }
  return { spans, part, next, type, level, start };
}
