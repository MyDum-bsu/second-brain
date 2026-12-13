// The first 16 slots hold the generation, rows covered, dimensions,
// row count, segment count, cursor and five pairs of range boundaries.
export const READY = 16;

export function scanSegmentSerial(packed, dims, start, end, q, out, dot) {
  if (dot) {
    for (let row = start; row < end; row++) out[row] = dot(row);
    return;
  }
  for (let row = start; row < end; row++) {
    const base = row * dims;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    let i = 0;
    const dm4 = dims - (dims % 4);
    for (; i < dm4; i += 4) {
      s0 += q[i] * packed[base + i];
      s1 += q[i + 1] * packed[base + i + 1];
      s2 += q[i + 2] * packed[base + i + 2];
      s3 += q[i + 3] * packed[base + i + 3];
    }
    for (; i < dims; i++) s0 += q[i] * packed[base + i];
    out[row] = (s0 + s1) + (s2 + s3);
  }
}
