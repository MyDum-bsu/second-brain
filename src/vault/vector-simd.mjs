// Build one fixed dot-product function using Node's WebAssembly runtime.
// No corpus bytes, dimensions or other inputs enter the program.
// Opcode reference: https://github.com/WebAssembly/simd/blob/main/proposals/simd/BinarySIMD.md
const uleb = n => n < 128 ? [n] : [(n & 127) | 128, ...uleb(n >>> 7)];
const section = (id, data) => [id, ...uleb(data.length), ...data];
const get = i => [0x20, i];
const set = i => [0x21, i];
const simd = op => [0xfd, ...uleb(op)];

// Each pass processes 16 components. The query has been expanded to doubles
// once per scan. The two accumulators preserve the scalar kernel's four sums.
function pair(sum, offset) {
  return [
    ...get(sum),
    ...get(0), ...simd(0x5d), 3, offset, // Load two packed floats.
    ...simd(0x5f),                     // Promote both to f64.
    ...get(1), ...simd(0), 4, 2 * offset,
    ...simd(0xf2), ...simd(0xf0),      // Multiply, then add without contraction.
    ...set(sum),
  ];
}

function sumLanes(i) {
  return [...get(i), ...simd(0x21), 0, ...get(i), ...simd(0x21), 1, 0xa0];
}

function compile() {
  // dot(rowStart, queryStart, queryEnd) -> f32. All pointers are byte offsets.
  const body = [
    1, 2, 0x7b, // Two zero-initialized v128 locals.
    0x03, 0x40, // loop
    ...Array.from({ length: 8 }, (_, i) => pair(3 + i % 2, i * 8)).flat(),
    ...get(0), 0x41, 0xc0, 0, 0x6a, ...set(0), // rowStart += 64
    ...get(1), 0x41, 0x80, 1, 0x6a, 0x22, 1,   // queryStart += 128
    ...get(2), 0x49, 0x0d, 0,                 // repeat while queryStart < queryEnd
    0x0b,
    ...sumLanes(3), ...sumLanes(4), 0xa0, 0xb6, 0x0b,
  ];
  return new WebAssembly.Module(Uint8Array.from([
    0, 97, 115, 109, 1, 0, 0, 0,
    ...section(1, [1, 0x60, 3, 0x7f, 0x7f, 0x7f, 1, 0x7d]),
    ...section(2, [1, 1, 109, 1, 118, 2, 3, 1, ...uleb(65536)]), // Shared memory m.v.
    ...section(3, [1, 0]),
    ...section(7, [1, 3, 100, 111, 116, 0, 0]), // Export dot.
    ...section(10, [1, ...uleb(body.length), ...body]),
  ]));
}

let program;
export function matrixKernel(dims, count) {
  if (!Number.isSafeInteger(dims) || !Number.isSafeInteger(count) || dims <= 0 || count <= 0 || dims % 16) return null;
  const offset = dims * count * 4;
  const size = offset + dims * 8;
  if (size >= 2 ** 32) return null;
  const pages = Math.ceil(size / 65536);
  try {
    program ??= compile();
    const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
    return { memory, program, dims, offset };
  } catch {
    // A restricted runtime may disable WebAssembly, SIMD or shared memory.
    return null;
  }
}

export function bindDot({ memory, program, dims, offset }) {
  const { dot } = new WebAssembly.Instance(program, { m: { v: memory } }).exports;
  const stride = dims * 4, end = offset + dims * 8;
  return row => dot(row * stride, offset, end);
}
