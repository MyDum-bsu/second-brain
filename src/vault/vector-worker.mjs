import { bindDot } from "./vector-simd.mjs";
import { workerData } from "node:worker_threads";
import { READY, scanSegmentSerial } from "./vector-kernel.mjs";

const { ctrlBuf, queryBuf, scoreBuf, packedBuf } = workerData;
const ctrlI = new Int32Array(ctrlBuf);
const q = new Float32Array(queryBuf);
const scores = new Float32Array(scoreBuf);
const packed = new Float32Array(packedBuf);
const dot = workerData.kernel && bindDot(workerData.kernel);
const block = 256;
const count = ctrlI[3];
Atomics.add(ctrlI, READY, 1);
Atomics.notify(ctrlI, READY);
for (;;) {
  const generation = Atomics.load(ctrlI, 0);
  if (generation < 0) break;
  const row = Atomics.add(ctrlI, 5, block);
  if (row >= count) {
    Atomics.wait(ctrlI, 0, generation);
    continue;
  }
  // A ticket protects the current query until its entire range is credited.
  // Read all variable fields after the claim. A delayed worker may be the
  // first to claim a block of the next query without ever going to sleep.
  const dims = ctrlI[2], segCount = ctrlI[4];
  const stop = Math.min(row + block, count);
  for (let s = 0; s < segCount; s++) {
    const start = Math.max(ctrlI[6 + s * 2], row);
    const end = Math.min(ctrlI[7 + s * 2], stop);
    if (start < end) scanSegmentSerial(packed, dims, start, end, q, scores, dot);
  }
  const covered = stop - row;
  if (Atomics.add(ctrlI, 1, covered) + covered === count) Atomics.notify(ctrlI, 1);
}
