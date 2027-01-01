import { readFileSync, writeFileSync } from "node:fs";
import { openBlood } from "../demo/src/blood.js";

const [wasm, model, inputs, out] = process.argv.slice(2);
const reader = await openBlood(readFileSync(wasm), readFileSync(model));
const data = readFileSync(inputs);
const all = new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
const size = 3 * reader.height * reader.width;
const logits = new Float32Array((all.length / size) * reader.steps * reader.classes);
for (let i = 0; i < all.length / size; i++) {
  logits.set(reader.run(all.subarray(i * size, (i + 1) * size)), i * reader.steps * reader.classes);
}
writeFileSync(out, logits);
