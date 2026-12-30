import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pngToInput } from "./preprocess";
import { loadReader } from "./read";

const [folder, ...images] = process.argv.slice(2);
const meta = JSON.parse(readFileSync(join(folder!, "model.json"), "utf8"));
const read = await loadReader(folder!);
const out = [];
for (const path of images) {
  const png = readFileSync(path);
  out.push({ tensor: Array.from(pngToInput(png, meta.input)), ...(await read(png)) });
}
console.log(JSON.stringify(out));
