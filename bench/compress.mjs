import { readdir, readFile, writeFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { promisify } from "node:util";
import { brotliCompress, constants } from "node:zlib";

const [folder] = process.argv.slice(2);
const packed = new Set([".png", ".br"]);
const entries = await readdir(folder, { recursive: true, withFileTypes: true });
await Promise.all(
  entries
    .filter((e) => e.isFile() && !packed.has(extname(e.name)))
    .map(async (e) => {
      const path = join(e.parentPath, e.name);
      const body = await readFile(path);
      const small = await promisify(brotliCompress)(body, {
        params: { [constants.BROTLI_PARAM_QUALITY]: 11, [constants.BROTLI_PARAM_SIZE_HINT]: body.length },
      });
      await writeFile(`${path}.br`, small);
    }),
);
