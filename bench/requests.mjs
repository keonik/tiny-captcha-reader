import * as playwright from "../demo/node_modules/playwright/index.mjs";
import { CONTENDERS } from "./page/contenders.js";
import { serve } from "./serve.mjs";

const [kind = "chromium"] = process.argv.slice(2);
const site = new URL("site", import.meta.url).pathname;
const server = await serve(site);
const browser = await playwright[kind].launch(kind === "chromium" ? { channel: "chromium", args: ["--enable-unsafe-webgpu"] } : {});
let failed = false;
for (const name of Object.keys(CONTENDERS)) {
  const context = await browser.newContext();
  const page = await context.newPage();
  server.hits.length = 0;
  const encodings = new Set();
  context.on("response", (r) => {
    const path = new URL(r.url()).pathname;
    if (/\.(wasm|onnx|ort|ctcr|mjs)$/.test(path)) encodings.add(r.headers()["content-encoding"] ?? "as is");
  });
  await page.goto(`${server.url}?c=${name}`);
  await page.waitForFunction(() => window.result, null, { timeout: 180_000 });
  const result = await page.evaluate(() => window.result);
  await page.waitForTimeout(500);
  const seen = server.hits;
  const twice = [...new Set(seen.filter((p, i) => seen.indexOf(p) !== i))];
  const again = twice.filter((p) => !p.endsWith(".mjs"));
  const ok = !result.error && encodings.size === 1 && encodings.has("br") && !again.length;
  failed ||= !ok;
  console.log(`${name}: ${result.error ?? result.answer} ${[...encodings]} ${twice.length ? `fetched twice: ${twice.join(" ")}` : "each file once"}`);
  await context.close();
}
await browser.close();
server.close();
process.exit(failed ? 1 : 0);
