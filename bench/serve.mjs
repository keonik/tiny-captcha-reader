import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize, resolve } from "node:path";
import { gzipSync } from "node:zlib";

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".png": "image/png",
};

export function serve(folder, { port = 0, bytesPerSecond = 0, latencyMs = 0 } = {}) {
  const root = resolve(folder);
  const packed = new Map();
  const served = new Set();
  const hits = [];
  let sharedLineFreeAt = 0;
  const server = createServer(async (request, response) => {
    let path = decodeURIComponent(new URL(request.url, "http://x").pathname);
    if (path.endsWith("/")) path += "index.html";
    const file = join(root, normalize(path));
    hits.push(path);
    let body;
    try {
      if (!file.startsWith(root)) throw new Error("outside");
      body = await readFile(file);
    } catch {
      response.writeHead(404).end("not found");
      return;
    }
    const headers = {
      "content-type": TYPES[extname(file)] ?? "application/octet-stream",
      "cache-control": "public, max-age=3600",
      "cross-origin-opener-policy": "same-origin",
      "cross-origin-embedder-policy": "require-corp",
    };
    const accepted = request.headers["accept-encoding"] ?? "";
    const smaller = await readFile(`${file}.br`).catch(() => null);
    if (smaller) {
      body = smaller;
      headers["content-encoding"] = "br";
    } else if (accepted.includes("gzip") && extname(file) !== ".png") {
      if (!packed.has(file)) packed.set(file, gzipSync(body, { level: 9 }));
      body = packed.get(file);
      headers["content-encoding"] = "gzip";
    }
    if (extname(file) !== ".png") served.add(headers["content-encoding"] ?? "as is");
    headers["content-length"] = body.length;
    if (bytesPerSecond) {
      const now = performance.now();
      sharedLineFreeAt = Math.max(sharedLineFreeAt, now + latencyMs) + (body.length / bytesPerSecond) * 1000;
      await new Promise((done) => setTimeout(done, sharedLineFreeAt - now));
    }
    response.writeHead(200, headers).end(body);
  });
  return new Promise((done) => {
    server.listen(port, "127.0.0.1", () =>
      done({ url: `http://127.0.0.1:${server.address().port}/`, served, hits, close: () => server.close() }),
    );
  });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [folder, port = "8000"] = process.argv.slice(2);
  if (!folder) {
    console.error("usage: node bench/serve.mjs FOLDER [PORT]");
    process.exit(2);
  }
  const { url } = await serve(folder, { port: Number(port) });
  console.log(url);
}
