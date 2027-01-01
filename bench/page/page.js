import { read, toInput } from "../../demo/src/input.js";
import { CONTENDERS } from "./contenders.js";

const here = (path) => new URL(path, document.baseURI).href;
const get = async (path) => {
  const response = await fetch(here(path));
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
};
const bytes = async (path) => new Uint8Array(await (await get(path)).arrayBuffer());

async function open(c, meta) {
  const { height, width } = meta.input;
  const dir = `engines/${c.dir}/`;
  const model = `models/${c.model}`;
  if (c.kind === "ort") {
    const [main, loader, wasm] = c.files.map((f) => dir + f);
    let early = [];
    if (c.preload) {
      const link = Object.assign(document.createElement("link"), { rel: "modulepreload" });
      link.href = here(loader);
      document.head.append(link);
      early = [bytes(model), bytes(wasm)];
    }
    const [ort, modelBytes, wasmBinary] = await Promise.all([import(here(main)), ...early]);
    ort.env.wasm.wasmPaths = here(dir);
    if (wasmBinary) ort.env.wasm.wasmBinary = wasmBinary;
    ort.env.wasm.numThreads = c.threads;
    ort.env.logLevel = "error";
    const session = await ort.InferenceSession.create(modelBytes ?? (await bytes(model)), {
      executionProviders: [c.provider],
    });
    return async (pixels) => {
      const image = new ort.Tensor("float32", pixels, [1, 3, height, width]);
      return (await session.run({ image })).logits.data;
    };
  }
  const [host, wasm, file] = await Promise.all([
    import(here(dir + c.files[0])),
    bytes(dir + c.files[1]),
    bytes(model),
  ]);
  if (c.kind === "blood") {
    const reader = await host.openBlood(wasm, file);
    return async (pixels) => reader.run(pixels);
  }
  const reader = await host.openTract(wasm, file, height, width);
  const length = (width / 4) * (Array.from(meta.alphabet).length + 1);
  return async (pixels) => reader.run(pixels, length);
}

const input = async (split, i, meta) =>
  toInput(await (await get(`images/${split}/${String(i).padStart(6, "0")}.png`)).blob(), meta.input);

async function start() {
  const c = CONTENDERS[new URL(location.href).searchParams.get("c")];
  if (!c) return { empty: true };
  const meta = await (await get("models/model.json")).json();
  const [run, first] = await Promise.all([open(c, meta), input("test", 0, meta)]);
  const readyMs = performance.now();
  const answer = read(await run(first), meta).text;
  const firstMs = performance.now();

  window.time = async (warm, count) => {
    const inputs = [];
    for (let i = 0; i < 64; i++) inputs.push(await input("test", i, meta));
    for (let i = 0; i < warm; i++) await run(inputs[i % 64]);
    const times = [];
    for (let i = 0; i < count; i++) {
      const began = performance.now();
      await run(inputs[i % 64]);
      times.push(performance.now() - began);
    }
    return times;
  };
  window.answers = async (split, count) => {
    const out = [];
    for (let i = 0; i < count; i++) {
      out.push(read(await run(await input(split, i, meta)), meta).text);
    }
    return out;
  };
  return { readyMs, firstMs, answer, isolated: crossOriginIsolated };
}

start().then(
  (result) => (window.result = result),
  (error) => (window.result = { error: String(error?.message ?? error) }),
);
