const ORT = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];
const GPU = ["ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"];
const ort = (dir, model, threads = 1, provider = "wasm") => ({
  kind: "ort",
  dir,
  files: provider === "webgpu" ? GPU : ORT,
  model,
  threads,
  provider,
});
const own = (model) => ({ kind: "blood", dir: "blood", files: ["blood.js", "engine.wasm"], model });
const tract = (model, wasm = "tract.wasm") => ({ kind: "tract", dir: "tract", files: ["tract.js", wasm], model });

export const CONTENDERS = {
  "ort-1t": ort("ort-stock", "model.onnx"),
  "ort-4t": ort("ort-stock", "model.onnx", 4),
  "ort-webgpu": ort("ort-stock", "model.onnx", 1, "webgpu"),
  "ort-1t-int8": ort("ort-stock", "model-int8.onnx"),
  "ort-1t-int8-compute": ort("ort-stock", "model-static8.onnx"),
  "ort-reduced-1t": ort("ort-reduced", "model.ort"),
  "ort-reduced-4t": ort("ort-reduced", "model.ort", 4),
  "ort-reduced-1t-int8": ort("ort-reduced", "model-int8.ort"),
  tract: tract("model.onnx"),
  "tract-int8": tract("model-int8.onnx"),
  "tract-small": tract("model.onnx", "tract-z.wasm"),
  blood: own("model.ctcr"),
  "blood-int8": own("model-int8.ctcr"),
};

for (const [name, contender] of Object.entries(CONTENDERS)) {
  if (contender.kind === "ort") CONTENDERS[`${name}-preload`] = { ...contender, preload: true };
}
