export async function openTract(wasm, model, height, width) {
  let e;
  const { instance } = await WebAssembly.instantiate(wasm, {});
  e = instance.exports;
  const bytes = new Uint8Array(model);
  const at = e.alloc(bytes.length) >>> 0;
  new Uint8Array(e.memory.buffer, at, bytes.length).set(bytes);
  const input = e.load(at, bytes.length, height, width) >>> 0;
  if (!input) throw new Error("tract refused the model");
  return {
    run(pixels, length) {
      new Float32Array(e.memory.buffer, input, pixels.length).set(pixels);
      const out = e.run() >>> 0;
      if (!out) throw new Error("tract failed");
      return new Float32Array(e.memory.buffer, out, length).slice();
    },
  };
}
