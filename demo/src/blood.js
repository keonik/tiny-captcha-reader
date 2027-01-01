const REFUSALS = [
  "",
  "the model file is cut short",
  "that is not a model file",
  "the model's shapes do not add up",
  "the model is too big",
  "the model file has bytes to spare",
];

function check(status) {
  if (status !== 0) throw new Error(REFUSALS[status] ?? `engine refused (${status})`);
}

export async function openBlood(wasm, model) {
  const { instance } = await WebAssembly.instantiate(wasm, {});
  const e = instance.exports;
  e.__wasm_call_ctors();

  const alloc = (bytes) => {
    const at = e.blood_alloc(bytes, 16) >>> 0;
    if (at === 0) throw new Error("out of memory");
    return at;
  };
  const bytes = new Uint8Array(model);
  const modelAt = alloc(bytes.length || 1);
  new Uint8Array(e.memory.buffer, modelAt, bytes.length).set(bytes);

  const infoAt = alloc(9 * 4);
  check(e.engine_open(modelAt, bytes.length, infoAt, 9));
  const [weightLen, actLen, paddedLen, height, width, steps, classes, alphabetAt] =
    new Uint32Array(e.memory.buffer, infoAt, 9);
  const alphabet = new TextDecoder().decode(bytes.subarray(alphabetAt, alphabetAt + classes - 1));

  const floats = (n) => [alloc(4 * n || 4), n];
  const weights = floats(weightLen);
  const input = floats(3 * height * width);
  const logits = floats(steps * classes);
  const a = floats(actLen);
  const b = floats(actLen);
  const padded = floats(paddedLen);
  check(e.engine_prepare(modelAt, bytes.length, ...weights));

  return {
    alphabet,
    height,
    width,
    steps,
    classes,
    memoryBytes: () => e.memory.buffer.byteLength,
    run(pixels) {
      new Float32Array(e.memory.buffer, input[0], input[1]).set(pixels);
      check(
        e.engine_run(modelAt, bytes.length, ...weights, ...input, ...logits, ...a, ...b, ...padded),
      );
      return new Float32Array(e.memory.buffer, logits[0], logits[1]).slice();
    },
  };
}
