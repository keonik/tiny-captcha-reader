// Read captchas with an exported model:  bun read.ts <model folder> <image.png> [...]
import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as ort from "onnxruntime-node";
import { ctcGreedy, PREPROCESSING_VERSION, pngToInput, type Size } from "./preprocess";

export async function loadReader(folder: string) {
  const meta = JSON.parse(readFileSync(join(folder, "model.json"), "utf8")) as {
    alphabet: string;
    input: Size;
    preprocessing: number;
  };
  if (meta.preprocessing !== PREPROCESSING_VERSION) {
    throw new Error(`model needs preprocessing version ${meta.preprocessing}`);
  }
  const session = await ort.InferenceSession.create(join(folder, "model.onnx"), {
    executionProviders: ["cpu"],
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });
  return async (png: Uint8Array) => {
    const { height, width } = meta.input;
    const input = pngToInput(png, meta.input);
    const { logits } = await session.run({
      image: new ort.Tensor("float32", input, [1, 3, height, width]),
    });
    const [, steps, classes] = logits!.dims as [number, number, number];
    return ctcGreedy(logits!.data as Float32Array, steps, classes, meta.alphabet);
  };
}

if (import.meta.main) {
  const [folder, ...images] = process.argv.slice(2);
  if (!folder || images.length === 0) {
    console.error("usage: bun read.ts <model folder> <image.png> [...]");
    process.exit(2);
  }
  const read = await loadReader(folder);
  for (const path of images) {
    const result = await read(readFileSync(path));
    console.log(`${path}\t${result.text}\t${result.confidence.toFixed(4)}`);
  }
}
