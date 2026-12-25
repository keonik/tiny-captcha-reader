// Image -> model input and CTC decoding. Mirrors captcha_reader/data/preprocess.py and
// captcha_reader/model/ctc.py step for step.
import { decode } from "fast-png";

export const PREPROCESSING_VERSION = 1;

export type Size = { height: number; width: number };

export function areaWeights(
  srcSize: number,
  dstSize: number,
): { start: number; weights: number[] }[] {
  const scale = srcSize / dstSize;
  return Array.from({ length: dstSize }, (_, d) => {
    const lo = d * scale;
    const hi = lo + scale;
    const start = Math.floor(lo);
    const end = Math.min(srcSize, Math.ceil(hi));
    const weights: number[] = [];
    for (let s = start; s < end; s++) weights.push((Math.min(s + 1, hi) - Math.max(s, lo)) / scale);
    return { start, weights };
  });
}

/** Area-averaging downscale of packed RGB. */
export function resizeArea(
  src: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  dstWidth: number,
  dstHeight: number,
): Uint8Array {
  if (srcWidth < dstWidth || srcHeight < dstHeight) {
    throw new Error(
      `${srcWidth}x${srcHeight} is smaller than the ${dstWidth}x${dstHeight} input`,
    );
  }
  const xs = areaWeights(srcWidth, dstWidth);
  const ys = areaWeights(srcHeight, dstHeight);
  const horizontal = new Float32Array(srcHeight * dstWidth * 3);
  for (let y = 0; y < srcHeight; y++) {
    for (let x = 0; x < dstWidth; x++) {
      const { start, weights } = xs[x]!;
      for (let c = 0; c < 3; c++) {
        let acc = 0;
        for (let k = 0; k < weights.length; k++) {
          acc += weights[k]! * src[(y * srcWidth + start + k) * 3 + c]!;
        }
        horizontal[(y * dstWidth + x) * 3 + c] = acc;
      }
    }
  }
  const out = new Uint8Array(dstWidth * dstHeight * 3);
  for (let y = 0; y < dstHeight; y++) {
    const { start, weights } = ys[y]!;
    for (let x = 0; x < dstWidth; x++) {
      for (let c = 0; c < 3; c++) {
        let acc = 0;
        for (let k = 0; k < weights.length; k++) {
          acc += weights[k]! * horizontal[((start + k) * dstWidth + x) * 3 + c]!;
        }
        out[(y * dstWidth + x) * 3 + c] = Math.max(0, Math.min(255, Math.round(acc)));
      }
    }
  }
  return out;
}

/** Decode an 8-bit gray, gray+alpha, RGB or RGBA PNG to packed RGB. Alpha is dropped. */
export function pngToRgb(png: Uint8Array): { data: Uint8Array; width: number; height: number } {
  const image = decode(png);
  if (image.palette) throw new Error("unsupported PNG kind: palette");
  if (image.depth !== 8) throw new Error(`unsupported PNG kind: ${image.depth}-bit`);
  const { width, height, channels } = image;
  const colour = channels >= 3;
  const data = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    for (let c = 0; c < 3; c++) {
      data[i * 3 + c] = image.data[i * channels + (colour ? c : 0)]!;
    }
  }
  return { data, width, height };
}

/** PNG bytes -> 3xHxW float input in [-1, 1]. */
export function pngToInput(png: Uint8Array, { width, height }: Size): Float32Array {
  const image = pngToRgb(png);
  const hwc = resizeArea(image.data, image.width, image.height, width, height);
  const out = new Float32Array(3 * height * width);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      for (let c = 0; c < 3; c++) {
        out[c * height * width + y * width + x] = (hwc[(y * width + x) * 3 + c]! / 255 - 0.5) / 0.5;
      }
    }
  }
  return out;
}

export function ctcGreedy(
  logits: Float32Array,
  steps: number,
  classes: number,
  alphabet: string,
): { text: string; confidence: number; minCharConfidence: number } {
  const characters = Array.from(alphabet);
  let text = "";
  let previous = 0;
  let minChar = 1;
  let logPath = 0;
  for (let t = 0; t < steps; t++) {
    const row = logits.subarray(t * classes, (t + 1) * classes);
    let best = 0;
    let max = -Infinity;
    for (let k = 0; k < classes; k++) {
      if (row[k]! > max) {
        max = row[k]!;
        best = k;
      }
    }
    let sum = 0;
    for (let k = 0; k < classes; k++) sum += Math.exp(row[k]! - max);
    const prob = 1 / sum;
    logPath += Math.log(Math.max(prob, 1e-9));
    if (best !== 0 && best !== previous) {
      text += characters[best - 1];
      minChar = Math.min(minChar, prob);
    }
    previous = best;
  }
  return { text, confidence: Math.exp(logPath), minCharConfidence: text ? minChar : 0 };
}
