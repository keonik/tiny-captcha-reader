import { ctcGreedy, resizeArea } from "../../examples/bun/preprocess";

export async function toInput(blob, { width, height }) {
  const bitmap = await createImageBitmap(blob, {
    premultiplyAlpha: "none",
    colorSpaceConversion: "none",
  });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  const rgba = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const rgb = new Uint8Array(bitmap.width * bitmap.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  const small = resizeArea(rgb, bitmap.width, bitmap.height, width, height);
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out[c * plane + i] = (small[i * 3 + c] / 255 - 0.5) / 0.5;
  }
  return out;
}

export const read = (logits, meta) => {
  const classes = Array.from(meta.alphabet).length + 1;
  return ctcGreedy(logits, logits.length / classes, classes, meta.alphabet);
};
