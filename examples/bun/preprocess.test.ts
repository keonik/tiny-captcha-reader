import { expect, test } from "bun:test";
import { encode } from "fast-png";
import { areaWeights, ctcGreedy, pngToInput, resizeArea } from "./preprocess";

const size = { height: 64, width: 192 };

test("area weights sum to one for every output pixel", () => {
  for (const { weights } of areaWeights(777, 192)) {
    expect(weights.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
  }
});

test("a flat image stays flat when resized", () => {
  const src = new Uint8Array(240 * 80 * 3).fill(200);
  const out = resizeArea(src, 240, 80, 192, 64);
  expect(out.length).toBe(192 * 64 * 3);
  expect(new Set(out)).toEqual(new Set([200]));
});

test("smaller images are rejected", () => {
  expect(() => resizeArea(new Uint8Array(100 * 80 * 3), 100, 80, 192, 64)).toThrow("smaller");
});

test.each([
  [4, [255, 0, 0, 255], [1, -1, -1]],
  [3, [255, 0, 0], [1, -1, -1]],
  [2, [255, 0], [1, 1, 1]],
  [1, [0], [-1, -1, -1]],
])("a %i-channel PNG is read as RGB in [-1, 1]", (channels, pixel, expected) => {
  const data = new Uint8Array(240 * 80 * channels);
  for (let i = 0; i < data.length; i += channels) data.set(pixel, i);
  const png = encode({ width: 240, height: 80, data, channels, depth: 8 });
  const input = pngToInput(png, size);
  expect(input.length).toBe(3 * size.height * size.width);
  expected.forEach((v, c) => expect(input[c * size.height * size.width]).toBeCloseTo(v, 5));
});

test("16-bit PNGs are rejected", () => {
  const data = new Uint16Array(240 * 80 * 3);
  const png = encode({ width: 240, height: 80, data, channels: 3, depth: 16 });
  expect(() => pngToInput(png, size)).toThrow("16-bit");
});

test("greedy CTC decoding collapses repeats and drops blanks", () => {
  const classes = 4;
  const frames = [1, 1, 0, 1, 2, 2, 0, 3];
  const logits = new Float32Array(frames.length * classes).fill(-10);
  frames.forEach((k, t) => (logits[t * classes + k] = 10));
  const read = ctcGreedy(logits, frames.length, classes, "ABC");
  expect(read.text).toBe("AABC");
  expect(read.confidence).toBeGreaterThan(0.99);
  expect(read.minCharConfidence).toBeGreaterThan(0.99);
});
