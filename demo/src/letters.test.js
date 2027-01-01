import { expect, test } from "bun:test";
import { judge, lettersRead } from "./letters.js";

const logits = (frames, alphabet) => {
  const classes = alphabet.length + 1;
  const out = new Float32Array(frames.length * classes);
  frames.forEach(([c, score], step) => {
    out[step * classes + (c ? alphabet.indexOf(c) + 1 : 0)] = score;
  });
  return out;
};

test("a letter stands at the surest slice of its run", () => {
  const frames = [[""], ["A", 3], ["A", 9], ["A", 4], [""], ["B", 5]].map(([c, s = 9]) => [c, s]);
  expect(lettersRead(logits(frames, "AB"), "AB")).toEqual([
    { c: "A", at: 2.5 / 6 },
    { c: "B", at: 5.5 / 6 },
  ]);
});

test("a blank between two runs of one letter makes two letters", () => {
  const frames = [["A", 9], ["", 9], ["A", 9]];
  expect(lettersRead(logits(frames, "AB"), "AB").map((l) => l.c)).toEqual(["A", "A"]);
});

test("a right read", () => {
  expect(judge("K7OH4", "K7OH4")).toEqual({
    right: true,
    off: [false, false, false, false, false],
    verdict: "✓ Read right",
  });
});

test("one wrong character is named with the right one", () => {
  const got = judge("0JM4B", "OJM4B");
  expect(got.verdict).toBe("✗ Read a zero. It was the letter O.");
  expect(got.off).toEqual([true, false, false, false, false]);
});

test("several wrong characters are each named", () => {
  const got = judge("A8CD0", "ABCDO");
  expect(got.verdict).toBe(
    "✗ Read an eight. It was the letter B. Read a zero. It was the letter O.",
  );
  expect(got.off).toEqual([false, true, false, false, true]);
});

test("a read that is too long marks the extra letter", () => {
  const got = judge("ABXCDE", "ABCDE");
  expect(got.verdict).toBe("✗ Read the letter X, which was not there.");
  expect(got.off).toEqual([false, false, true, false, false, false]);
});

test("a read that is too short names the missed letter", () => {
  const got = judge("ABDE", "ABCDE");
  expect(got.verdict).toBe("✗ Missed the letter C.");
  expect(got.off).toEqual([false, false, false, false]);
});

test("an empty read", () => {
  expect(judge("", "ABCDE")).toEqual({
    right: false,
    off: [],
    verdict: "✗ Read nothing. It was ABCDE.",
  });
});
