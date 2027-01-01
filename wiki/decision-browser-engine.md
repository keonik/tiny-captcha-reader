---
type: decision
summary: How the Blood engine is shaped, and what it leaves out.
status: active
date: 2026-12-30
---

# The Blood engine

As of 2026-12-30.

- The caller owns every buffer and the module keeps no state, so the engine needs no `unsafe` and no
  handles.
- Every count in a model file is bounded and checked against the bytes present before anything is
  allocated from it (`engine/format.blood`, `engine/format_tests.blood`).
- One kernel serves conv 3x3, dilated conv and linear: activations are channels-last and a tap is a
  fixed offset into a zero-bordered copy of the input. Four positions by eight channels was kept: a
  six-position tile measured no faster in Node on an M4 Max (12.2 against 12.3 ms, one unchecked Node run).
- 8-bit means weights only, expanded to f32 at load: it buys size, not speed.
- No relaxed SIMD: baseline `simd128` only.
