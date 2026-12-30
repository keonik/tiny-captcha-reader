---
type: decision
summary: "Training works around MPS and other accelerator gaps with reflection padding and a CPU CTC loss."
status: active
date: 2026-12-30
---

# Training on MPS and other accelerators

- As of 2026-12-30 at `keonik/tiny-captcha-reader@149b7d4`, `_affine` in
  `src/captcha_reader/train/augment.py` pads `grid_sample` by reflection: MPS has reflection padding
  for `grid_sample` but not every other mode.
- As of 2026-12-30 at `keonik/tiny-captcha-reader@149b7d4`, `train` in
  `src/captcha_reader/train/loop.py` computes the CTC loss on the CPU: it is missing or unreliable on
  some accelerators.

[Method](../docs/method.md) lists these among its training notes.
