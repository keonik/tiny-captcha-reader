---
type: decision
summary: What the public demo page ships, and why.
status: active
date: 2026-12-31
---

# The public demo

As of 2026-12-31 on the branch that adds `demo/`.

- The model it ships is released under Apache-2.0 (the owner, 2027-01-01), with a download link.
- The page reads with the Blood engine and 8-bit weights only. ONNX Runtime Web as a second choice
  would add its runtime and model to what a visitor can fetch and need `blob:` scripts in the policy,
  for reads that are the same.
- "Keep reading" starts off, so opening the page fetches one captcha.
- A letter's place is the surest slice of its run in the model's output, shown as it is. On the 199
  of the 200 captchas read right, all 995 letters fell inside their drawn glyph, a median 2.3% of
  the picture's width right of its centre. No correction is applied.
- No time per read is shown: a single read on an unknown device says little.
- The saved read for browsers without WebAssembly is the pool's first captcha, whatever it reads.
- 200 captchas, drawn from a seed no split used, keep the folder near 5 MB.
- The policy starts from `default-src 'none'`, so anything new has to be allowed by name.
- `app.js` carries fragments of `fast-png` and `iobuffer` through the shared preprocessing, so
  `demo/NOTICES.txt` names them.
