---
type: decision
summary: "CI runs on GitHub-hosted macOS; the check script holds itself to four threads."
status: active
date: 2026-12-30
---

# CI and the check script

- As of 2026-12-30 at `keonik/tiny-captcha-reader@149b7d4`, CI runs on GitHub-hosted macOS, which is
  free for public repos. `scripts/check.sh` does the same checks locally, so CI is optional.
- As of 2026-12-30 at `keonik/tiny-captcha-reader@149b7d4`, `scripts/check.sh` sets
  `OMP_NUM_THREADS` to 4 unless it is already set, to leave the machine usable.
- As of 2026-12-30, Linux is checked only by hand with `scripts/check.sh --linux`
  ([#3](https://github.com/keonik/tiny-captcha-reader/issues/3)).
