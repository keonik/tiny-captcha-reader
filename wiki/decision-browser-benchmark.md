---
type: decision
summary: What keeps the engine comparison fair.
status: active
date: 2026-12-30
---

# The browser benchmark

As of 2026-12-30.

- One folded set of weights goes into every format, and ONNX 8-bit is weight-only with the same int8
  values as the Blood file. The extra int8-compute ONNX model is calibrated on 200 training images.
- The batch dimension is fixed at 1: a dynamic one adds shape operators to the reduced build.
- ORT format models are optimised to "extended", not "all". "All" adds layout operators for the
  converting machine, which the WebAssembly build lacks (seen with onnxruntime 1.31.1:
  `NhwcFusedConv` not found).
- ONNX Runtime is measured as its API loads it, one file after another, and again with its files
  preloaded together (`-preload`), which is what a tuned page would do. Blood and tract start their
  parallel fetches at the same point in the page.
- The tuned ONNX Runtime page fetches the WebAssembly itself and hands it over as `wasmBinary`. With
  `<link rel="preload">` WebKit downloaded it twice.
- The server sends brotli made beforehand, the encoding the size table quotes. It sends it unasked:
  WebKit asks for brotli only over HTTPS and decodes it over HTTP all the same. Compressing on the
  first request slowed whichever contender asked first.
- Load under 6 is a weak test: a run at 5 to 6 read 10 to 14% slow. Look for other work as well.
- tract on bare wasm32 needs a `getrandom` backend; ours is a fixed sequence, used only to seed hash
  maps.
- A timed part starts only with a load under 6 and time to finish before :55. Load is recorded before
  and after every sample; a part that saw more than 6 is kept as `-disturbed` and repeated.
- Contenders take turns within a round, in a shifting order, so none gets only the quiet stretch.
- WebKit's processes are started by the system rather than the harness, so their memory is found by
  the path of Playwright's build.
