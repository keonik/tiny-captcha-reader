# The engine

A WebAssembly inference engine written in [Blood](https://github.com/anomalyco/blood) that runs one
model: the reader in `src/captcha_reader/model/crnn.py`. It does nothing else. It has not been
asked to.

It has no name yet.

```bash
uv run python engine/export.py --run runs/full --out runs/full/browser   # weights, batch norm folded in
engine/build.sh engine.wasm                                              # about 30 kB
(cd engine && blood test)                                                # bad files are turned away
```

## What it does

- Conv 3x3, max pool, the column reshape, linear, and the residual dilated 1-D convolution. The
  three weighted ones are one kernel (`kernel.blood`): four positions by eight channels, SIMD128.
- float32 weights, or int8 with one scale per output channel, expanded to float32 at load. 8-bit
  makes the file a quarter the size. It does not make it faster.
- One thread. There are no others to speak to.

## Building

`engine/build.sh OUT.wasm` needs Blood 0.0.25, a clang with the `wasm32` target (`BLOOD_CC`; Apple's
has none) and a `wasm-ld` (`BLOOD_WASM_LD`; rustup ships one).

`blood build reader_engine.cli.main` gives the native checker: `reader-engine MODEL INPUTS OUT [TRACE]`.
INPUTS is any number of 3xHxW f32 inputs, OUT gets steps x classes f32 logits for each, TRACE every
layer's output for the first input.

## The model file

Little-endian. `"CTCR"`, version 1, dtype (0 = f32, 1 = i8), height, width, classes, the alphabet
(classes - 1 bytes), a layer count, then the layers. All numbers are u32.

| layer | fields | data |
| --- | --- | --- |
| conv 3x3 | 1, cin, cout | weights, bias |
| max pool | 2, kh, kw | |
| columns | 3 | |
| linear | 4, cin, cout, relu | weights, bias |
| residual 1-D | 5, channels, kernel, dilation | weights, bias |

Weights are f32 in (cout, cin, taps) order, or `cout` f32 scales and then the same order in i8. Bias
is `cout` f32.

## What it refuses

A file that is cut short, has bytes to spare, names shapes that do not add up, or asks for more
than the limits in `format.blood`. Each is a status code, checked before anything is allocated from
it. Every read is bounds-checked, so a mistake here is a trap, not a wander through memory.

The host owns every buffer. The module keeps nothing between calls (`demo/src/blood.js`).

## Checked against

PyTorch, layer by layer on one image (within 1.1e-5) and answer by answer on both test splits,
native and WebAssembly, float32 and 8-bit: `bench/verify.py`, results in
`bench/results/verify.json`.
