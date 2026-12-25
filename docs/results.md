# Measured results

All on generated data made by `configs/generate/demo.yaml`. They say nothing about how well a
reader does on any real captcha.

Measured on 2026-12-24 from a fresh clone, before publication: Apple M4 Max, macOS 27.3, training
on MPS. The machine was also doing other work.

| run | train images x epochs | data generation | loading | training | test, exact | unseen font, exact |
| --- | --- | --- | --- | --- | --- | --- |
| quick | 40,000 x 5 | 26 s | 25 s | 70 s | 99.7% (99.3 to 100.0) | 85.6% (82.4 to 88.6) |
| full | 120,000 x 8 | 70 s | 61 s | 313 s | 99.8% (99.5 to 100.0) | 86.4% (83.2 to 89.4) |

Brackets are 95% bootstrap intervals. The test split has 1,000 images in fonts seen in training;
`test_unseen_font` has 500 images in a font that was held out. Both runs were scored on the same
images (test sha256 `e7cd17f8...`).

The full run buys almost nothing on this demo: the quick run already reads the seen fonts, and
three times the data barely moves the unseen font. More fonts would likely help more than more
images of the same ones (not measured).

## Speed

From `captcha-reader bench`, PyTorch on the CPU, one thread, Apple M4 Max:

| step | p50 | p95 |
| --- | --- | --- |
| decode and resize one image | 0.9 ms | 0.9 ms |
| inference, batch 1 | 2.2 ms | 2.2 ms |
| inference, batch 32 | 74 ms | 74 ms |

Peak process memory was 627 MB, which is mostly PyTorch. The exported ONNX model is 3.3 MB.

## Not measured

Training on a CPU or on CUDA, and any timing on another machine.
