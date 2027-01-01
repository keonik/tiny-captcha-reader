# tiny-captcha-reader

Train a tiny captcha reader on generated captchas, or on your own labelled images. A generator, a
dataset contract with a validator, a small convolutional CTC model, evaluation, ONNX export, and
inference in Python and Bun.

Read the write-up [on my site](https://jfay.dev/blog/training-a-tiny-captcha-reader/) or [on Medium](https://ai.plainenglish.io/from-qwen-35b-to-3-3-mb-how-an-eval-set-let-me-train-a-smaller-better-model-addbb88ca129), or see more of my work at [jfay.dev](https://jfay.dev).

## Responsible use

> For learning and research, and for systems you own or have written permission to test. Do not use it
> against sites whose terms forbid automated access or captcha solving, and do not use it to get around
> rate limits or access controls. You are responsible for complying with the law and with those terms.
> The project ships no site-specific models, data or integrations, and does not accept contributions
> that add them.

The [browser demo](demo/README.md) does ship a trained model, under Apache-2.0, and anyone who opens
the page can download it. It learned only from this repository's generator. It cannot read what that
generator did not draw: other sites' captchas, photographs, handwriting, lower case, punctuation or
any length but five characters. In a font it never trained on it reads about 87 in 100 exactly.

More in [docs/responsible-use.md](docs/responsible-use.md).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/). The repository holds no weights: you train them here.

```bash
uv sync
uv run captcha-reader generate --config configs/generate/demo.yaml --out data/demo
uv run captcha-reader validate data/demo
uv run captcha-reader train --config configs/train/quick.yaml --data data/demo --out runs/demo
uv run captcha-reader eval --run runs/demo --data data/demo
uv run captcha-reader export onnx --run runs/demo --out runs/demo/model
uv run python examples/python/read.py runs/demo/model data/demo/images/test/000000.png
```

With [Bun](https://bun.sh/), from the same export:

```bash
cd examples/bun && bun install
bun read.ts ../../runs/demo/model ../../data/demo/images/test/000000.png
```

## What to expect

On generated data only, on an Apple M4 Max with MPS:

| run | training | test, exact | a font not seen in training |
| --- | --- | --- | --- |
| `quick.yaml`, 40,000 images | 70 s | 99.7% | 85.6% |
| `full.yaml`, 120,000 images | 313 s | 99.8% | 86.4% |

These are not claims about any real captcha. Intervals, timings and how they were measured are in
[docs/results.md](docs/results.md). Training on a CPU works and is much slower; it has not been
timed. CUDA is untested.

For the full run, generate with `--train-size 120000` into a new folder and train with
`configs/train/full.yaml`.

## Commands

| command | does |
| --- | --- |
| `generate` | write a dataset of made-up captchas |
| `validate` | check a dataset folder against the contract |
| `train` | train on `train`, pick the best epoch on `val`; `--resume` continues a run |
| `eval` | score a run on a fixed split, with an interval and a confusion table |
| `bench` | time decoding and inference on this machine |
| `export onnx` | write `model.onnx` and `model.json`, checked against PyTorch |
| `read` | read images with an exported model |

## Checks

```bash
scripts/check.sh
```

Needs uv, Bun, git and jq. It runs lint, the comment check, the tests, the Bun tests and the Python and TypeScript parity test,
then a tiny generate, validate, train, eval, export and read on the CPU. CI runs this same script, so
CI is optional.

To run it on Linux, which also checks that generated images match across systems, name a Docker
context:

```bash
DOCKER_CONTEXT=<context> scripts/check.sh --linux
```

## Documentation

- [Bring your own data](docs/byo-data.md)
- [Settings](docs/config.md)
- [Dataset format](docs/dataset-format.md)
- [Method](docs/method.md)
- [Measured results](docs/results.md)
- [Browser demo](demo/README.md)
- [Contributing](CONTRIBUTING.md)

## Licence

Apache-2.0. The vendored fonts keep their own licences, listed in [NOTICE](NOTICE).
