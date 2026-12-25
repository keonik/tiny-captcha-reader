# Contributing

Contributions are accepted under the Apache-2.0 licence of this repository.

**The project ships no site-specific models, data or integrations, and does not accept
contributions that add them.** That includes captured captchas, weights trained on them, selectors
or clients for particular sites, and generator presets built to imitate one. See
[docs/responsible-use.md](docs/responsible-use.md).

## Setup

```bash
uv sync
(cd examples/bun && bun install)   # for the Bun example and the parity test
```

## Checks

```bash
scripts/check.sh
```

- A change to the renderer, the demo config, a font, Pillow or NumPy changes `SAMPLE_HASH` in
  `tests/test_generate.py`. Update it in the same change, and say why.
- A change to preprocessing must be made in Python and TypeScript, bump `VERSION` in
  `captcha_reader/data/preprocess.py` and `PREPROCESSING_VERSION` in `examples/bun/preprocess.ts`,
  and update `TENSOR_HASH` in `tests/test_export.py`.
- Fonts are vendored unmodified, with their licence file and a line in `fonts/fonts.lock`.
