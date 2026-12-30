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
- Fonts are vendored unmodified, with their licence file and a line in `fonts/fonts.lock`. The
  columns are `name | url | sha256 | file`. The hash is that of the font file itself, also when the
  URL is a release archive, as for DejaVu.

## Comments

Write no new comments in Python, TypeScript, JavaScript, shell or YAML. Put a reason in a name, a
test name, an ADR under `docs/adr/` or a `wiki/decision-*.md` page. Docstrings and tool directives
such as `# noqa` are not counted.

`scripts/comments.sh check` holds the old comments in `comment-baseline.json`, a per-file count that
may only go down. When it reports a stale baseline, run `uv run scripts/comments.sh baseline`. A
renamed file carries its entry by hand.
