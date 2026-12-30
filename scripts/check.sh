#!/usr/bin/env bash
# Everything CI runs, in one command: scripts/check.sh
# The same checks in a throwaway Linux container: DOCKER_CONTEXT=<context> scripts/check.sh --linux
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" # leave the machine usable

if [[ ${1:-} == --linux ]]; then
  # Required, so that a container never starts somewhere by accident.
  : "${DOCKER_CONTEXT:?set DOCKER_CONTEXT to the docker context to run in (docker context ls)}"
  printf '%s\n' \
    'FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim' \
    'COPY --from=oven/bun:1.5.0 /usr/local/bin/bun /usr/local/bin/bun' \
    'RUN apt-get update && apt-get install -y --no-install-recommends git jq' |
    docker build -q -t captcha-reader-check -
  git ls-files -z | COPYFILE_DISABLE=1 xargs -0 tar c |
    docker run --rm -i --cpus 4 --memory 6g captcha-reader-check \
      sh -c 'mkdir /w && cd /w && tar x && git init -q && UV_LINK_MODE=copy scripts/check.sh'
  exit
fi

uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run scripts/comments.sh check
uv run scripts/comments.test.sh
(cd examples/bun && bun install --frozen-lockfile && bun test)
uv run pytest -q -rs # includes the Python and TypeScript parity test

echo "== smoke: generate, validate, train, eval, export, read (CPU)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
image="$tmp/data/images/test/000000.png"
uv run captcha-reader generate --config configs/generate/smoke.yaml --out "$tmp/data" --workers 1
uv run captcha-reader validate "$tmp/data"
uv run captcha-reader train --config configs/train/smoke.yaml --data "$tmp/data" --out "$tmp/run"
uv run captcha-reader eval --run "$tmp/run" --data "$tmp/data" --device cpu
uv run captcha-reader export onnx --run "$tmp/run" --out "$tmp/model"
uv run captcha-reader read "$tmp/model" "$image"
(cd examples/bun && bun read.ts "$tmp/model" "$image")
echo "== all checks passed"
