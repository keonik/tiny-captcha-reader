#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?usage: demo/build.sh RUN_FOLDER}
dist=demo/dist
exported=$(mktemp -d)
trap 'rm -rf "$exported"' EXIT
rm -rf "$dist" && mkdir -p "$dist/model" "$dist/blood"
(cd demo && bun install --frozen-lockfile)
(cd examples/bun && bun install --frozen-lockfile)

engine/build.sh "$PWD/$dist/blood/engine.wasm"
uv run python engine/export.py --run "$run" --out "$exported"
cp "$exported"/{model-int8.ctcr,model.json} "$dist/model/"
uv run python demo/pool.py "$dist/captchas"

bun demo/page.mjs "$dist"

bun build demo/src/app.js --outdir "$dist" --minify --target browser
cp demo/src/index.html demo/src/style.css "$dist/"
cp LICENSE "$dist/LICENSE.txt"
cp demo/NOTICES.txt "$dist/"
du -sh "$dist"
