#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?run folder} data=${2:?data folder} reduced=${3:?reduced build folder} tract=${4:?tract folder}
opt=${WASM_OPT:-wasm-opt}
site=bench/site
ort=demo/node_modules/onnxruntime-web/dist
flags=(-O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext
  --enable-mutable-globals --enable-multivalue --enable-reference-types --strip-debug --strip-producers)
rm -rf "$site" && mkdir -p "$site"/engines/{ort-stock,ort-reduced,blood,tract} "$site/models" "$site/images"

cp bench/page/index.html "$site/"
bun build bench/page/page.js --outdir "$site" --minify --target browser
cp "$ort"/ort.wasm.min.mjs "$ort"/ort.webgpu.min.mjs "$ort"/ort-wasm-simd-threaded.{mjs,wasm} \
  "$ort"/ort-wasm-simd-threaded.asyncify.{mjs,wasm} "$site/engines/ort-stock/"
cp "$ort"/ort.wasm.min.mjs "$reduced"/ort-wasm-simd-threaded.{mjs,wasm} "$site/engines/ort-reduced/"

engine/build.sh "$PWD/$site/engines/blood/raw.wasm"
"$opt" "${flags[@]}" "$site/engines/blood/raw.wasm" -o "$site/engines/blood/engine.wasm"
rm "$site/engines/blood/raw.wasm"
bun build demo/src/blood.js --outfile "$site/engines/blood/blood.js" --minify --target browser
"$opt" "${flags[@]}" "$tract/tract-3.wasm" -o "$site/engines/tract/tract.wasm"
"$opt" "${flags[@]/#-O3/-Oz}" "$tract/tract-z.wasm" -o "$site/engines/tract/tract-z.wasm"
bun build bench/page/tract.js --outfile "$site/engines/tract/tract.js" --minify --target browser

uv run python engine/export.py --run "$run" --out "$run/browser"
uv run python bench/static8.py "$run/browser" "$data"
cp "$run"/browser/{model.onnx,model-int8.onnx,model-static8.onnx,model.ctcr,model-int8.ctcr,model.json} \
  "$reduced"/{model.ort,model-int8.ort} "$site/models/"
for split in test test_unseen_font; do cp -r "$data/images/$split" "$site/images/$split"; done
node bench/compress.mjs "$site"
