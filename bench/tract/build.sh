#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "$0")"
export RUSTFLAGS='-C target-feature=+simd128 --cfg getrandom_backend="custom"'
for level in 3 z; do
  CARGO_PROFILE_RELEASE_OPT_LEVEL=$level CARGO_TARGET_DIR=$out/target-$level \
    cargo build --release --locked --target wasm32-unknown-unknown
  cp "$out/target-$level/wasm32-unknown-unknown/release/tract_reader.wasm" "$out/tract-$level.wasm"
done
