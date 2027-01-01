#!/usr/bin/env bash
set -euo pipefail
out=${1:?usage: engine/build.sh OUT.wasm}
case $out in /*) ;; *) out=$PWD/$out ;; esac
cd "$(dirname "$0")"
if [[ -z ${BLOOD_CC:-} && -x /opt/homebrew/opt/llvm@22/bin/clang ]]; then
  export BLOOD_CC=/opt/homebrew/opt/llvm@22/bin/clang
fi
if [[ -z ${BLOOD_WASM_LD:-} ]] && ! command -v wasm-ld >/dev/null; then
  ld=$(find "$(rustc --print sysroot 2>/dev/null)" -name wasm-ld 2>/dev/null | head -1)
  [[ -n $ld ]] && export BLOOD_WASM_LD=$ld
fi
blood=${BLOOD:-$HOME/.blood/toolchains/v0.0.25/blood}
[[ -x $blood ]] || blood=blood
"$blood" build reader_engine.wasm.engine_run --target wasm32-unknown-unknown --emit cdylib -o "$out"
