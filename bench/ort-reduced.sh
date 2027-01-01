#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
models=$(cd "$1" && pwd)
mkdir -p "$2"
work=$(cd "$2" && pwd)
[[ -d $work/src ]] || git clone -q --depth 1 --branch v1.31.1 https://github.com/microsoft/onnxruntime.git "$work/src"
git -C "$work/src" submodule update --init --depth 1 cmake/external/emsdk
(cd "$work/src/cmake/external/emsdk" && ./emsdk install 4.0.23 && ./emsdk activate 4.0.23)
[[ -d $work/venv ]] || uv venv -q --python 3.12 "$work/venv"
VIRTUAL_ENV=$work/venv uv pip install -q onnxruntime==1.31.1 onnx flatbuffers numpy ninja
export PATH=$work/venv/bin:$PATH
mkdir -p "$work/out"
cp "$models"/model.onnx "$models"/model-int8.onnx "$work/out/"
python -I "$here/to_ort.py" "$work/out"
rm "$work/out"/model*.onnx
python "$work/src/tools/python/create_reduced_build_config.py" --format ORT --enable_type_reduction \
  "$work/out" "$work/out/required_operators_and_types.config"
source "$work/src/cmake/external/emsdk/emsdk_env.sh" >/dev/null 2>&1
python "$work/src/tools/ci_build/build.py" --build_dir "$work/build" --config MinSizeRel --build_wasm \
  --parallel 8 --skip_tests --skip_submodule_sync --disable_wasm_exception_catching --disable_rtti \
  --enable_wasm_simd --enable_wasm_threads --compile_no_warning_as_error --minimal_build --disable_ml_ops \
  --include_ops_by_config "$work/out/required_operators_and_types.config" \
  --enable_reduced_operator_type_support --emsdk_version 4.0.23 --cmake_generator Ninja
cp "$work/build/MinSizeRel/ort-wasm-simd-threaded".{mjs,wasm} "$work/out/"
