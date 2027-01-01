import argparse
import copy
import json
import struct
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper
from torch import nn

from captcha_reader.data.preprocess import VERSION
from captcha_reader.export.onnx import OPSET
from captcha_reader.train.checkpoint import load_model

CONV, POOL, COLUMNS, LINEAR, RESIDUAL = 1, 2, 3, 4, 5


def _fold(conv: nn.Module, bn: nn.Module) -> nn.Module:
    folded = copy.deepcopy(conv)
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    shape = [-1] + [1] * (conv.weight.dim() - 1)
    folded.weight = nn.Parameter(conv.weight * scale.reshape(shape))
    folded.bias = nn.Parameter(bn.bias - bn.running_mean * scale)
    return folded


def fold(model: nn.Module) -> nn.Module:
    folded = copy.deepcopy(model).eval()
    with torch.no_grad():
        for block in folded.cnn:
            if isinstance(block, nn.Sequential):
                block[0], block[1] = _fold(block[0], block[1]), nn.Identity()
        for block in folded.seq:
            block.conv, block.bn = _fold(block.conv, block.bn), nn.Identity()
    return folded


def layers(model: nn.Module) -> list[tuple]:
    out: list[tuple] = []
    for block in model.cnn:
        if isinstance(block, nn.Sequential):
            conv = block[0]
            out.append((CONV, [conv.in_channels, conv.out_channels], conv))
        else:
            kernel = block.kernel_size
            out.append((POOL, list(kernel if isinstance(kernel, tuple) else (kernel,) * 2), None))
    out.append((COLUMNS, [], None))
    out.append((LINEAR, [model.proj.in_features, model.proj.out_features, 1], model.proj))
    for block in model.seq:
        conv = block.conv
        out.append((RESIDUAL, [conv.in_channels, conv.kernel_size[0], conv.dilation[0]], conv))
    out.append((LINEAR, [model.out.in_features, model.out.out_features, 0], model.out))
    return out


def quantise(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.abs(weight.reshape(len(weight), -1)).max(1) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    q = np.round(weight / scale.reshape([-1] + [1] * (weight.ndim - 1)))
    return q.astype(np.int8), scale


def engine_file(model: nn.Module, alphabet: str, height: int, width: int, int8: bool) -> bytes:
    plan = layers(model)
    classes = len(alphabet) + 1
    out = bytearray(b"CTCR")
    out += struct.pack("<5I", 1, int(int8), height, width, classes)
    out += alphabet.encode("ascii")
    out += struct.pack("<I", len(plan))
    for kind, params, module in plan:
        out += struct.pack(f"<{1 + len(params)}I", kind, *params)
        if module is None:
            continue
        weight = module.weight.detach().numpy().astype(np.float32)
        if int8:
            q, scale = quantise(weight)
            out += scale.astype("<f4").tobytes() + q.tobytes()
        else:
            out += weight.astype("<f4").tobytes()
        out += module.bias.detach().numpy().astype("<f4").tobytes()
    return bytes(out)


def quantised_onnx(source: Path, model: nn.Module) -> onnx.ModelProto:
    proto = onnx.load(str(source))
    graph = proto.graph
    found = []
    for _, _, module in layers(model):
        if module is None:
            continue
        weight = module.weight.detach().numpy().astype(np.float32)
        for initializer in list(graph.initializer):
            value = numpy_helper.to_array(initializer)
            if value.shape == weight.shape and np.array_equal(value, weight):
                axis = 0
            elif (
                weight.ndim == 2
                and value.shape == weight.T.shape
                and np.array_equal(value, weight.T)
            ):
                axis = 1
            else:
                continue
            q, scale = quantise(weight)
            if axis == 1:
                q = q.T.copy()
            name = initializer.name
            graph.initializer.remove(initializer)
            graph.initializer.extend(
                [
                    numpy_helper.from_array(q, f"{name}.q"),
                    numpy_helper.from_array(scale, f"{name}.scale"),
                    numpy_helper.from_array(np.zeros(len(scale), np.int8), f"{name}.zero"),
                ]
            )
            found.append(
                helper.make_node(
                    "DequantizeLinear",
                    [f"{name}.q", f"{name}.scale", f"{name}.zero"],
                    [name],
                    axis=axis,
                )
            )
            break
    expected = sum(module is not None for _, _, module in layers(model))
    if len(found) != expected:
        raise SystemExit(f"matched {len(found)} of {expected} weights in the ONNX graph")
    nodes = found + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(proto)
    return proto


def export(run: Path, out: Path) -> None:
    model, trained = load_model(run)
    height, width = trained.config.input_size
    alphabet = trained.spec.alphabet
    folded = fold(model)
    x = torch.from_numpy(
        np.random.default_rng(0).uniform(-1, 1, (4, 3, height, width)).astype(np.float32)
    )
    with torch.no_grad():
        difference = float((folded(x) - model(x)).abs().max())
    if not difference <= 1e-3:
        raise SystemExit(f"folding changed the output by {difference}")

    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        folded,
        (x[:1],),
        str(out / "model.onnx"),
        input_names=["image"],
        output_names=["logits"],
        opset_version=OPSET,
        dynamo=False,
    )
    onnx.save(quantised_onnx(out / "model.onnx", folded), str(out / "model-int8.onnx"))
    for name, int8 in (("model.ctcr", False), ("model-int8.ctcr", True)):
        (out / name).write_bytes(engine_file(folded, alphabet, height, width, int8))
    meta = {
        "alphabet": alphabet,
        "input": {"height": height, "width": width},
        "preprocessing": VERSION,
        "folding_max_difference": difference,
    }
    (out / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out} (folding changed the output by at most {difference:.1e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write folded weights in every compared form.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.out)


if __name__ == "__main__":
    main()
