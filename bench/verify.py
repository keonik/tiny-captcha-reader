import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from captcha_reader.data.preprocess import load_pixels, normalise
from captcha_reader.eval.metrics import bootstrap_interval
from captcha_reader.model.ctc import decode
from captcha_reader.train.checkpoint import load_model

sys.path.insert(0, str(Path(__file__).parent.parent / "engine"))
from export import COLUMNS, POOL, fold, layers, quantise  # noqa: E402

NAMES = {1: "conv", POOL: "pool", COLUMNS: "columns", 4: "linear", 5: "residual"}


def dequantised(model):
    model = fold(model)
    with torch.no_grad():
        for _, _, module in layers(model):
            if module is None:
                continue
            q, scale = quantise(module.weight.numpy())
            shape = [-1] + [1] * (q.ndim - 1)
            module.weight.copy_(torch.from_numpy(q.astype(np.float32) * scale.reshape(shape)))
    return model


def trace(model, x: torch.Tensor) -> list[np.ndarray]:
    out = []
    with torch.no_grad():
        for block in model.cnn:
            x = block(x)
            out.append(x[0].permute(1, 2, 0))
        x = x.permute(0, 3, 1, 2).reshape(1, x.shape[3], -1)
        out.append(x[0])
        x = torch.relu(model.proj(x))
        out.append(x[0])
        x = x.transpose(1, 2)
        for block in model.seq:
            x = block(x)
            out.append(x[0].T)
        out.append(model.out(x.transpose(1, 2))[0])
    return [t.contiguous().numpy() for t in out]


def split(data: Path, name: str, height: int, width: int):
    rows = [json.loads(line) for line in (data / f"{name}.jsonl").read_text().splitlines()]
    pixels = np.stack([load_pixels(data / row["image"], height, width) for row in rows])
    return normalise(pixels), [row["label"] for row in rows]


def score(logits: np.ndarray, labels: list[str], alphabet: str, reference: list[str]) -> dict:
    reads = [read.text for read in decode(logits, alphabet)]
    correct = np.array([a == b for a, b in zip(labels, reads, strict=True)])
    return {
        "n": len(labels),
        "exact": float(correct.mean()),
        "exact_ci95": bootstrap_interval(correct),
        "differs_from_torch": sum(a != b for a, b in zip(reads, reference, strict=True)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the Blood engine against PyTorch.")
    for name in ("run", "data", "native", "wasm", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    original, trained = load_model(args.run)
    height, width = trained.config.input_size
    alphabet = trained.spec.alphabet
    folder = args.run / "browser"
    models = {
        "f32": ("model.ctcr", fold(original)),
        "int8": ("model-int8.ctcr", dequantised(original)),
    }
    report = {"layers": {}, "splits": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in ("test", "test_unseen_font"):
            inputs, labels = split(args.data, name, height, width)
            inputs.tofile(tmp / f"{name}.f32")
            with torch.no_grad():
                expected = original(torch.from_numpy(inputs)).numpy()
            reference = [read.text for read in decode(expected, alphabet)]
            rows = {"pytorch-f32": score(expected, labels, alphabet, reference)}
            for dtype, (file, model) in models.items():
                with torch.no_grad():
                    wanted = model(torch.from_numpy(inputs)).numpy()
                if dtype == "int8":
                    rows["pytorch-int8"] = score(wanted, labels, alphabet, reference)
                native = [str(args.native), str(folder / file), str(tmp / f"{name}.f32")]
                subprocess.run(
                    [*native, str(tmp / "native.f32"), str(tmp / "trace.f32")], check=True
                )
                node = ["node", str(Path(__file__).parent / "node_logits.mjs"), str(args.wasm)]
                node += [str(folder / file), str(tmp / f"{name}.f32"), str(tmp / "wasm.f32")]
                subprocess.run(node, check=True)
                for engine in ("native", "wasm"):
                    got = np.fromfile(tmp / f"{engine}.f32", np.float32).reshape(expected.shape)
                    row = score(got, labels, alphabet, reference)
                    row["max_logit_difference"] = float(np.abs(got - wanted).max())
                    rows[f"blood-{engine}-{dtype}"] = row
                if name == "test":
                    got = np.fromfile(tmp / "trace.f32", np.float32)
                    at, per_layer = 0, []
                    wanted_layers = trace(model, torch.from_numpy(inputs[:1]))
                    for (kind, _, _), want in zip(layers(model), wanted_layers, strict=True):
                        have = got[at : at + want.size].reshape(want.shape)
                        at += want.size
                        per_layer.append(
                            {
                                "layer": NAMES[kind],
                                "shape": list(want.shape),
                                "max_difference": float(np.abs(have - want).max()),
                                "max_magnitude": float(np.abs(want).max()),
                            }
                        )
                    assert at == got.size, "the trace has a different length"
                    report["layers"][dtype] = per_layer
            report["splits"][name] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    for dtype, per_layer in report["layers"].items():
        for i, row in enumerate(per_layer):
            print(dtype, i, row["layer"], row["shape"], f"{row['max_difference']:.2e}")
    print(json.dumps(report["splits"], indent=1))


if __name__ == "__main__":
    main()
