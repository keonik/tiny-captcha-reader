"""Export a run to fp32 ONNX with a `model.json` beside it, and check it against PyTorch."""

import json
from pathlib import Path

import numpy as np
import torch

from captcha_reader.data.preprocess import VERSION
from captcha_reader.export.errors import ExportError
from captcha_reader.train.checkpoint import load_model

# The TorchScript-based exporter (dynamo=False) at opset 17 is what has been checked here.
OPSET = 17
TOLERANCE = 1e-3


def export_onnx(run: Path, out: Path, tolerance: float = TOLERANCE) -> dict:
    import onnxruntime as ort

    model, trained = load_model(run)
    height, width = trained.config.input_size
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.onnx"
    x = torch.from_numpy(
        np.random.default_rng(0).uniform(-1, 1, (4, 3, height, width)).astype(np.float32)
    )
    torch.onnx.export(
        model,
        (x,),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(x).numpy()
    difference = float(np.abs(session.run(None, {"image": x.numpy()})[0] - expected).max())
    if not difference <= tolerance:
        path.unlink()
        raise ExportError(f"ONNX differs from PyTorch by {difference}, above {tolerance}")

    summary = Path(run) / "train.json"
    hashes = json.loads(summary.read_text())["data_sha256"] if summary.exists() else {}
    meta = {
        "alphabet": trained.spec.alphabet,
        "input": {"height": height, "width": width},
        "preprocessing": VERSION,
        "opset": OPSET,
        "data_sha256": hashes,
        "max_difference_from_torch": difference,
    }
    (out / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta
