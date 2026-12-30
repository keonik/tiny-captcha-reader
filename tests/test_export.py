import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from captcha_reader.cli import main
from captcha_reader.data.contract import DatasetSpec, Length
from captcha_reader.data.preprocess import load_pixels, normalise, resize_area
from captcha_reader.export.errors import ExportError
from captcha_reader.export.onnx import export_onnx
from captcha_reader.infer import Reader
from captcha_reader.train.checkpoint import Run, new_model, save_run
from captcha_reader.train.config import TrainConfig

ROOT = Path(__file__).parents[1]
BUN = ROOT / "examples/bun"
FIXTURES = sorted((ROOT / "tests/fixtures").glob("*.png"))
TENSOR_HASH = "f63976f1e029857dccc719136ed4708edbb26384502b83a335757e8b7fb2ab8b"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A run with random weights: enough to check that export and both readers agree."""
    out = tmp_path_factory.mktemp("run")
    config = TrainConfig(epochs=1, device="cpu")
    spec = DatasetSpec(1, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", Length(5, 5))
    save_run(out, Run(config, spec))
    torch.manual_seed(3)
    torch.save({"model": new_model(config, spec).state_dict()}, out / "best.pt")
    return out


@pytest.fixture(scope="module")
def exported(run, tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    export_onnx(run, out)
    return out


def test_export_writes_a_sidecar(exported):
    meta = json.loads((exported / "model.json").read_text())
    assert meta["input"] == {"height": 64, "width": 192}
    assert meta["preprocessing"] == 1 and len(meta["alphabet"]) == 36
    assert meta["max_difference_from_torch"] <= 1e-3


def test_export_fails_above_the_tolerance(run, tmp_path):
    with pytest.raises(ExportError, match="differs from PyTorch"):
        export_onnx(run, tmp_path, tolerance=-1)
    assert not (tmp_path / "model.onnx").exists()


def test_exported_model_takes_any_batch(exported):
    reader = Reader(exported)
    for batch in (1, 7):
        x = np.zeros((batch, 3, 64, 192), np.float32)
        assert reader.session.run(None, {"image": x})[0].shape == (batch, 48, 37)


def test_export_and_read_commands(run, tmp_path, capsys):
    assert main(["export", "onnx", "--run", str(run), "--out", str(tmp_path)]) == 0
    assert main(["read", str(tmp_path), str(FIXTURES[0])]) == 0
    assert str(FIXTURES[0]) in capsys.readouterr().out
    assert main(["read", str(tmp_path), str(tmp_path / "none.png")]) == 1


def test_the_python_example(exported):
    command = ["python", str(ROOT / "examples/python/read.py"), str(exported), str(FIXTURES[0])]
    out = subprocess.run(["uv", "run", "--no-sync", *command], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith(str(FIXTURES[0]))


def test_golden_tensors():
    tensors = np.stack([normalise(load_pixels(p, 64, 192)[None])[0] for p in FIXTURES])
    assert len(FIXTURES) == 5
    assert hashlib.sha256(tensors.tobytes()).hexdigest() == TENSOR_HASH


def bun(script: str, model: Path, images: list[Path]) -> subprocess.CompletedProcess:
    if not shutil.which("bun") or not (BUN / "node_modules").exists():
        pytest.skip("needs bun and `bun install` in examples/bun")
    command = ["bun", script, str(model), *map(str, images)]
    return subprocess.run(command, cwd=BUN, capture_output=True, text=True)


def noise_images(folder: Path) -> list[Path]:
    """Noise at awkward sizes is where two resize implementations would round differently."""
    rng = np.random.default_rng(1)
    paths = []
    for width, height in ((193, 65), (240, 80), (517, 171), (384, 128), (1001, 333)):
        path = folder / f"noise-{width}x{height}.png"
        Image.fromarray(rng.integers(0, 256, (height, width, 3), np.uint8)).save(path)
        paths.append(path)
    return paths


def test_python_and_typescript_agree(exported, tmp_path):
    images = FIXTURES + noise_images(tmp_path)
    result = bun("dump.ts", exported, images)
    assert result.returncode == 0, result.stderr
    theirs = json.loads(result.stdout)
    reader = Reader(exported)
    texts = []
    for path, other in zip(images, theirs, strict=True):
        ours = reader.tensor(path)[0].ravel()
        np.testing.assert_allclose(np.array(other["tensor"], np.float32), ours, atol=1e-6)
        read = reader.read(path)
        assert other["text"] == read.text, path.name
        assert other["confidence"] == pytest.approx(read.confidence, rel=1e-3)
        texts.append(read.text)
    assert any(texts), "every read was empty, so text parity was not exercised"


@pytest.mark.parametrize(
    ("mode", "size"), [("P", (240, 80)), ("I;16", (240, 80)), ("RGB", (99, 80))]
)
def test_both_reject_the_same_images(exported, tmp_path, mode, size):
    path = tmp_path / "bad.png"
    Image.new(mode, size).save(path)
    assert main(["read", str(exported), str(path)]) == 1
    result = bun("read.ts", exported, [path])
    assert result.returncode != 0, result.stdout
    assert "unsupported PNG kind" in result.stderr or "smaller" in result.stderr


def test_resize_sums_taps_in_the_typescript_order_so_rounding_agrees(tmp_path):
    if not shutil.which("bun") or not (BUN / "node_modules").exists():
        pytest.skip("needs bun and `bun install` in examples/bun")
    script = (
        'import { readFileSync, writeFileSync } from "node:fs";'
        'import { resizeArea } from "./preprocess";'
        "const [source, target, ...size] = process.argv.slice(1);"
        "const [w, h, outW, outH] = size.map(Number);"
        "writeFileSync(target, resizeArea(readFileSync(source), w, h, outW, outH));"
    )
    rng = np.random.default_rng(0)
    source, target = tmp_path / "in.rgb", tmp_path / "out.rgb"
    for width, height, out_width, out_height in ((80, 37, 60, 16), (48, 67, 40, 37)):
        rgb = rng.integers(0, 2, (height, width, 3), np.uint8) * 255
        source.write_bytes(rgb.tobytes())
        sizes = map(str, (width, height, out_width, out_height))
        command = ["bun", "-e", script, str(source), str(target), *sizes]
        result = subprocess.run(command, cwd=BUN, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert target.read_bytes() == resize_area(rgb, out_height, out_width).tobytes()
