import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from captcha_reader.cli import main
from captcha_reader.data.contract import DatasetError, DatasetSpec, Length, load_spec
from captcha_reader.data.validate import validate
from captcha_reader.eval import bench
from captcha_reader.eval.metrics import align, bootstrap_interval, edit_distance, score
from captcha_reader.eval.report import evaluate
from captcha_reader.train.checkpoint import Run, new_model, save_run
from captcha_reader.train.config import TrainConfig


def test_alignment_handles_wrong_lengths():
    assert align("ABC", "AC") == [("A", "A"), ("B", ""), ("C", "C")]
    assert align("AC", "ABC") == [("A", "A"), ("", "B"), ("C", "C")]
    assert align("AB", "AX") == [("A", "A"), ("B", "X")]
    assert edit_distance("KITTEN", "SITTING") == 3
    assert edit_distance("", "AB") == 2


def test_score():
    result = score(["AB", "CD", "EFG", "H"], ["AB", "CX", "EG", "H"], [0.99, 0.6, 0.1, 0.999])
    assert result["exact"] == 0.5
    assert result["character_error_rate"] == 2 / 8
    assert result["by_length"]["2"] == {"n": 2, "exact": 0.5}
    assert result["confusion"]["D"] == {"X": 1}
    assert result["confusion"]["F"] == {"": 1}
    top = result["coverage"][-1]
    assert top["threshold"] == 0.99 and top["kept"] == 2 and top["accuracy"] == 1.0
    low, high = result["exact_ci95"]
    assert low <= 0.5 <= high


def test_bootstrap_is_repeatable():
    correct = np.array([True] * 90 + [False] * 10)
    assert bootstrap_interval(correct) == bootstrap_interval(correct)
    low, high = bootstrap_interval(correct)
    assert 0.8 < low < 0.9 < high < 1


@pytest.fixture
def untrained(dataset, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    config = TrainConfig(epochs=1, width_mult=0.25, hidden=16, device="cpu")
    spec = load_spec(dataset.root)
    save_run(out, Run(config, spec))
    torch.manual_seed(0)
    torch.save({"model": new_model(config, spec).state_dict()}, out / "best.pt")
    return out


def test_evaluate_writes_a_report(dataset, untrained, capsys):
    args = ["eval", "--run", str(untrained), "--data", str(dataset.root), "--sheet"]
    assert main([*args, "--device", "cpu"]) == 0
    report = json.loads((untrained / "report.json").read_text())
    assert report["n"] == 1
    assert report["split_sha256"] == validate(dataset.root).hashes["test"]
    assert "Coverage against accuracy" in (untrained / "report.md").read_text()
    assert Image.open(untrained / "report-misses.png")
    assert "test: exact" in capsys.readouterr().out


def test_evaluate_rejects_another_alphabet(dataset, untrained):
    spec = DatasetSpec(1, "0123456789", Length(5, 5))
    dataset.spec(**asdict(spec))
    with pytest.raises(DatasetError, match="different alphabet"):
        evaluate(untrained, dataset.root, device="cpu")


def test_bench(dataset, untrained, capsys):
    assert main(["bench", "--run", str(untrained), "--data", str(dataset.root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["threads"] == 1
    assert result["inference_batch_32"]["p50_ms"] > 0


@pytest.mark.parametrize(("platform", "maxrss"), [("darwin", 5_000_000), ("linux", 5_000)])
def test_ru_maxrss_is_bytes_on_macos_and_kilobytes_on_linux(monkeypatch, platform, maxrss):
    monkeypatch.setattr(bench.sys, "platform", platform)
    monkeypatch.setattr(bench.resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=maxrss))
    assert bench.peak_rss_mb() == 5
