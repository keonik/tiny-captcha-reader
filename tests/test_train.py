from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from captcha_reader.data.contract import DatasetError, Length, load_spec
from captcha_reader.generate.config import Canvas, Splits, load_generate_config
from captcha_reader.generate.dataset import generate
from captcha_reader.model.crnn import Reader, count_parameters
from captcha_reader.train.augment import make_batch
from captcha_reader.train.checkpoint import load_model
from captcha_reader.train.config import Augment, TrainConfig, load_train_config
from captcha_reader.train.data import load_split
from captcha_reader.train.loop import exact_match, predict, train

ROOT = Path(__file__).parents[1]
SIZE = (32, 96)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """64 easy images: three characters from a small alphabet."""
    demo = load_generate_config(ROOT / "configs/generate/demo.yaml")
    config = replace(
        demo,
        canvas=Canvas(120, 40),
        alphabet="ABC123",
        length=Length(3, 3),
        fonts=demo.fonts[:1],
        unseen_fonts=[],
        splits=Splits(train=64, val=8, test=8),
        font_size=(26, 28),
        spacing=(2, 4),
        rotation=5,
        warp=replace(demo.warp, amplitude=(0, 0.5)),
        lines=(0, 0),
        dots=(0, 0),
        blur=(0, 0),
    )
    out = tmp_path_factory.mktemp("tiny") / "data"
    generate(config, out)
    return out


def settings(**changes):
    base = TrainConfig(
        epochs=60,
        input_size=SIZE,
        width_mult=0.5,
        hidden=64,
        batch=16,
        lr=5e-3,
        device="cpu",
        workers=1,
        augment=Augment(affine=False, brightness=False, noise=False),
    )
    return replace(base, **changes)


def test_it_overfits_a_small_set(tiny, tmp_path):
    summary = train(settings(), tiny, tmp_path / "run", log=lambda _: None)
    model, run = load_model(tmp_path / "run", "last")
    pixels, labels, _ = load_split(tiny, "train", run.spec, SIZE)
    reads = predict(model, pixels, run.spec.alphabet, "cpu")
    assert exact_match(reads, labels) >= 0.9, summary
    assert (tmp_path / "run/best.pt").exists() and (tmp_path / "run/train.json").exists()


def test_resume_continues_the_run(tiny, tmp_path):
    out, lines = tmp_path / "run", []
    config = settings(epochs=3)
    train(config, tiny, out, log=lines.append, stop_after=2)
    with pytest.raises(DatasetError, match="already holds a run"):
        train(config, tiny, out, log=lines.append)
    with pytest.raises(DatasetError, match="same config"):
        train(settings(epochs=9), tiny, out, resume=True, log=lines.append)
    train(config, tiny, out, resume=True, log=lines.append)
    epochs = [line.split()[1] for line in lines if line.startswith("epoch ")]
    assert epochs == ["1/3", "2/3", "3/3"]


def test_training_stops_on_bad_data(tiny, tmp_path):
    spec = load_spec(tiny)
    with pytest.raises(DatasetError, match="smaller than"):
        train(settings(input_size=(64, 192)), tiny, tmp_path / "run")
    assert spec.alphabet == "ABC123"
    assert not (tmp_path / "run").exists()


def test_the_test_split_is_not_loaded(tiny, tmp_path, monkeypatch):
    from captcha_reader.train import loop

    loaded = []
    real = loop.load_split
    monkeypatch.setattr(
        loop, "load_split", lambda root, split, *a: loaded.append(split) or real(root, split, *a)
    )
    train(settings(epochs=1), tiny, tmp_path / "run", log=lambda _: None)
    assert loaded == ["train", "val"]


def test_model_shape_and_size():
    model = Reader(37)
    assert count_parameters(model) == 815_813
    assert model(torch.zeros(2, 3, 64, 192)).shape == (2, 48, 37)
    assert Reader(11, height=32)(torch.zeros(1, 3, 32, 96)).shape == (1, 24, 11)


def test_every_augmentation_keeps_the_shape():
    pixels = np.random.default_rng(0).integers(0, 256, (4, *SIZE, 3), np.uint8)
    everything = Augment(True, True, True, True, True)
    x = make_batch(pixels, everything, torch.device("cpu"), np.random.default_rng(0))
    assert x.shape == (4, 3, *SIZE) and x.is_contiguous() and torch.isfinite(x).all()


@pytest.mark.parametrize("name", ["quick", "full"])
def test_shipped_train_configs_load(name):
    config = load_train_config(ROOT / f"configs/train/{name}.yaml")
    assert config.input_size == (64, 192)
