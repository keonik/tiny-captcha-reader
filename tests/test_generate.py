import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from PIL import ImageFont

from captcha_reader.cli import main
from captcha_reader.config import ConfigError
from captcha_reader.data.images import manifest_hash, pixel_hash
from captcha_reader.data.validate import validate
from captcha_reader.generate.config import Splits, load_generate_config
from captcha_reader.generate.dataset import GenerateError, generate
from captcha_reader.generate.render import _font, render

DEMO = Path(__file__).parents[1] / "configs/generate/demo.yaml"
SAMPLE_HASH = "1bfb6cffce1d0e6b15588ac0ead47e66ae6739689cbb1a2d4c5f68ded595ab0b"


def sample_hash(config):
    rows = []
    for index in range(50):
        image, label = render(config, "test", index)
        rows.append((str(index), label, pixel_hash(image)))
    return manifest_hash(rows)


@pytest.fixture
def config():
    return load_generate_config(DEMO)


def small(config, **splits):
    return replace(config, splits=Splits(**{"train": 6, "val": 2, "test": 2, **splits}))


def test_the_demo_sample_hash(config):
    assert sample_hash(config) == SAMPLE_HASH
    assert sample_hash(config) == SAMPLE_HASH


def test_another_seed_gives_other_images(config):
    assert sample_hash(replace(config, seed=1)) != SAMPLE_HASH


def test_images_match_the_config(config):
    image, label = render(config, "train", 3)
    assert image.size == (240, 80) and image.mode == "RGB"
    assert len(label) == 5 and set(label) <= set(config.alphabet)


def test_one_image_does_not_depend_on_the_others(config, tmp_path):
    generate(small(config, train=6), tmp_path / "a", workers=1)
    generate(small(config, train=3), tmp_path / "b", workers=2)
    a = (tmp_path / "a/train.jsonl").read_text().splitlines()
    b = (tmp_path / "b/train.jsonl").read_text().splitlines()
    assert a[:3] == b
    for row in b:
        name = json.loads(row)["image"]
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_a_generated_dataset_validates(config, tmp_path):
    generate(small(config, test_unseen_font=2), tmp_path / "d")
    report = validate(tmp_path / "d")
    assert report.ok, report.errors
    assert report.counts == {"train": 6, "val": 2, "test": 2, "test_unseen_font": 2}


def test_generate_refuses_a_folder_with_files(config, tmp_path):
    (tmp_path / "keep.txt").write_text("x")
    with pytest.raises(GenerateError, match="not empty"):
        generate(small(config), tmp_path)


def test_variable_lengths(config):
    varied = replace(config, length=replace(config.length, min=3, max=7))
    assert {len(render(varied, "train", i)[1]) for i in range(40)} == {3, 4, 5, 6, 7}


def test_cli(tmp_path, capsys):
    values = yaml.safe_load(DEMO.read_text())
    for key in ("fonts", "unseen_fonts"):
        values[key] = [str((DEMO.parent / f).resolve()) for f in values[key]]
    values["splits"] = {"train": 100, "val": 1, "test": 1}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(values))
    args = ["generate", "--config", str(path), "--out", str(tmp_path / "d")]
    assert main([*args, "--train-size", "2", "--workers", "1"]) == 0
    assert "train: 2 images" in capsys.readouterr().out
    assert main(args) == 1
    assert "not empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fonts": ["missing.ttf"]}, "font not found"),
        ({"blur": [1.0, 0.0]}, "blur"),
        ({"text": [0, 300]}, "colours are 0..255"),
        ({"length_weights": [1, 2]}, "length_weights needs 1"),
        ({"sparkle": 1}, "unknown key(s): sparkle"),
    ],
)
def test_bad_config(tmp_path, change, message):
    values = yaml.safe_load(DEMO.read_text())
    for key in ("fonts", "unseen_fonts"):
        values[key] = [str((DEMO.parent / f).resolve()) for f in values[key]]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({**values, **change}))
    with pytest.raises(ConfigError) as error:
        load_generate_config(path)
    assert message in str(error.value)


def test_vendored_fonts_match_the_lock():
    import hashlib

    root = DEMO.parents[2]
    lines = (root / "fonts/fonts.lock").read_text().splitlines()
    rows = [line.split(" | ") for line in lines if not line.startswith("#")]
    assert sorted(r[3] for r in rows) == sorted(
        str(p.relative_to(root)) for p in root.glob("fonts/*/*.ttf")
    )
    for _, _, digest, file in rows:
        assert hashlib.sha256((root / file).read_bytes()).hexdigest() == digest


def test_glyphs_use_the_basic_layout_so_images_ignore_installed_shaping_libraries(
    config, monkeypatch
):
    asked = {}
    monkeypatch.setattr(ImageFont, "truetype", lambda *args, **kwargs: asked.update(kwargs))
    _font.__wrapped__(config.fonts[0], 40)
    assert asked["layout_engine"] == ImageFont.Layout.BASIC
