import shutil

import pytest
from conftest import SPEC
from PIL import Image

from captcha_reader.cli import main
from captcha_reader.data.validate import min_time_steps, validate


def assert_error(dataset, message, **kwargs):
    report = validate(dataset.root, **kwargs)
    assert any(message in e for e in report.errors), report.errors


def test_a_good_dataset_passes(dataset, capsys):
    assert main(["validate", str(dataset.root)]) == 0
    out = capsys.readouterr().out
    assert "train: 2 images" in out
    assert "length 5: 4" in out
    assert "test sha256: " in out


def test_a_bad_dataset_exits_non_zero(dataset, capsys):
    (dataset.root / "images/a.png").unlink()
    assert main(["validate", str(dataset.root)]) == 1
    assert "missing file" in capsys.readouterr().out


def test_lower_case_labels_are_upper_cased(dataset):
    dataset.rows["val"] = [("images/c.png", "z9x8y")]
    dataset.save()
    assert validate(dataset.root).ok


def test_case_sensitive_labels_are_kept(dataset):
    dataset.spec(**{**SPEC, "case_sensitive": True})
    dataset.rows["val"] = [("images/c.png", "z9x8y")]
    dataset.save()
    assert_error(dataset, "outside the alphabet")


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"format": 2}, "unknown format"),
        ({"alphabet": "AAB"}, "alphabet repeats"),
        ({"alphabet": "aA"}, "alphabet repeats"),
        ({"alphabet": ""}, "alphabet is empty"),
        ({"length": {"min": 6, "max": 5}}, "min <= max"),
        ({"colour": "red"}, "unknown key(s): colour"),
    ],
)
def test_bad_dataset_yaml(dataset, spec, message):
    dataset.spec(**{**SPEC, **spec})
    assert_error(dataset, message)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "malformed row"),
        ('{"image": "images/a.png"}', "malformed row"),
        ('{"image": "images/a.png", "label": 5}', "malformed row"),
        ('{"image": "/etc/a.png", "label": "K7Q2M"}', "absolute path"),
        ('{"image": "C:\\\\a.png", "label": "K7Q2M"}', "absolute path"),
        ('{"image": "images/../a.png", "label": "K7Q2M"}', "contains '..'"),
    ],
)
def test_bad_rows(dataset, line, message):
    (dataset.root / "val.jsonl").write_text(line + "\n")
    assert_error(dataset, message)


def test_missing_split_file(dataset):
    (dataset.root / "test.jsonl").unlink()
    assert_error(dataset, "test.jsonl: cannot read")


def test_empty_split(dataset):
    (dataset.root / "val.jsonl").write_text("\n")
    assert_error(dataset, "val.jsonl: no rows")


@pytest.mark.parametrize(
    ("label", "message"),
    [("K7Q-M", "outside the alphabet"), ("K7Q2", "length is outside")],
)
def test_bad_labels(dataset, label, message):
    dataset.rows["val"] = [("images/c.png", label)]
    dataset.save()
    assert_error(dataset, message)


def test_label_the_model_cannot_emit(dataset):
    assert min_time_steps("AAAAA") == 9
    dataset.rows["val"] = [("images/c.png", "AAAAA")]
    dataset.save()
    dataset.image("images/c.png", size=(240, 80), colour=(1, 2, 3))
    assert_error(dataset, "needs 9 time steps, the model has 8", input_size=(16, 32))


@pytest.mark.parametrize("content", [b"", b"not an image", b"\x89PNG\r\n\x1a\ntruncated"])
def test_undecodable_image(dataset, content):
    (dataset.root / "images/c.png").write_bytes(content)
    assert_error(dataset, "undecodable image")


@pytest.mark.parametrize(("mode", "message"), [("P", "palette"), ("I;16", "16-bit")])
def test_unsupported_png_kinds(dataset, mode, message):
    target = dataset.root / "images/c.png"
    Image.new(mode, (240, 80)).save(target)
    assert_error(dataset, message)


@pytest.mark.parametrize("mode", ["L", "LA", "RGBA"])
def test_supported_png_kinds(dataset, mode):
    dataset.image("images/c.png", colour=(9, 9, 9), mode=mode)
    assert validate(dataset.root).ok


def test_same_image_in_two_splits(dataset):
    shutil.copy(dataset.root / "images/a.png", dataset.root / "images/c.png")
    dataset.rows["val"] = [("images/c.png", "K7Q2M")]
    dataset.save()
    assert_error(dataset, "in two splits")


def test_same_image_with_two_labels(dataset):
    shutil.copy(dataset.root / "images/a.png", dataset.root / "images/b.png")
    assert_error(dataset, "different label")


def test_image_smaller_than_input(dataset):
    dataset.image("images/c.png", size=(160, 80))
    assert_error(dataset, "160x80 is smaller than the 192x64 input")


def test_input_size_must_suit_the_model(dataset):
    assert_error(dataset, "multiple of 16", input_size=(60, 192))


def test_warnings(dataset):
    dataset.image("images/c.png", size=(800, 80), colour=(5, 5, 5))
    report = validate(dataset.root)
    text = "\n".join(report.warnings)
    assert report.ok
    assert "characters absent from train" in text
    assert "characters absent from test" in text
    assert "test split has 1 images" in text
    assert "aspect ratio" in text


def test_uneven_characters_warn(dataset):
    dataset.rows["train"] = [("images/a.png", "AAAAA"), ("images/b.png", "AAAAB")]
    dataset.save()
    assert any("very uneven" in w for w in validate(dataset.root).warnings)


def test_hashes_follow_content(dataset):
    before = validate(dataset.root).hashes
    dataset.image("images/d.png", colour=(1, 1, 1))
    after = validate(dataset.root).hashes
    assert before["train"] == after["train"]
    assert before["test"] != after["test"]


@pytest.mark.parametrize("raised", [ValueError, SyntaxError, OverflowError])
def test_any_exception_pillow_raises_for_damaged_input_is_reported(dataset, monkeypatch, raised):
    def damaged(*args, **kwargs):
        raise raised("damaged")

    monkeypatch.setattr(Image, "open", damaged)
    assert_error(dataset, "undecodable image: damaged")
