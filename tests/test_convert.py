import importlib.util
from pathlib import Path

from PIL import Image

from captcha_reader.data.validate import validate

spec = importlib.util.spec_from_file_location(
    "convert", Path(__file__).parents[1] / "examples/convert.py"
)
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)


def images(folder: Path, count: int) -> list[str]:
    folder.mkdir()
    names = []
    for i in range(count):
        label = f"ab{i:03d}"
        Image.new("RGB", (240, 80), (i % 256, i // 256, 7)).save(folder / f"{label}_1.png")
        names.append(label)
    return names


def test_labels_in_file_names(tmp_path):
    images(tmp_path / "in", 60)
    out = tmp_path / "out"
    assert convert.main(["filenames", str(tmp_path / "in"), "--out", str(out)]) == 0
    report = validate(out)
    assert report.ok, report.errors
    assert sum(report.counts.values()) == 60 and min(report.counts.values()) > 0
    assert '"AB0' in (out / "train.jsonl").read_text()


def test_csv_with_splits(tmp_path):
    names = images(tmp_path / "in", 3)
    rows = [f"in/{n}_1.png,{n},{s}" for n, s in zip(names, convert.SPLITS, strict=True)]
    (tmp_path / "l.csv").write_text("\n".join(["image,label,split", *rows]) + "\n")
    out = tmp_path / "out"
    assert convert.main(["csv", str(tmp_path / "l.csv"), "--out", str(out)]) == 0
    assert validate(out).counts == {"train": 1, "val": 1, "test": 1}
    assert convert.main(["csv", str(tmp_path / "l.csv"), "--out", str(out)]) == 1


def test_nothing_to_convert(tmp_path):
    assert convert.main(["filenames", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
