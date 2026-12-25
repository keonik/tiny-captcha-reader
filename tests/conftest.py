import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

SPEC = {
    "format": 1,
    "alphabet": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "length": {"min": 5, "max": 5},
    "case_sensitive": False,
}


class Dataset:
    """A small valid dataset that a test can then break."""

    def __init__(self, root: Path):
        self.root = root
        self.rows = {
            "train": [("images/a.png", "K7Q2M"), ("images/b.png", "AAB12")],
            "val": [("images/c.png", "Z9X8Y")],
            "test": [("images/d.png", "PL0K3")],
        }
        self.spec(**SPEC)
        for shade, (path, _) in enumerate(r for rows in self.rows.values() for r in rows):
            self.image(path, colour=(shade * 40, 100, 100))
        self.save()

    def spec(self, **values):
        (self.root / "dataset.yaml").write_text(yaml.safe_dump(values))

    def image(self, path, size=(240, 80), colour=(0, 0, 0), mode="RGB"):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, colour).convert(mode).save(target)

    def save(self):
        for split, rows in self.rows.items():
            lines = [json.dumps({"image": i, "label": label}) for i, label in rows]
            (self.root / f"{split}.jsonl").write_text("\n".join(lines) + "\n")


@pytest.fixture
def dataset(tmp_path):
    return Dataset(tmp_path)
