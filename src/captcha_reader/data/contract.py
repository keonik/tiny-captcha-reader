"""The dataset contract: `dataset.yaml` plus fixed `train`, `val` and `test` JSONL split files."""

import json
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath

from captcha_reader.config import ConfigError, load_config

FORMAT = 1
SPLITS = ("train", "val", "test")
OPTIONAL_SPLITS = ("test_unseen_font",)  # checked and evaluated when present


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class Length:
    min: int
    max: int


@dataclass(frozen=True)
class DatasetSpec:
    format: int
    alphabet: str
    length: Length
    case_sensitive: bool = False

    def normalise(self, label: str) -> str:
        return label if self.case_sensitive else label.upper()


@dataclass(frozen=True)
class Row:
    split: str
    line: int
    image: str
    label: str

    @property
    def where(self) -> str:
        return f"{self.split}.jsonl:{self.line}"


def load_spec(root: Path) -> DatasetSpec:
    try:
        spec = load_config(DatasetSpec, Path(root) / "dataset.yaml")
    except ConfigError as error:
        raise DatasetError(str(error)) from error
    if spec.format != FORMAT:
        raise DatasetError(f"dataset.yaml: unknown format {spec.format}, expected {FORMAT}")
    spec = replace(spec, alphabet=spec.normalise(spec.alphabet))
    if not spec.alphabet:
        raise DatasetError("dataset.yaml: alphabet is empty")
    repeated = sorted({c for c in spec.alphabet if spec.alphabet.count(c) > 1})
    if repeated:
        raise DatasetError(f"dataset.yaml: alphabet repeats {''.join(repeated)!r}")
    if not 1 <= spec.length.min <= spec.length.max:
        raise DatasetError("dataset.yaml: length needs 1 <= min <= max")
    return spec


def read_split(root: Path, split: str, spec: DatasetSpec) -> tuple[list[Row], list[str]]:
    """Return the well-formed rows of one split and a message for each problem found."""
    name = f"{split}.jsonl"
    try:
        lines = (Path(root) / name).read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as error:
        return [], [f"{name}: cannot read: {error}"]
    rows, problems = [], []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = f"{name}:{number}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(f"{where}: malformed row: {error.msg}")
            continue
        if not (
            isinstance(record, dict)
            and set(record) == {"image", "label"}
            and all(isinstance(v, str) and v for v in record.values())
        ):
            problems.append(f'{where}: malformed row: expected {{"image": str, "label": str}}')
            continue
        image = record["image"]
        if PurePosixPath(image).is_absolute() or PureWindowsPath(image).anchor:
            problems.append(f"{where}: absolute path {image!r}")
        elif ".." in image.replace("\\", "/").split("/"):
            problems.append(f"{where}: path contains '..': {image!r}")
        else:
            rows.append(Row(split, number, image, spec.normalise(record["label"])))
    if not rows and not problems:
        problems.append(f"{name}: no rows")
    return rows, problems
