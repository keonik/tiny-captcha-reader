"""Check a dataset folder against the contract before anything trains on it."""

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from captcha_reader.data.contract import (
    OPTIONAL_SPLITS,
    SPLITS,
    DatasetError,
    DatasetSpec,
    Row,
    load_spec,
    read_split,
)
from captcha_reader.data.images import ImageError, manifest_hash, open_rgb, pixel_hash

INPUT_SIZE = (64, 192)  # height, width
SMALL_TEST_SPLIT = 500
UNEVEN_CHARACTERS = 5.0
ASPECT_FACTOR = 1.5


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    lengths: Counter = field(default_factory=Counter)
    hashes: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def format(self) -> str:
        out = [f"{split}: {n} images" for split, n in self.counts.items()]
        out += [f"length {k}: {n}" for k, n in sorted(self.lengths.items())]
        out += [f"{split} sha256: {h}" for split, h in self.hashes.items()]
        out += [f"warning: {w}" for w in self.warnings]
        out += [f"error: {e}" for e in self.errors]
        out.append("ok" if self.ok else f"{len(self.errors)} error(s)")
        return "\n".join(out)


def min_time_steps(label: str) -> int:
    """CTC needs one step per character plus a blank between adjacent repeats."""
    return len(label) + sum(a == b for a, b in zip(label, label[1:], strict=False))


def validate(root: Path, input_size: tuple[int, int] = INPUT_SIZE) -> Report:
    root = Path(root)
    report = Report()
    height, width = input_size
    if height < 16 or height % 16 or width < 4 or width % 4:
        report.errors.append(
            f"input size {height}x{width}: height must be a multiple of 16 and width of 4"
        )
        return report
    try:
        spec = load_spec(root)
    except DatasetError as error:
        report.errors.append(str(error))
        return report

    seen: dict[str, Row] = {}  # pixel hash -> first row that used it
    characters = {split: Counter() for split in (*SPLITS, *OPTIONAL_SPLITS)}
    odd_aspect = 0
    extra = [s for s in OPTIONAL_SPLITS if (root / f"{s}.jsonl").exists()]
    for split in (*SPLITS, *extra):
        rows, problems = read_split(root, split, spec)
        report.errors += problems
        report.counts[split] = len(rows)
        manifest = []
        for row in rows:
            report.lengths[len(row.label)] += 1
            characters[split].update(row.label)
            report.errors += _check_label(row, spec, width // 4)
            try:
                image = open_rgb(root / row.image)
            except ImageError as error:
                report.errors.append(f"{row.where}: {row.image}: {error}")
                continue
            if image.width < width or image.height < height:
                report.errors.append(
                    f"{row.where}: {row.image}: {image.width}x{image.height} is smaller than "
                    f"the {width}x{height} input"
                )
            ratio = (image.width / image.height) / (width / height)
            odd_aspect += not 1 / ASPECT_FACTOR <= ratio <= ASPECT_FACTOR
            pixels = pixel_hash(image)
            manifest.append((row.image, row.label, pixels))
            first = seen.setdefault(pixels, row)
            if first.split != row.split:
                report.errors.append(f"{row.where}: same image as {first.where}, in two splits")
            if first.label != row.label:
                report.errors.append(f"{row.where}: same image as {first.where}, different label")
        report.hashes[split] = manifest_hash(manifest)

    _warn(report, spec, characters, odd_aspect)
    return report


def _check_label(row: Row, spec: DatasetSpec, steps: int) -> list[str]:
    errors = []
    outside = sorted(set(row.label) - set(spec.alphabet))
    if outside:
        errors.append(f"{row.where}: label {row.label!r} has characters outside the alphabet")
    if not spec.length.min <= len(row.label) <= spec.length.max:
        errors.append(
            f"{row.where}: label {row.label!r} length is outside "
            f"{spec.length.min}..{spec.length.max}"
        )
    if min_time_steps(row.label) > steps:
        errors.append(
            f"{row.where}: label {row.label!r} needs {min_time_steps(row.label)} time steps, "
            f"the model has {steps}"
        )
    return errors


def _warn(report: Report, spec: DatasetSpec, characters: dict, odd_aspect: int) -> None:
    for split in ("train", "test"):
        absent = [c for c in spec.alphabet if not characters[split][c]]
        if absent and report.counts.get(split):
            report.warnings.append(f"characters absent from {split}: {''.join(absent)}")
    total = sum(characters.values(), Counter())
    used = [total[c] for c in spec.alphabet if total[c]]
    if used and max(used) > UNEVEN_CHARACTERS * min(used):
        report.warnings.append(
            f"character counts are very uneven: {min(used)} to {max(used)} per character"
        )
    n = report.counts.get("test", 0)
    if 0 < n < SMALL_TEST_SPLIT:
        half_width = 196 * math.sqrt(0.25 / n)
        report.warnings.append(
            f"test split has {n} images: the 95% interval on accuracy is up to "
            f"+/- {half_width:.1f} points"
        )
    if odd_aspect:
        report.warnings.append(f"{odd_aspect} image(s) have an aspect ratio far from the input's")
