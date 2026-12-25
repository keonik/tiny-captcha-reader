"""Run a trained reader over one split and write `report.json` and `report.md`."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from captcha_reader.data.contract import DatasetError, load_spec, read_split
from captcha_reader.data.images import manifest_hash, open_rgb, pixel_hash
from captcha_reader.data.preprocess import resize_area
from captcha_reader.eval.metrics import score
from captcha_reader.train.checkpoint import load_model
from captcha_reader.train.device import pick_device
from captcha_reader.train.loop import predict

CHUNK = 256
SHEET_LIMIT = 60


def evaluate(
    run: Path,
    data: Path,
    split: str = "test",
    out: Path | None = None,
    sheet: bool = False,
    device: str = "auto",
) -> dict:
    model, trained = load_model(run)
    spec = load_spec(data)
    if spec.alphabet != trained.spec.alphabet:
        raise DatasetError("the run was trained with a different alphabet from this dataset")
    rows, problems = read_split(data, split, spec)
    if problems:
        raise DatasetError("\n".join(problems))
    where = pick_device(device)
    model.to(where)
    size = trained.config.input_size
    reads, manifest = [], []
    for start in range(0, len(rows), CHUNK):
        pixels = []
        for row in rows[start : start + CHUNK]:
            image = open_rgb(Path(data) / row.image)
            manifest.append((row.image, row.label, pixel_hash(image)))
            pixels.append(resize_area(np.asarray(image), *size))
        reads += predict(model, np.stack(pixels), spec.alphabet, where)

    result = {"split": split, "split_sha256": manifest_hash(manifest)}
    result |= score([r.label for r in rows], [r.text for r in reads], [r.confidence for r in reads])
    misses = [
        {"image": row.image, "label": row.label, "read": read.text, "confidence": read.confidence}
        for row, read in zip(rows, reads, strict=True)
        if row.label != read.text
    ]
    result["misses"] = misses

    out = Path(out or run)
    out.mkdir(parents=True, exist_ok=True)
    name = "report" if split == "test" else f"report-{split}"
    (out / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / f"{name}.md").write_text(markdown(result), encoding="utf-8")
    if sheet and misses:
        miss_sheet(Path(data), misses).save(out / f"{name}-misses.png")
    return result


def markdown(result: dict) -> str:
    low, high = result["exact_ci95"]
    lines = [
        f"# Evaluation on `{result['split']}`",
        "",
        f"- images: {result['n']}",
        f"- exact match: {result['exact']:.1%} (95% bootstrap interval {low:.1%} to {high:.1%})",
        f"- character error rate: {result['character_error_rate']:.2%}",
        f"- split sha256: `{result['split_sha256']}`",
        "",
        "Compare two reports only when their split hashes match.",
        "",
        "## Accuracy by length",
        "",
        "| length | images | exact |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {k} | {v['n']} | {v['exact']:.1%} |" for k, v in result["by_length"].items()]
    lines += [
        "",
        "## Coverage against accuracy",
        "",
        "Confidence is the probability of the best CTC path. It was weakly calibrated in our use;",
        "measure it on your data before relying on a threshold.",
        "",
        "| threshold | kept | coverage | accuracy of kept |",
        "| --- | --- | --- | --- |",
    ]
    for row in result["coverage"]:
        accuracy = "-" if row["accuracy"] is None else f"{row['accuracy']:.1%}"
        lines.append(f"| {row['threshold']} | {row['kept']} | {row['coverage']:.1%} | {accuracy} |")
    wrong = sorted(
        (
            (count, truth or "(extra)", read or "(missed)")
            for truth, row in result["confusion"].items()
            for read, count in row.items()
            if truth != read
        ),
        reverse=True,
    )[:15]
    lines += ["", "## Most common character errors", "", "| true | read as | count |"]
    lines += ["| --- | --- | --- |"]
    lines += [f"| {truth} | {read} | {count} |" for count, truth, read in wrong]
    return "\n".join(lines) + "\n"


def miss_sheet(data: Path, misses: list[dict], columns: int = 4) -> Image.Image:
    shown = misses[:SHEET_LIMIT]
    cell = (240, 100)
    rows = (len(shown) + columns - 1) // columns
    sheet = Image.new("RGB", (cell[0] * columns, cell[1] * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for i, miss in enumerate(shown):
        x, y = cell[0] * (i % columns), cell[1] * (i // columns)
        image = open_rgb(data / miss["image"])
        image.thumbnail((cell[0], cell[1] - 16))
        sheet.paste(image, (x, y))
        draw.text((x + 4, y + cell[1] - 14), f"{miss['label']}  read {miss['read']}", fill="black")
    return sheet
