"""Turn labelled images into a dataset folder.

Label in the file name (`K7Q2M.png`, or `K7Q2M_2.png` for a second image with that label):
    uv run python examples/convert.py filenames my-images/ --out data/mine

CSV with `image,label` columns and an optional `split` column, image paths relative to the CSV:
    uv run python examples/convert.py csv labels.csv --out data/mine

Without a `split` column, each image's split comes from a hash of its bytes, about 80% train,
10% val and 10% test, so identical files always land in the same split. Then run `validate`.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

SPLITS = ("train", "val", "test")
SUFFIXES = (".png", ".jpg", ".jpeg")


def from_filenames(folder: Path) -> list[tuple[Path, str, str | None]]:
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES)
    return [(p, p.stem.split("_")[0], None) for p in paths]


def from_csv(path: Path) -> list[tuple[Path, str, str | None]]:
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return [(path.parent / r["image"], r["label"].strip(), r.get("split") or None) for r in rows]


def split_of(data: bytes) -> str:
    bucket = int.from_bytes(hashlib.sha256(data).digest()[:4], "big") % 10
    return {0: "val", 1: "test"}.get(bucket, "train")


def convert(
    items: list[tuple[Path, str, str | None]], out: Path, case_sensitive: bool = False
) -> dict[str, int]:
    if not items:
        raise ValueError("no labelled images found")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    rows: dict[str, list[str]] = {split: [] for split in SPLITS}
    labels = []
    for number, (source, label, split) in enumerate(items):
        data = source.read_bytes()
        split = split or split_of(data)
        if split not in SPLITS:
            raise ValueError(f"{source}: unknown split {split!r}")
        label = label if case_sensitive else label.upper()
        name = f"images/{split}/{number:06d}{source.suffix.lower()}"
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / name)
        rows[split].append(json.dumps({"image": name, "label": label}))
        labels.append(label)
    spec = {
        "format": 1,
        "alphabet": "".join(sorted(set("".join(labels)))),
        "length": {"min": min(map(len, labels)), "max": max(map(len, labels))},
        "case_sensitive": case_sensitive,
    }
    (out / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    for split, lines in rows.items():
        (out / f"{split}.jsonl").write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")
    return {split: len(lines) for split, lines in rows.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("kind", choices=("filenames", "csv"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case-sensitive", action="store_true")
    args = parser.parse_args(argv)
    read = from_filenames if args.kind == "filenames" else from_csv
    try:
        counts = convert(read(args.source), args.out, args.case_sensitive)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("\n".join(f"{split}: {n}" for split, n in counts.items()))
    print("Check the alphabet in dataset.yaml: it holds only the characters seen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
