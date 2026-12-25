"""Write a dataset folder that follows the contract."""

import json
import multiprocessing
from functools import partial
from pathlib import Path

import yaml

from captcha_reader.data.contract import FORMAT
from captcha_reader.generate.config import GenerateConfig
from captcha_reader.generate.render import render


class GenerateError(ValueError):
    pass


def _write(config: GenerateConfig, out: Path, split: str, index: int) -> str:
    image, label = render(config, split, index)
    name = f"images/{split}/{index:06d}.png"
    image.save(out / name, compress_level=3)
    return json.dumps({"image": name, "label": label})


def generate(config: GenerateConfig, out: Path, workers: int = 1) -> dict[str, int]:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise GenerateError(f"{out} is not empty; choose a new folder")
    counts = {name: n for name, n in vars(config.splits).items() if n}
    out.mkdir(parents=True, exist_ok=True)
    spec = {
        "format": FORMAT,
        "alphabet": config.alphabet,
        "length": {"min": config.length.min, "max": config.length.max},
        "case_sensitive": config.alphabet != config.alphabet.upper(),
    }
    (out / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        for split, count in counts.items():
            (out / "images" / split).mkdir(parents=True)
            write = partial(_write, config, out, split)
            rows = pool.imap(write, range(count), 64) if pool else map(write, range(count))
            with open(out / f"{split}.jsonl", "w", encoding="utf-8") as manifest:
                for row in rows:
                    manifest.write(row + "\n")
    finally:
        if pool:
            pool.close()
            pool.join()
    return counts
