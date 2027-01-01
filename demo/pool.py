import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from captcha_reader.generate.config import load_generate_config
from captcha_reader.generate.dataset import generate

SEED_NO_SPLIT_WAS_DRAWN_FROM = 7_654_321
COUNT = 200


def main(out: Path) -> None:
    config = load_generate_config(Path(__file__).parent / "../configs/generate/demo.yaml")
    splits = replace(config.splits, train=0, val=0, test=COUNT, test_unseen_font=0)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        generate(replace(config, seed=SEED_NO_SPLIT_WAS_DRAWN_FROM, splits=splits), data, workers=4)
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(data / "images" / "test", out)
        rows = (data / "test.jsonl").read_text().splitlines()
        labels = {Path(r["image"]).name: r["label"] for r in map(json.loads, rows)}
        (out / "labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
