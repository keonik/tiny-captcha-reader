import json
import sys
from dataclasses import replace
from pathlib import Path

from captcha_reader.generate import render as renderer
from captcha_reader.generate.config import load_generate_config

CONFIG = Path(__file__).parent / "../configs/generate/demo.yaml"


def drawn(config, split: str, index: int):
    spans = []
    paste = renderer._paste

    def noted(canvas, mask, x, y, colour):
        spans.append((x / canvas.shape[1], (x + mask.shape[1]) / canvas.shape[1]))
        paste(canvas, mask, x, y, colour)

    renderer._paste = noted
    try:
        image, label = renderer.render(config, split, index)
    finally:
        renderer._paste = paste
    return image, label, spans


def main(seed: int, split: str, indices: list[int], save: Path | None) -> None:
    config = replace(load_generate_config(CONFIG), seed=seed)
    out = {}
    for index in indices:
        image, label, spans = drawn(config, split, index)
        out[f"{index:06d}.png"] = {"label": label, "spans": spans}
        if save:
            image.save(save / f"{index:06d}.png")
    print(json.dumps(out))


if __name__ == "__main__":
    seed, split, indices, *save = sys.argv[1:]
    main(int(seed), split, [int(i) for i in indices.split(",")], Path(save[0]) if save else None)
