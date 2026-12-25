"""Decode a split once, at the model's input size, into memory."""

import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from captcha_reader.data.contract import DatasetError, DatasetSpec, read_split
from captcha_reader.data.preprocess import load_pixels


def load_split(
    root: Path, split: str, spec: DatasetSpec, size: tuple[int, int], workers: int = 1
) -> tuple[np.ndarray, list[str], list[str]]:
    """Return NxHxWx3 pixels, labels and image paths, in file order."""
    rows, problems = read_split(root, split, spec)
    if problems:
        raise DatasetError("\n".join(problems))
    paths = [str(Path(root) / r.image) for r in rows]
    load = partial(load_pixels, height=size[0], width=size[1])
    pixels = np.empty((len(rows), *size, 3), np.uint8)
    if workers > 1 and len(rows) > 512:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for i, image in enumerate(pool.imap(load, paths, 64)):
                pixels[i] = image
    else:
        for i, path in enumerate(paths):
            pixels[i] = load(path)
    return pixels, [r.label for r in rows], [r.image for r in rows]
