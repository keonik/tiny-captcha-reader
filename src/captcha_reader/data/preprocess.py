"""The one definition of image -> model input. The Bun example mirrors it step for step."""

from pathlib import Path

import numpy as np

from captcha_reader.data.images import ImageError, open_rgb

VERSION = 1


def area_weights(src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
    """For each output pixel, the source pixels it covers and how much of each."""
    scale = src / dst
    taps = int(np.ceil(scale)) + 1
    indices = np.zeros((dst, taps), np.int64)
    weights = np.zeros((dst, taps), np.float64)
    for d in range(dst):
        low = d * scale
        high = low + scale
        start = int(np.floor(low))
        end = min(src, int(np.ceil(high)))
        for k, s in enumerate(range(start, end)):
            indices[d, k] = s
            weights[d, k] = (min(s + 1, high) - max(s, low)) / scale
    return indices, weights


def resize_area(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    """Area-averaging downscale of an HxWx3 uint8 array."""
    source_height, source_width = rgb.shape[:2]
    if source_height < height or source_width < width:
        raise ImageError(
            f"{source_width}x{source_height} is smaller than the {width}x{height} input"
        )
    # Sum one tap at a time, in the same order as the TypeScript, so rounding agrees.
    indices, weights = area_weights(source_width, width)
    horizontal = np.zeros((source_height, width, 3), np.float64)
    for k in range(indices.shape[1]):
        horizontal += weights[None, :, k, None] * rgb[:, indices[:, k]]
    horizontal = horizontal.astype(np.float32).astype(np.float64)
    indices, weights = area_weights(source_height, height)
    out = np.zeros((height, width, 3), np.float64)
    for k in range(indices.shape[1]):
        out += weights[:, k, None, None] * horizontal[indices[:, k]]
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)


def load_pixels(path: Path, height: int, width: int) -> np.ndarray:
    return resize_area(np.asarray(open_rgb(path)), height, width)


def normalise(pixels: np.ndarray) -> np.ndarray:
    """NxHxWx3 uint8 -> Nx3xHxW float32 in [-1, 1]."""
    scaled = (pixels / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(scaled.transpose(0, 3, 1, 2), np.float32)
