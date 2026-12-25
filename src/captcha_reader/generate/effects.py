"""Image effects. All resampling uses fixed-point integer arithmetic so output is repeatable."""

import math

import numpy as np

SUB = 16  # sampling positions per pixel


def sample(source: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear sample an HxW or HxWxC uint8 array at (xs, ys), clamping at the edges."""
    height, width = source.shape[:2]
    fx = np.clip(np.rint(xs * SUB).astype(np.int64), 0, (width - 1) * SUB)
    fy = np.clip(np.rint(ys * SUB).astype(np.int64), 0, (height - 1) * SUB)
    x0, wx = np.divmod(fx, SUB)
    y0, wy = np.divmod(fy, SUB)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    if source.ndim == 3:
        wx, wy = wx[..., None], wy[..., None]
    wide = source.astype(np.int64)
    top = wide[y0, x0] * (SUB - wx) + wide[y0, x1] * wx
    bottom = wide[y1, x0] * (SUB - wx) + wide[y1, x1] * wx
    total = top * (SUB - wy) + bottom * wy
    return ((total + SUB * SUB // 2) // (SUB * SUB)).astype(np.uint8)


def rotate(mask: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate a glyph mask about its centre, growing the frame so nothing is cut off."""
    radians = math.radians(degrees)
    cos, sin = math.cos(radians), math.sin(radians)
    height, width = mask.shape
    out_width = math.ceil(abs(width * cos) + abs(height * sin)) + 2
    out_height = math.ceil(abs(width * sin) + abs(height * cos)) + 2
    padded = np.zeros((out_height + 2, out_width + 2), np.uint8)
    top, left = (padded.shape[0] - height) // 2, (padded.shape[1] - width) // 2
    padded[top : top + height, left : left + width] = mask
    ys, xs = np.mgrid[0:out_height, 0:out_width].astype(np.float64)
    xs -= (out_width - 1) / 2
    ys -= (out_height - 1) / 2
    source_x = cos * xs + sin * ys + left + (width - 1) / 2
    source_y = -sin * xs + cos * ys + top + (height - 1) / 2
    return sample(padded, source_x, source_y)


def sine_warp(
    image: np.ndarray,
    amplitude_x: float,
    period_x: float,
    phase_x: float,
    amplitude_y: float,
    period_y: float,
    phase_y: float,
) -> np.ndarray:
    """Shift rows sideways and columns up and down along sine waves."""
    height, width = image.shape[:2]
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    source_x = xs + amplitude_x * np.sin(2 * math.pi * ys / period_x + phase_x)
    source_y = ys + amplitude_y * np.sin(2 * math.pi * xs / period_y + phase_y)
    return sample(image, source_x, source_y)


def gradient(width: int, height: int, start, end, angle: float) -> np.ndarray:
    """An HxWx3 linear blend from `start` to `end` along `angle` radians."""
    ys, xs = np.mgrid[0:height, 0:width]
    projected = xs * round(math.cos(angle), 6) + ys * round(math.sin(angle), 6)
    low, high = projected.min(), projected.max()
    t = np.rint((projected - low) / max(high - low, 1e-9) * 256).astype(np.int64)[..., None]
    blended = np.asarray(start, np.int64) * (256 - t) + np.asarray(end, np.int64) * t
    return ((blended + 128) // 256).astype(np.uint8)
