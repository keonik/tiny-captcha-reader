"""Training-time distortion."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from captcha_reader.data.preprocess import normalise
from captcha_reader.train.config import Augment


def draw_lines(pixels: np.ndarray, rng: np.random.Generator, share: float = 0.3) -> np.ndarray:
    """Draw a stray line or two across some of an NxHxWx3 batch."""
    out = pixels.copy()
    height, width = pixels.shape[1:3]
    for i in np.flatnonzero(rng.random(len(pixels)) < share):
        image = Image.fromarray(out[i])
        draw = ImageDraw.Draw(image)
        for _ in range(rng.integers(1, 3)):
            points = [
                (int(rng.integers(-8, width + 8)), int(rng.integers(0, height)))
                for _ in range(rng.integers(2, 5))
            ]
            draw.line(points, fill=tuple(int(v) for v in rng.integers(0, 256, 3)), width=1)
        out[i] = np.asarray(image)
    return out


def _affine(x: torch.Tensor) -> torch.Tensor:
    n, device = len(x), x.device

    def spread(amount: float) -> torch.Tensor:
        return (torch.rand(n, device=device) - 0.5) * amount

    angle = spread(2 * math.radians(4))
    scale = 1 + spread(0.2)
    shear = spread(0.2)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = torch.cos(angle) / scale
    theta[:, 0, 1] = -torch.sin(angle) / scale + shear
    theta[:, 0, 2] = spread(0.08)
    theta[:, 1, 0] = torch.sin(angle) / scale
    theta[:, 1, 1] = torch.cos(angle) / scale
    theta[:, 1, 2] = spread(0.12)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    # MPS has reflection padding for grid_sample but not every other mode.
    return F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)


def make_batch(
    pixels: np.ndarray, settings: Augment, device: torch.device, rng: np.random.Generator
) -> torch.Tensor:
    """uint8 NxHxWx3 -> augmented float input on the device."""
    if settings.lines:
        pixels = draw_lines(pixels, rng)
    x = torch.from_numpy(normalise(pixels)).to(device)
    n = len(x)
    if settings.affine:
        x = _affine(x)
    if settings.brightness:
        gain = 1 + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.5
        x = x * gain + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.4
    if settings.noise:
        x = x + torch.randn_like(x) * torch.rand(n, 1, 1, 1, device=device) * 0.1
    if settings.channel_swap and rng.random() < 0.5:
        x = x[:, torch.from_numpy(rng.permutation(3)).to(device)].contiguous()
    return x
