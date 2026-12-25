"""One (seed, split, index, config) gives one (image, label)."""

import math
import random
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from captcha_reader.generate import effects
from captcha_reader.generate.config import GenerateConfig


@lru_cache(maxsize=256)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    # The basic layout engine does not depend on which shaping libraries a machine has.
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def _glyph(character: str, path: str, size: int) -> np.ndarray:
    font = _font(path, size)
    left, top, right, bottom = font.getbbox(character)
    mask = Image.new("L", (max(1, right - left), max(1, bottom - top)), 0)
    ImageDraw.Draw(mask).text((-left, -top), character, fill=255, font=font)
    return np.asarray(mask)


def _colour(rng: random.Random, bounds: tuple[int, int]) -> tuple[int, int, int]:
    return tuple(rng.randint(*bounds) for _ in range(3))


def _paste(canvas: np.ndarray, mask: np.ndarray, x: int, y: int, colour) -> None:
    height, width = canvas.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + mask.shape[1], width), min(y + mask.shape[0], height)
    if x0 >= x1 or y0 >= y1:
        return
    alpha = mask[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.int64)[..., None]
    region = canvas[y0:y1, x0:x1].astype(np.int64)
    blended = region * (255 - alpha) + np.asarray(colour, np.int64) * alpha
    canvas[y0:y1, x0:x1] = ((blended + 127) // 255).astype(np.uint8)


def _label(rng: random.Random, config: GenerateConfig) -> str:
    lengths = range(config.length.min, config.length.max + 1)
    length = rng.choices(lengths, weights=config.length_weights)[0]
    return "".join(rng.choice(config.alphabet) for _ in range(length))


def _draw_text(rng: random.Random, config: GenerateConfig, canvas, label, fonts) -> None:
    width, height = config.canvas.width, config.canvas.height
    glyphs = []
    for character in label:
        mask = _glyph(character, rng.choice(fonts), rng.randint(*config.font_size))
        glyphs.append(effects.rotate(mask, rng.uniform(-config.rotation, config.rotation)))
    gaps = [rng.randint(*config.spacing) for _ in glyphs[1:]]
    total = sum(g.shape[1] for g in glyphs) + sum(gaps)
    margin = 6
    # Characters that would run off the canvas are squeezed together instead.
    squeeze = min(1.0, (width - 2 * margin) / total)
    free = max(0, width - 2 * margin - total)
    cursor = float(margin + rng.randint(0, free))
    for glyph, gap in zip(glyphs, gaps + [0], strict=True):
        y = rng.randint(0, max(0, height - glyph.shape[0]))
        centred = (height - glyph.shape[0]) // 2
        y = (y + centred * 2) // 3
        _paste(canvas, glyph, round(cursor), y, _colour(rng, config.text))
        cursor += (glyph.shape[1] + gap) * squeeze


def _draw_lines(rng: random.Random, config: GenerateConfig, image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for _ in range(rng.randint(*config.lines)):
        start = (rng.randint(0, width // 3), rng.randint(0, height - 1))
        bend = (rng.randint(0, width - 1), rng.randint(-height // 2, height * 3 // 2))
        end = (rng.randint(width * 2 // 3, width - 1), rng.randint(0, height - 1))
        points = []
        for step in range(25):
            t = step / 24
            points.append(
                tuple(
                    round((1 - t) ** 2 * a + 2 * (1 - t) * t * b + t**2 * c)
                    for a, b, c in zip(start, bend, end, strict=True)
                )
            )
        draw.line(
            points, fill=_colour(rng, config.line_colour), width=rng.randint(*config.line_width)
        )


def _add_dots(rng: random.Random, config: GenerateConfig, pixels: np.ndarray) -> None:
    height, width = pixels.shape[:2]
    for _ in range(round(rng.uniform(*config.dots) * width * height)):
        x, y = rng.randrange(width), rng.randrange(height)
        pixels[y, x] = _colour(rng, config.line_colour)


def render(
    config: GenerateConfig, split: str, index: int, fonts: list[str] | None = None
) -> tuple[Image.Image, str]:
    """Each sample has its own random stream, so order and worker count do not matter."""
    rng = random.Random(f"{config.seed}:{split}:{index}")
    fonts = fonts or (config.unseen_fonts if split == "test_unseen_font" else config.fonts)
    label = _label(rng, config)
    width, height = config.canvas.width, config.canvas.height
    canvas = effects.gradient(
        width,
        height,
        _colour(rng, config.background),
        _colour(rng, config.background),
        rng.uniform(0, 2 * math.pi),
    )
    _draw_text(rng, config, canvas, label, fonts)
    canvas = effects.sine_warp(
        canvas,
        rng.uniform(*config.warp.amplitude),
        rng.uniform(*config.warp.period),
        rng.uniform(0, 2 * math.pi),
        rng.uniform(*config.warp.amplitude),
        rng.uniform(*config.warp.period),
        rng.uniform(0, 2 * math.pi),
    )
    image = Image.fromarray(canvas, "RGB")
    _draw_lines(rng, config, image)
    pixels = np.array(image)
    _add_dots(rng, config, pixels)
    image = Image.fromarray(pixels, "RGB")
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(*config.blur))), label
