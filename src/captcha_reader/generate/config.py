"""Typed settings for the generator."""

from dataclasses import dataclass, field, replace
from pathlib import Path

from captcha_reader.config import ConfigError, load_config
from captcha_reader.data.contract import Length

Range = tuple[float, float]
IntRange = tuple[int, int]


@dataclass(frozen=True)
class Canvas:
    width: int
    height: int


@dataclass(frozen=True)
class Warp:
    amplitude: Range  # pixels
    period: Range  # pixels


@dataclass(frozen=True)
class Splits:
    train: int
    val: int
    test: int
    test_unseen_font: int = 0


@dataclass(frozen=True)
class GenerateConfig:
    seed: int
    canvas: Canvas
    alphabet: str
    length: Length
    fonts: list[str]  # paths relative to the config file
    splits: Splits
    font_size: IntRange
    spacing: IntRange  # pixels between characters; negative overlaps them
    rotation: float  # largest rotation either way, degrees
    warp: Warp
    lines: IntRange
    line_width: IntRange
    dots: Range  # fraction of pixels
    blur: Range  # Gaussian radius
    background: IntRange  # each colour channel
    text: IntRange
    line_colour: IntRange
    length_weights: list[float] | None = None
    unseen_fonts: list[str] = field(default_factory=list)


def load_generate_config(path: Path) -> GenerateConfig:
    path = Path(path)
    config = load_config(GenerateConfig, path)
    base = path.resolve().parent
    config = replace(
        config,
        fonts=[str((base / f).resolve()) for f in config.fonts],
        unseen_fonts=[str((base / f).resolve()) for f in config.unseen_fonts],
    )
    _check(config, str(path))
    return config


def _check(config: GenerateConfig, where: str) -> None:
    def need(ok: bool, message: str) -> None:
        if not ok:
            raise ConfigError(f"{where}: {message}")

    need(config.canvas.width >= 16 and config.canvas.height >= 16, "canvas is too small")
    need(bool(config.alphabet), "alphabet is empty")
    need(len(set(config.alphabet)) == len(config.alphabet), "alphabet repeats a character")
    need(1 <= config.length.min <= config.length.max, "length needs 1 <= min <= max")
    weights = config.length_weights
    if weights is not None:
        lengths = config.length.max - config.length.min + 1
        need(len(weights) == lengths, f"length_weights needs {lengths} values")
        need(min(weights) >= 0 and sum(weights) > 0, "length_weights must be positive")
    need(bool(config.fonts), "fonts is empty")
    for font in config.fonts + config.unseen_fonts:
        need(Path(font).is_file(), f"font not found: {font}")
    need(
        config.splits.test_unseen_font == 0 or bool(config.unseen_fonts),
        "splits.test_unseen_font needs unseen_fonts",
    )
    need(
        all(v >= 0 for v in vars(config.splits).values()),
        "split sizes cannot be negative",
    )
    ranges = ("font_size", "spacing", "lines", "line_width", "dots", "blur")
    for name in (*ranges, "background", "text", "line_colour"):
        low, high = getattr(config, name)
        need(low <= high, f"{name}: the first value is above the second")
    for name in ("background", "text", "line_colour"):
        low, high = getattr(config, name)
        need(0 <= low and high <= 255, f"{name}: colours are 0..255")
    for name, (low, high) in (("amplitude", config.warp.amplitude), ("period", config.warp.period)):
        need(0 <= low <= high, f"warp.{name}: needs 0 <= low <= high")
    need(config.warp.period[0] > 0, "warp.period must be above zero")
