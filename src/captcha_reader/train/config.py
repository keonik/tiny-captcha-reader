"""Typed settings for training."""

from dataclasses import dataclass, field
from pathlib import Path

from captcha_reader.config import ConfigError, load_config


@dataclass(frozen=True)
class Augment:
    affine: bool = True
    brightness: bool = True
    noise: bool = True
    channel_swap: bool = False
    lines: bool = False


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    input_size: tuple[int, int] = (64, 192)  # height, width
    width_mult: float = 1.0
    hidden: int = 128
    batch: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-2
    warmup: float = 0.15  # fraction of steps spent raising the learning rate
    grad_clip: float = 5.0
    seed: int = 0
    device: str = "auto"  # auto, cpu, mps or cuda
    workers: int = 4  # processes that decode images
    augment: Augment = field(default_factory=Augment)


def load_train_config(path: Path) -> TrainConfig:
    config = load_config(TrainConfig, path)
    height, width = config.input_size
    for ok, message in (
        (height >= 16 and height % 16 == 0, "input height must be a multiple of 16"),
        (width >= 4 and width % 4 == 0, "input width must be a multiple of 4"),
        (config.epochs >= 1 and config.batch >= 1, "epochs and batch must be at least 1"),
        (config.lr > 0 and config.grad_clip > 0, "lr and grad_clip must be above zero"),
        (0 < config.warmup < 1, "warmup must be between 0 and 1"),
        (config.width_mult > 0 and config.hidden >= 1, "width_mult and hidden must be positive"),
        (config.device in ("auto", "cpu", "mps", "cuda"), "device: auto, cpu, mps or cuda"),
    ):
        if not ok:
            raise ConfigError(f"{path}: {message}")
    return config
