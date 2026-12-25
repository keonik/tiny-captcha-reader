"""A run folder: the settings and dataset it used, and its checkpoints."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml

from captcha_reader.config import build, load_yaml
from captcha_reader.data.contract import DatasetSpec
from captcha_reader.model.crnn import Reader
from captcha_reader.train.config import TrainConfig


@dataclass
class Run:
    config: TrainConfig
    spec: DatasetSpec


def new_model(config: TrainConfig, spec: DatasetSpec) -> Reader:
    return Reader(len(spec.alphabet) + 1, config.input_size[0], config.width_mult, config.hidden)


def save_run(out: Path, run: Run) -> None:
    for name, value in (("config.yaml", run.config), ("dataset.yaml", run.spec)):
        data = asdict(value)
        if name == "config.yaml":
            data["input_size"] = list(data["input_size"])
        (out / name).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def load_run(folder: Path) -> Run:
    folder = Path(folder)
    config, spec = (
        build(cls, load_yaml(folder / name), str(folder / name))
        for name, cls in (("config.yaml", TrainConfig), ("dataset.yaml", DatasetSpec))
    )
    return Run(config, spec)


def load_model(folder: Path, which: str = "best") -> tuple[Reader, Run]:
    run = load_run(folder)
    model = new_model(run.config, run.spec)
    state = torch.load(Path(folder) / f"{which}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval(), run
