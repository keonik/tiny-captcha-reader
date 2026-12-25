"""Train on `train`, pick the best epoch on `val`. The test split is never scored here."""

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from captcha_reader.data.contract import DatasetError, load_spec
from captcha_reader.data.preprocess import normalise
from captcha_reader.data.validate import validate
from captcha_reader.model.crnn import count_parameters
from captcha_reader.model.ctc import Read, decode, encode
from captcha_reader.train.augment import make_batch
from captcha_reader.train.checkpoint import Run, load_run, new_model, save_run
from captcha_reader.train.config import TrainConfig
from captcha_reader.train.data import load_split
from captcha_reader.train.device import pick_device


def predict(model, pixels: np.ndarray, alphabet: str, device, batch: int = 256) -> list[Read]:
    model.eval()
    reads = []
    with torch.no_grad():
        for i in range(0, len(pixels), batch):
            x = torch.from_numpy(normalise(pixels[i : i + batch])).to(device)
            reads += decode(model(x).cpu().numpy(), alphabet)
    return reads


def exact_match(reads: list[Read], labels: list[str]) -> float:
    return sum(r.text == label for r, label in zip(reads, labels, strict=True)) / len(labels)


def train(
    config: TrainConfig,
    data: Path,
    out: Path,
    resume: bool = False,
    log: Callable[[str], None] = print,
    stop_after: int | None = None,
) -> dict:
    out = Path(out)
    if not resume and (out / "last.pt").exists():
        raise DatasetError(f"{out} already holds a run; pass --resume or choose a new folder")
    started = time.time()
    report = validate(data, config.input_size)
    if not report.ok:
        raise DatasetError("\n".join(report.errors))
    for warning in report.warnings:
        log(f"warning: {warning}")
    spec = load_spec(data)
    if resume:
        previous = load_run(out)
        if previous.spec != spec or previous.config != config:
            raise DatasetError("--resume needs the same config and dataset.yaml as the run")
    out.mkdir(parents=True, exist_ok=True)
    save_run(out, Run(config, spec))

    pixels, labels, _ = load_split(data, "train", spec, config.input_size, config.workers)
    val_pixels, val_labels, _ = load_split(data, "val", spec, config.input_size, config.workers)
    device = pick_device(config.device)
    torch.manual_seed(config.seed)
    model = new_model(config, spec).to(device)
    batch = min(config.batch, len(pixels))
    steps = len(pixels) // batch
    total = steps * config.epochs
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=config.lr, total_steps=total, pct_start=config.warmup
    )
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    encoded = [encode(label, spec.alphabet) for label in labels]
    first, best = 0, -1.0
    if resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        first, best = state["epoch"], state["best"]
    log(
        f"device {device.type}, {len(pixels)} train, {len(val_pixels)} val, "
        f"{count_parameters(model)} parameters, loaded in {time.time() - started:.0f}s"
    )

    training_started = time.time()
    val_exact = None
    for epoch in range(first, config.epochs):
        if stop_after is not None and epoch >= stop_after:
            break
        model.train()
        rng = np.random.default_rng((config.seed, epoch))
        torch.manual_seed(config.seed * 100_003 + epoch)
        order = rng.permutation(len(pixels))
        loss_sum = 0.0
        for step in range(steps):
            index = order[step * batch : (step + 1) * batch]
            x = make_batch(pixels[index], config.augment, device, rng)
            # CTC loss runs on the CPU: it is missing or unreliable on some accelerators.
            logits = model(x).float().cpu().log_softmax(-1).permute(1, 0, 2)
            targets = torch.tensor([k for i in index for k in encoded[i]], dtype=torch.long)
            lengths = torch.tensor([len(encoded[i]) for i in index], dtype=torch.long)
            frames = torch.full((len(index),), logits.shape[0], dtype=torch.long)
            loss = ctc(logits, targets, frames, lengths)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimiser.step()
            schedule.step()
            loss_sum += float(loss.detach())
        val_exact = exact_match(predict(model, val_pixels, spec.alphabet, device), val_labels)
        improved = val_exact > best
        best = max(best, val_exact)
        state = {
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "schedule": schedule.state_dict(),
            "epoch": epoch + 1,
            "best": best,
        }
        torch.save(state, out / "last.pt")
        if improved:
            torch.save({"model": state["model"], "epoch": epoch + 1}, out / "best.pt")
        line = (
            f"epoch {epoch + 1}/{config.epochs} loss {loss_sum / steps:.4f} "
            f"val_exact {val_exact:.3f} elapsed {time.time() - training_started:.0f}s"
        )
        log(line)
        with open(out / "log.txt", "a", encoding="utf-8") as file:
            file.write(line + "\n")

    summary = {
        "device": device.type,
        "parameters": count_parameters(model),
        "train_images": len(pixels),
        "epochs": config.epochs,
        "best_val_exact": best,
        "last_val_exact": val_exact,
        "load_seconds": round(training_started - started, 1),
        "train_seconds": round(time.time() - training_started, 1),
        "data_sha256": report.hashes,
    }
    (out / "train.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
