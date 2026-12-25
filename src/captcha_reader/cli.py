"""The `captcha-reader` command."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from captcha_reader.config import ConfigError
from captcha_reader.data.contract import OPTIONAL_SPLITS, DatasetError
from captcha_reader.data.images import ImageError
from captcha_reader.data.validate import INPUT_SIZE, validate
from captcha_reader.export.errors import ExportError
from captcha_reader.generate.config import load_generate_config
from captcha_reader.generate.dataset import GenerateError, generate


def _size(text: str) -> tuple[int, int]:
    try:
        height, width = (int(part) for part in text.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected HEIGHTxWIDTH, e.g. 64x192") from error
    return height, width


def _validate(args: argparse.Namespace) -> int:
    report = validate(args.data, args.input_size)
    print(report.format())
    return 0 if report.ok else 1


def _train(args: argparse.Namespace) -> int:
    # Imported here so that `generate` and `validate` start without loading torch.
    from captcha_reader.train.config import load_train_config
    from captcha_reader.train.loop import train

    config = load_train_config(args.config)
    if args.device:
        config = replace(config, device=args.device)
    summary = train(config, args.data, args.out, args.resume)
    print(f"best val exact {summary['best_val_exact']:.3f} in {summary['train_seconds']:.0f}s")
    return 0


def _eval(args: argparse.Namespace) -> int:
    from captcha_reader.eval.report import evaluate

    result = evaluate(args.run_dir, args.data, args.split, args.out, args.sheet, args.device)
    low, high = result["exact_ci95"]
    print(
        f"{result['split']}: exact {result['exact']:.1%} ({low:.1%} to {high:.1%}), "
        f"character error {result['character_error_rate']:.2%}, {result['n']} images"
    )
    return 0


def _bench(args: argparse.Namespace) -> int:
    from captcha_reader.eval.bench import bench

    print(json.dumps(bench(args.run_dir, args.data, args.threads), indent=1))
    return 0


def _export(args: argparse.Namespace) -> int:
    from captcha_reader.export.onnx import export_onnx

    meta = export_onnx(args.run_dir, args.out)
    print(f"{args.out}/model.onnx (max difference {meta['max_difference_from_torch']:.1e})")
    return 0


def _read(args: argparse.Namespace) -> int:
    from captcha_reader.infer import Reader

    reader = Reader(args.model)
    for path in args.images:
        result = reader.read(path)
        print(f"{path}\t{result.text}\t{result.confidence:.4f}")
    return 0


def _generate(args: argparse.Namespace) -> int:
    config = load_generate_config(args.config)
    if args.train_size is not None:
        config = replace(config, splits=replace(config.splits, train=args.train_size))
    counts = generate(config, args.out, args.workers)
    print("\n".join(f"{split}: {n} images" for split, n in counts.items()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="captcha-reader")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check a dataset folder against the contract")
    check.add_argument("data", type=Path)
    check.add_argument("--input-size", type=_size, default=INPUT_SIZE, metavar="HxW")
    check.set_defaults(run=_validate)
    make = commands.add_parser("generate", help="write a dataset of made-up captchas")
    make.add_argument("--config", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--train-size", type=int, help="override splits.train")
    make.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    make.set_defaults(run=_generate)
    fit = commands.add_parser("train", help="train a reader on a dataset folder")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    fit.set_defaults(run=_train)
    score = commands.add_parser("eval", help="score a run on a fixed split")
    score.add_argument("--run", dest="run_dir", type=Path, required=True)
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--split", default="test", choices=("val", "test", *OPTIONAL_SPLITS))
    score.add_argument("--out", type=Path, help="report folder, default the run folder")
    score.add_argument("--sheet", action="store_true", help="also write a sheet of misses")
    score.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    score.set_defaults(run=_eval)
    timing = commands.add_parser("bench", help="time decoding and inference on this machine")
    timing.add_argument("--run", dest="run_dir", type=Path, required=True)
    timing.add_argument("--data", type=Path, required=True)
    timing.add_argument("--threads", type=int, default=1)
    timing.set_defaults(run=_bench)
    export = commands.add_parser("export", help="export a run for inference")
    export.add_argument("format", choices=("onnx",))
    export.add_argument("--run", dest="run_dir", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.set_defaults(run=_export)
    read = commands.add_parser("read", help="read images with an exported model")
    read.add_argument("model", type=Path, help="folder with model.onnx and model.json")
    read.add_argument("images", type=Path, nargs="+")
    read.set_defaults(run=_read)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (ConfigError, DatasetError, GenerateError, ImageError, ExportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
