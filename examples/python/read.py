"""Read captchas with an exported model, without PyTorch.

uv run python examples/python/read.py runs/demo/model image.png [more.png ...]
"""

import sys

from captcha_reader.infer import Reader


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    reader = Reader(sys.argv[1])
    for path in sys.argv[2:]:
        result = reader.read(path)
        print(f"{path}\t{result.text}\t{result.confidence:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
