"""Read images with an exported model. Needs onnxruntime and NumPy, not PyTorch."""

import json
from pathlib import Path

import numpy as np

from captcha_reader.data.preprocess import VERSION, load_pixels, normalise
from captcha_reader.model.ctc import Read, decode


class Reader:
    def __init__(self, folder: Path, threads: int = 1):
        import onnxruntime as ort

        folder = Path(folder)
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        if meta["preprocessing"] != VERSION:
            raise ValueError(
                f"model needs preprocessing version {meta['preprocessing']}, this is {VERSION}"
            )
        self.alphabet: str = meta["alphabet"]
        self.size = (meta["input"]["height"], meta["input"]["width"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def tensor(self, path: Path) -> np.ndarray:
        return normalise(load_pixels(path, *self.size)[None])

    def read(self, path: Path) -> Read:
        logits = self.session.run(None, {"image": self.tensor(path)})[0]
        return decode(logits, self.alphabet)[0]
