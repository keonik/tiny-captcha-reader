import json
import sys
from pathlib import Path

from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from captcha_reader.data.preprocess import load_pixels, normalise


class Images(CalibrationDataReader):
    def __init__(self, data: Path, count: int = 200):
        rows = (data / "train.jsonl").read_text().splitlines()[:count]
        self.paths = iter([data / json.loads(row)["image"] for row in rows])

    def get_next(self):
        path = next(self.paths, None)
        return None if path is None else {"image": normalise(load_pixels(path, 64, 192)[None])}


def main(models: Path, data: Path) -> None:
    prepared = models / "model-prepared.onnx"
    quant_pre_process(str(models / "model.onnx"), str(prepared))
    quantize_static(
        str(prepared),
        str(models / "model-static8.onnx"),
        Images(data),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    prepared.unlink()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
