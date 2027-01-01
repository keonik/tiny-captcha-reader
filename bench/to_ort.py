import sys
from pathlib import Path

import onnxruntime as ort


def convert_without_layout_operators(folder: Path) -> None:
    for name in ("model", "model-int8"):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        options.optimized_model_filepath = str(folder / f"{name}.ort")
        options.add_session_config_entry("session.save_model_format", "ORT")
        ort.InferenceSession(
            str(folder / f"{name}.onnx"), options, providers=["CPUExecutionProvider"]
        )


if __name__ == "__main__":
    convert_without_layout_operators(Path(sys.argv[1]))
