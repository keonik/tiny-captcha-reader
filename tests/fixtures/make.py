"""Rewrite the golden fixtures from the generator: uv run python tests/fixtures/make.py"""

from pathlib import Path

from captcha_reader.generate.config import load_generate_config
from captcha_reader.generate.render import render

HERE = Path(__file__).parent

config = load_generate_config(HERE.parents[1] / "configs/generate/demo.yaml")
for index, (name, mode) in enumerate(
    (("rgb", "RGB"), ("rgba", "RGBA"), ("gray", "L"), ("gray-alpha", "LA"), ("native", "RGB"))
):
    image, _ = render(config, "test", index)
    if name == "native":  # already at the model's input size
        image = image.resize((192, 64))
    image.convert(mode).save(HERE / f"{name}.png")
