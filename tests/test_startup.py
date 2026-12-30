import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_generate_and_validate_start_without_loading_torch(tmp_path):
    code = """
import sys
from captcha_reader.cli import main

config, out = sys.argv[1:]
assert main(["generate", "--config", config, "--out", out, "--workers", "1"]) == 0
assert main(["validate", out]) == 0
assert "torch" not in sys.modules
"""
    config = ROOT / "configs/generate/smoke.yaml"
    command = [sys.executable, "-c", code, str(config), str(tmp_path / "data")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
