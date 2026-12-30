import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_linux_check_without_a_docker_context_starts_no_container(tmp_path):
    called = tmp_path / "called"
    docker = tmp_path / "docker"
    docker.write_text(f'#!/bin/sh\ntouch "{called}"\n')
    docker.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "DOCKER_CONTEXT"}
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    command = [str(ROOT / "scripts/check.sh"), "--linux"]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "set DOCKER_CONTEXT" in result.stderr
    assert not called.exists()
