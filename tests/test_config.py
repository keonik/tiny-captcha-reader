from dataclasses import dataclass, field

import pytest

from captcha_reader.config import ConfigError, build, load_config


@dataclass
class Inner:
    size: tuple[int, int]
    rate: float = 0.5


@dataclass
class Outer:
    name: str
    inner: Inner
    tags: list[str] = field(default_factory=list)
    limit: int | None = None


def test_builds_nested_dataclasses():
    value = {"name": "a", "inner": {"size": [1, 2], "rate": 1}, "tags": ["x"]}
    assert build(Outer, value, "cfg") == Outer("a", Inner((1, 2), 1.0), ["x"], None)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"name": "a", "inner": {"size": [1, 2], "colour": 1}}, "cfg.inner: unknown key"),
        ({"inner": {"size": [1, 2]}}, "missing key(s): name"),
        ({"name": "a", "inner": {"size": [1]}}, "expected 2 values"),
        ({"name": 3, "inner": {"size": [1, 2]}}, "expected str"),
        ({"name": "a", "inner": {"size": [True, 2]}}, "expected int"),
        ([], "expected a mapping"),
    ],
)
def test_rejects_bad_values(value, message):
    with pytest.raises(ConfigError) as error:
        build(Outer, value, "cfg")
    assert message in str(error.value)


def test_bad_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("a: [")
    with pytest.raises(ConfigError, match="cannot read YAML"):
        load_config(Outer, path)
