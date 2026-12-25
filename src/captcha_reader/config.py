"""Typed configuration loaded from YAML. Unknown and missing keys are errors."""

import dataclasses
import types
import typing
from pathlib import Path

import yaml


class ConfigError(ValueError):
    pass


def load_yaml(path: Path) -> object:
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ConfigError(f"{path}: cannot read YAML: {error}") from error


def load_config[T](cls: type[T], path: Path) -> T:
    return build(cls, load_yaml(path), str(path))


def build[T](cls: type[T], value: object, where: str) -> T:
    """Build `cls` (a dataclass, list, tuple, optional or scalar) from parsed YAML."""
    origin = typing.get_origin(cls)
    args = typing.get_args(cls)
    if dataclasses.is_dataclass(cls):
        return _build_dataclass(cls, value, where)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        inner = next(a for a in args if a is not type(None))
        return build(inner, value, where)
    if origin in (list, tuple):
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if origin is list or args[-1] is Ellipsis:
            items = [build(args[0], v, f"{where}[{i}]") for i, v in enumerate(value)]
        else:
            if len(value) != len(args):
                raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
            items = [
                build(a, v, f"{where}[{i}]")
                for i, (a, v) in enumerate(zip(args, value, strict=True))
            ]
        return origin(items)
    if cls is float and type(value) is int:
        return float(value)
    if type(value) is not cls:
        raise ConfigError(f"{where}: expected {cls.__name__}, got {value!r}")
    return value


def _build_dataclass(cls, value: object, where: str):
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping, got {value!r}")
    hints = typing.get_type_hints(cls)
    fields = dataclasses.fields(cls)
    unknown = sorted(str(k) for k in set(value) - {f.name for f in fields})
    if unknown:
        raise ConfigError(f"{where}: unknown key(s): {', '.join(unknown)}")
    missing = [
        f.name
        for f in fields
        if f.name not in value
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    ]
    if missing:
        raise ConfigError(f"{where}: missing key(s): {', '.join(missing)}")
    kwargs = {k: build(hints[k], v, f"{where}.{k}") for k, v in value.items()}
    return cls(**kwargs)
