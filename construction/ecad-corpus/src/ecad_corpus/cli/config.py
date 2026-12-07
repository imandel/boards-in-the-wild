"""Load and validate the portable project configuration.

Validation is deliberately structural: it reads only the supplied TOML file and does not
probe, create, or modify any configured path. Executors and tools are named in config so
core code does not need cluster-specific defaults.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

CONFIG_VERSION = 1
_REQUIRED_ROOTS = ("data", "artifacts", "runs", "releases", "archive", "tmp")

EXAMPLE_CONFIG = """\
config_version = 1

[roots]
data = "./data"
artifacts = "./data/artifacts"
runs = "./data/runs"
releases = "./data/releases"
archive = "./data/archive"
tmp = "./data/tmp"

[[source_roots]]
id = "example-source"
path = "./source-data"

[catalog]
batch_size = 1000
# Optional: groups one or more top-level catalog scopes per numeric execution shard.
# execution_shard_count = 1

[execution]
executor = "local"
concurrency = 1
gpu_visibility = "auto"

[tools]
kicad_cli = "kicad-cli"
"""


class ConfigError(ValueError):
    """Raised when a project configuration fails structural validation."""


def load_config(path: Path) -> dict[str, Any]:
    """Read a TOML configuration without inspecting any paths named in it."""

    try:
        with path.open("rb") as config_file:
            config = tomllib.load(config_file)
    except OSError as exc:
        raise ConfigError(f"cannot read configuration {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc

    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate the portable root, executor, and tool configuration contract."""

    version = config.get("config_version")
    if type(version) is not int or version != CONFIG_VERSION:
        raise ConfigError(f"config_version must be integer {CONFIG_VERSION}")

    roots = _require_table(config, "roots")
    for name in _REQUIRED_ROOTS:
        _require_nonempty_string(roots, name, f"roots.{name}")

    catalog = config.get("catalog")
    if catalog is not None:
        if not isinstance(catalog, Mapping):
            raise ConfigError("catalog must be a table")
        batch_size = catalog.get("batch_size")
        if type(batch_size) is not int or batch_size < 1:
            raise ConfigError("catalog.batch_size must be a positive integer")
        execution_shard_count = catalog.get("execution_shard_count")
        if execution_shard_count is not None and (
            type(execution_shard_count) is not int or execution_shard_count < 1
        ):
            raise ConfigError("catalog.execution_shard_count must be a positive integer")

    source_roots = config.get("source_roots")
    if not isinstance(source_roots, list) or not source_roots:
        raise ConfigError("source_roots must be a non-empty array of tables")
    source_ids: set[str] = set()
    for index, source_root in enumerate(source_roots):
        if not isinstance(source_root, Mapping):
            raise ConfigError(f"source_roots[{index}] must be a table")
        source_id = _require_nonempty_string(source_root, "id", f"source_roots[{index}].id")
        if source_id in source_ids:
            raise ConfigError(f"source_roots contains duplicate id {source_id!r}")
        source_ids.add(source_id)
        _require_nonempty_string(source_root, "path", f"source_roots[{index}].path")

    execution = _require_table(config, "execution")
    _require_nonempty_string(execution, "executor", "execution.executor")
    concurrency = execution.get("concurrency")
    if type(concurrency) is not int or concurrency < 1:
        raise ConfigError("execution.concurrency must be a positive integer")
    gpu_visibility = execution.get("gpu_visibility")
    if gpu_visibility is not None and not _string_or_string_array(gpu_visibility):
        raise ConfigError("execution.gpu_visibility must be a string or array of strings")

    tools = _require_table(config, "tools")
    if not tools:
        raise ConfigError("tools must name at least one executable or tool selector")
    for name, value in tools.items():
        if not isinstance(name, str) or not name:
            raise ConfigError("tools keys must be non-empty strings")
        if not isinstance(value, str) or not value:
            raise ConfigError(f"tools.{name} must be a non-empty command or path")


def _require_table(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping):
        raise ConfigError(f"{name} must be a table")
    return value


def _require_nonempty_string(table: Mapping[str, Any], name: str, qualified_name: str) -> str:
    value = table.get(name)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{qualified_name} must be a non-empty string")
    return value


def _string_or_string_array(value: Any) -> bool:
    return isinstance(value, str) or (
        isinstance(value, list) and all(isinstance(item, str) and item for item in value)
    )
