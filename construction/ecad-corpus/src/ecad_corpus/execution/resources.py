"""Declarative resources and portable preflight checks.

The probe interface intentionally reports resources supplied by an executor. Core code
neither imports a scheduler nor assumes that a particular GPU discovery tool exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class IOIntensity(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


@dataclass(frozen=True)
class ResourceRequirements:
    """Stage requirements, separate from canonical plan/output identity."""

    cpu_cores: int = 1
    memory_mib: int | None = None
    gpu_count: int = 0
    gpu_kind: str | None = None
    min_gpu_capability: tuple[int, int] | None = None
    io_intensity: IOIntensity = IOIntensity.MODERATE
    timeout_seconds: int | None = None

    def __post_init__(self) -> None:
        if self.cpu_cores < 1:
            raise ValueError("cpu_cores must be at least one")
        if self.memory_mib is not None and self.memory_mib < 1:
            raise ValueError("memory_mib must be positive when specified")
        if self.gpu_count < 0:
            raise ValueError("gpu_count cannot be negative")
        if self.gpu_kind is not None and not self.gpu_kind:
            raise ValueError("gpu_kind must be non-empty when specified")
        if (
            self.gpu_kind is not None or self.min_gpu_capability is not None
        ) and not self.gpu_count:
            raise ValueError("GPU kind/capability requires gpu_count greater than zero")
        if self.min_gpu_capability is not None:
            major, minor = self.min_gpu_capability
            if major < 0 or minor < 0:
                raise ValueError("GPU capability values cannot be negative")
        if self.timeout_seconds is not None and self.timeout_seconds < 1:
            raise ValueError("timeout_seconds must be positive when specified")

    def to_dict(self) -> dict[str, object]:
        """Manifest-ready declaration; it remains outside canonical output identity."""

        return {
            "cpu_cores": self.cpu_cores,
            "memory_mib": self.memory_mib,
            "gpu_count": self.gpu_count,
            "gpu_kind": self.gpu_kind,
            "min_gpu_capability": list(self.min_gpu_capability)
            if self.min_gpu_capability
            else None,
            "io_intensity": self.io_intensity.value,
            "timeout_seconds": self.timeout_seconds,
        }


@dataclass(frozen=True)
class GPUDevice:
    """A device observation. ``name`` is provenance only, never an identity input."""

    kind: str
    capability: tuple[int, int] | None = None
    name: str | None = None
    index: int | None = None


@dataclass(frozen=True)
class AvailableResources:
    cpu_cores: int
    memory_mib: int | None = None
    gpu_devices: tuple[GPUDevice, ...] = ()

    def __post_init__(self) -> None:
        if self.cpu_cores < 0:
            raise ValueError("available cpu_cores cannot be negative")
        if self.memory_mib is not None and self.memory_mib < 0:
            raise ValueError("available memory_mib cannot be negative")


class ResourceProbe(Protocol):
    """Portable executor hook used to supply currently allocatable resources."""

    def inspect(self) -> AvailableResources: ...


@dataclass(frozen=True)
class StaticResourceProbe:
    """A deterministic probe useful for external executors and tests."""

    available: AvailableResources

    def inspect(self) -> AvailableResources:
        return self.available


@dataclass(frozen=True)
class LocalResourceProbe:
    """Minimal local probe; GPU devices must be supplied by a local integration.

    This intentionally does not shell out to vendor tooling. A GPU-native stage fails
    clearly unless its executor exposes compatible devices through this interface.
    """

    gpu_devices: tuple[GPUDevice, ...] = ()

    def inspect(self) -> AvailableResources:
        return AvailableResources(
            cpu_cores=os.cpu_count() or 1,
            memory_mib=_local_memory_mib(),
            gpu_devices=self.gpu_devices,
        )


@dataclass(frozen=True)
class PreflightReport:
    requirements: ResourceRequirements
    available: AvailableResources
    compatible_gpus: tuple[GPUDevice, ...]
    issues: tuple[str, ...]

    @property
    def satisfied(self) -> bool:
        return not self.issues


class ResourcePreflightError(RuntimeError):
    """Actionable failure raised when an executor cannot meet a stage contract."""

    def __init__(self, report: PreflightReport):
        self.report = report
        super().__init__("resource preflight failed: " + "; ".join(report.issues))


def preflight(
    requirements: ResourceRequirements, available: AvailableResources | ResourceProbe
) -> PreflightReport:
    """Evaluate requirements without changing the plan or selecting a fallback."""

    observed = available.inspect() if hasattr(available, "inspect") else available
    if not isinstance(observed, AvailableResources):
        raise TypeError("resource probe must return AvailableResources")

    issues: list[str] = []
    if observed.cpu_cores < requirements.cpu_cores:
        issues.append(
            f"requires {requirements.cpu_cores} CPU cores, but executor exposes {observed.cpu_cores}"
        )
    if requirements.memory_mib is not None:
        if observed.memory_mib is None:
            issues.append(f"requires {requirements.memory_mib} MiB memory, but memory is unknown")
        elif observed.memory_mib < requirements.memory_mib:
            issues.append(
                f"requires {requirements.memory_mib} MiB memory, but executor exposes "
                f"{observed.memory_mib} MiB"
            )

    compatible_gpus = tuple(
        gpu for gpu in observed.gpu_devices if _gpu_is_compatible(gpu, requirements)
    )
    if requirements.gpu_count and len(compatible_gpus) < requirements.gpu_count:
        gpu_description = requirements.gpu_kind or "GPU"
        if requirements.min_gpu_capability is not None:
            gpu_description += f" capability >= {requirements.min_gpu_capability[0]}.{requirements.min_gpu_capability[1]}"
        issues.append(
            f"requires {requirements.gpu_count} compatible {gpu_description}(s), but executor exposes "
            f"{len(compatible_gpus)}"
        )

    return PreflightReport(
        requirements=requirements,
        available=observed,
        compatible_gpus=compatible_gpus,
        issues=tuple(issues),
    )


def ensure_preflight(
    requirements: ResourceRequirements, available: AvailableResources | ResourceProbe
) -> PreflightReport:
    """Return a passing report or fail before a stage begins work."""

    report = preflight(requirements, available)
    if not report.satisfied:
        raise ResourcePreflightError(report)
    return report


def _gpu_is_compatible(gpu: GPUDevice, requirements: ResourceRequirements) -> bool:
    if (
        requirements.gpu_kind is not None
        and gpu.kind.casefold() != requirements.gpu_kind.casefold()
    ):
        return False
    if requirements.min_gpu_capability is not None:
        if gpu.capability is None or gpu.capability < requirements.min_gpu_capability:
            return False
    return True


def _local_memory_mib() -> int | None:
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) // (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        return None
