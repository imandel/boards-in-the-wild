"""Explicitly versioned, auditable transforms for generated normalization artifacts."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

EAGLE_UNDEFINED_LAYER_TRANSFORM = "eagle-undefined-layer-to-dwgs-user/v1"
_SOURCE = b'(layer "UNDEFINED")'
_TARGET = b'(layer "Dwgs.User")'


@dataclass(frozen=True, slots=True)
class TransformResult:
    transform: str
    patch_count: int
    pre_sha256: str
    post_sha256: str
    changed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sanitize_eagle_undefined_layers(path: Path) -> TransformResult:
    """Map only exact invalid Eagle-import layer tokens to ``Dwgs.User`` atomically.

    The function acts only on generated ``.kicad_pcb`` artifacts. It records hashes on
    both sides even when no patch is needed, making the no-op case auditable.
    """

    if path.suffix.lower() != ".kicad_pcb" or not path.is_file():
        raise ValueError("Eagle layer sanitizer requires an existing .kicad_pcb artifact")
    before = path.read_bytes()
    patch_count = before.count(_SOURCE)
    after = before.replace(_SOURCE, _TARGET)
    if patch_count:
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(after)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return TransformResult(
        transform=EAGLE_UNDEFINED_LAYER_TRANSFORM,
        patch_count=patch_count,
        pre_sha256=_digest(before),
        post_sha256=_digest(after),
        changed=bool(patch_count),
    )
