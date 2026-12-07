from __future__ import annotations

from pathlib import Path

ACTIVE_ROOTS = ("src", "experiments", "demos", "workflows")
RUNNABLE_SUFFIXES = {".py", ".sh", ".sub", ".js", ".mjs", ".ts"}
SKIP_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    "dist",
    "node_modules",
    "outputs",
    "vendor",
}
FORBIDDEN = (
    "/data/" + "bombolini",
    "/data/" + "hw",
    "/home/" + "im334",
    "ecad-corpus-" + "worktrees",
    "/opt/" + "tools",
    "/data/cache/" + "ilan_cache",
    "/scratch/" + "im334",
)


def test_runnable_code_has_no_checkout_or_cluster_root_dependencies() -> None:
    repository = Path(__file__).resolve().parents[1]
    failures: list[str] = []
    for root_name in ACTIVE_ROOTS:
        root = repository / root_name
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in RUNNABLE_SUFFIXES:
                continue
            if any(part in SKIP_PARTS for part in path.relative_to(repository).parts):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            matches = [value for value in FORBIDDEN if value in text]
            if matches:
                failures.append(
                    f"{path.relative_to(repository)} contains runtime-specific path(s): "
                    + ", ".join(matches)
                )
    assert not failures, "\n" + "\n".join(failures)
