"""Whether a project's code and settings are still what was brought in.

Several projects run registered forward tests: some count a sample only while the code
that made it is unchanged, byte for byte. ``manifests/<project>.json`` holds the SHA-256
of every code and settings file as it was brought in; ``poly verify`` compares, and so
do poly-beta's own tests, so that an edit, a formatter or a line-ending conversion
cannot go unseen. After a change that was meant, ``poly verify <project> --update``
writes the manifest again, and the change shows in the same commit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .registry import ROOT, Project

MANIFESTS = ROOT / "manifests"
#: Code and settings. Documents and tests may be edited freely.
SUFFIXES = frozenset({".py", ".sh", ".yaml", ".yml", ".toml"})
#: Directories of a project that hold no code of its own, or none that a result rests on.
SKIP_TOP = frozenset({"data", "reports", "logs", "docs", "tests"})
SKIP_ANY = frozenset({"__pycache__", ".git", ".venv", "venv", ".pytest_cache", "build", "dist"})


@dataclass(frozen=True)
class Difference:
    changed: tuple[str, ...]
    missing: tuple[str, ...]
    added: tuple[str, ...]

    def __bool__(self) -> bool:
        return bool(self.changed or self.missing or self.added)


def _covered(relative: Path) -> bool:
    parts = relative.parts
    if relative.suffix not in SUFFIXES or parts[0] in SKIP_TOP or SKIP_ANY & set(parts):
        return False
    # The operator's own settings, which may hold keys and never enter the repository.
    return parts != ("config.yaml",)


def fingerprints(root: Path) -> dict[str, str]:
    """SHA-256 of each code and settings file under ``root``, by its path."""
    found: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if _covered(relative) and path.is_file():
            found[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def manifest_path(project: Project) -> Path:
    return MANIFESTS / f"{project.key}.json"


def read_manifest(project: Project) -> dict[str, str] | None:
    try:
        return json.loads(manifest_path(project).read_text(encoding="utf-8"))["files"]
    except FileNotFoundError:
        return None


def write_manifest(project: Project, source: str | None = None) -> int:
    """Record the project as it stands; returns how many files."""
    files = fingerprints(project.path)
    path = manifest_path(project)
    path.parent.mkdir(exist_ok=True)
    record = {"source": source or project.source, "files": files}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(files)


def compare(project: Project) -> Difference | None:
    """What differs from the manifest; None without one."""
    recorded = read_manifest(project)
    if recorded is None:
        return None
    now = fingerprints(project.path)
    return Difference(
        changed=tuple(f for f in recorded if f in now and now[f] != recorded[f]),
        missing=tuple(f for f in recorded if f not in now),
        added=tuple(f for f in now if f not in recorded),
    )
