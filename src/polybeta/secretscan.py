"""Look for keys in files before they enter the repository.

Reports the file, the line and the kind of thing found, never the value.
"""

from __future__ import annotations

import io
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Iterable, Iterator, Mapping, NamedTuple

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern))
    for name, pattern in (
        ("私钥文件", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        # A 64-digit hex number is also what a Polymarket condition or a checksum looks
        # like, so it counts only where the line calls it a key.
        ("钱包私钥", r"(?i)private[_-]?key[\"']?\s*[:=]\s*[\"']?(?:0x)?[0-9a-f]{64}\b"),
        ("智谱 key", r"\b[0-9a-f]{32}\.[A-Za-z0-9]{16}\b"),
        ("sk- 开头的 key", r"\bsk-[A-Za-z0-9_-]{20,}"),
        ("GitHub token", r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
        ("AWS key", r"\bAKIA[0-9A-Z]{16}\b"),
        ("Google key", r"\bAIza[0-9A-Za-z_-]{35}"),
        ("Groq key", r"\bgsk_[A-Za-z0-9]{30,}"),
        ("Slack token", r"\bxox[abps]-[A-Za-z0-9-]{20,}"),
        # The Odds API, football-data.org and API-Football keys are 32 hex digits.
        (
            "32 位 key",
            r"(?i)(?:key|token|secret)[a-z_]*[\"']?\s*[:=]\s*[\"']?[0-9a-f]{32}\b",
        ),
        # (italy's test of masking keys uses the made-up one named here)
        (
            "网址里的 key",
            r"(?i)[?&](?:api_?key|token|access_token)=(?!abcdef1234567890\b)[A-Za-z0-9_-]{16,}",
        ),
    )
)

#: Bigger files are data, not something a key is typed into; they are still searched
#: for the values of keys that are known (``known``).
_PATTERN_LIMIT = 5_000_000


class Finding(NamedTuple):
    path: str
    line: int
    kind: str


def scan_text(path: str, text: str) -> list[Finding]:
    found: list[Finding] = []
    for number, line in enumerate(text.splitlines(), 1):
        for kind, pattern in PATTERNS:
            if pattern.search(line):
                found.append(Finding(path, number, kind))
    return found


def _with_members(name: str, data: bytes, depth: int = 0) -> Iterator[tuple[str, bytes]]:
    """The file itself, then every file inside it when it is a zip or a tar."""
    yield name, data
    if depth >= 3:
        return
    if name.endswith(".zip") and zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                if not entry.is_dir():
                    yield from _with_members(
                        f"{name}!{entry.filename}", archive.read(entry), depth + 1
                    )
    elif name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            for member in archive:
                inside = archive.extractfile(member) if member.isfile() else None
                if inside is not None:
                    yield from _with_members(f"{name}!{member.name}", inside.read(), depth + 1)


def scan_files(
    root: Path, paths: Iterable[Path], known: Mapping[str, str] | None = None
) -> list[Finding]:
    """Findings in ``paths``. ``known`` maps a key's name to its value: a file that
    holds that very value is reported whatever it looks like. Archives are opened."""
    values = {n: v.encode() for n, v in (known or {}).items() if len(v) >= 12}
    found: list[Finding] = []
    for path in paths:
        whole = path.relative_to(root).as_posix()
        for name, data in _with_members(whole, path.read_bytes()):
            for key, value in values.items():
                at = data.find(value)
                if at >= 0:
                    found.append(Finding(name, data.count(b"\n", 0, at) + 1, f"{key} 的值"))
            if len(data) <= _PATTERN_LIMIT and b"\0" not in data[:8192]:
                found += scan_text(name, data.decode("utf-8", errors="replace"))
    return found
