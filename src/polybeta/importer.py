"""``poly import <项目> <zip 或目录>``: bring a project's code in, unchanged.

The files go to ``projects/<项目>/`` byte for byte. Left out, and listed: keys
(``.env``, the operator's ``config.yaml``), databases, reports, logs, caches and the
``data/`` directory, except what the registry's ``keep`` names. Nothing is written when
the package has a key in it, an unsafe path, or not the code it should. The package's
code is not run.
"""

from __future__ import annotations

import fnmatch
import hashlib
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Mapping, TextIO

from . import integrity, secretscan
from .registry import Project

_SKIP_DIRS = frozenset(
    {"__pycache__", ".git", ".venv", "venv", ".pytest_cache", ".ruff_cache", ".idea", "__MACOSX"}
)
_SKIP_TOP = frozenset({"data", "reports", "logs", "build", "dist"})
_SKIP_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".sqlite-wal", ".sqlite-shm", ".log", ".pyc")
_MAX_BYTES = 1_000_000_000


class ImportRefused(Exception):
    """The package cannot be brought in; the message says why."""


def unpack(package: Path, target: Path) -> None:
    """Unpack ``package`` into the empty directory ``target``."""
    with zipfile.ZipFile(package) as archive:
        entries = archive.infolist()
        if sum(e.file_size for e in entries) > _MAX_BYTES:
            raise ImportRefused("压缩包解开后超过 1 GB")
        for entry in entries:
            name = entry.filename.replace("\\", "/")
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or ":" in "".join(path.parts[:1]):
                raise ImportRefused(f"压缩包里有越界的路径：{name}")
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ImportRefused(f"压缩包里有符号链接：{name}")
        archive.extractall(target)


def project_root(base: Path, project: Project) -> Path:
    """The directory of ``base`` that holds the project: itself, or one up to two levels
    down (a package may keep notes and ledgers beside the code). The shallowest wins."""
    level = [base]
    for _ in range(3):
        for candidate in level:
            if (candidate / project.marker).exists():
                return candidate
        level = sorted(p for d in level for p in d.iterdir() if p.is_dir() and not p.is_symlink())
    raise ImportRefused(f"没找到 {project.marker}，这不像是 {project.key} 的代码包")


def wanted(relative: PurePosixPath, project: Project) -> bool:
    parts, name = relative.parts, relative.name
    path = relative.as_posix()
    # The repository has one .gitignore; a project's own "data/" would hide its source.
    if name == ".gitignore" or any(fnmatch.fnmatchcase(path, k) for k in project.leave):
        return False
    if _SKIP_DIRS & set(parts) or any(p.endswith(".egg-info") for p in parts):
        return False
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return False
    if name.endswith(_SKIP_SUFFIXES) or parts == ("config.yaml",):
        return False
    if parts[0] in _SKIP_TOP:
        return any(fnmatch.fnmatchcase(path, k) for k in project.keep)
    return True


def bring_in(
    project: Project, package: Path, *, out: TextIO, known: Mapping[str, str] | None = None
) -> int:
    """Copy the package's code into the project's directory; returns how many files."""
    if project.present:
        raise ImportRefused(
            f"projects/{project.key}/ 里已经有代码。要换成新版，先用 git rm -r 删掉旧的，再运行一次"
        )
    with tempfile.TemporaryDirectory() as temporary:
        if package.is_dir():
            base, source = package, package.name
        else:
            base = Path(temporary)
            try:
                unpack(package, base)
            except zipfile.BadZipFile as error:
                raise ImportRefused(f"打不开这个压缩包：{package.name}") from error
            digest = hashlib.sha256(package.read_bytes()).hexdigest()
            source = f"{package.name}（sha256 {digest}）"
        root = project_root(base, project)
        files = [p for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()]
        chosen = [
            p for p in files if wanted(PurePosixPath(p.relative_to(root).as_posix()), project)
        ]
        findings = secretscan.scan_files(root, chosen, known)
        if findings:
            lines = "\n".join(f"  {f.path} 第 {f.line} 行：{f.kind}" for f in findings)
            raise ImportRefused(f"代码包里有像 key 的内容，什么都没写：\n{lines}")
        for path in chosen:
            target = project.path / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        taken = set(chosen)
        left = [p.relative_to(root).as_posix() for p in files if p not in taken]
        left += [
            f"（代码目录之外）{p.relative_to(base).as_posix()}"
            for p in sorted(base.rglob("*"))
            if p.is_file() and not p.is_relative_to(root)
        ]
    integrity.write_manifest(project, source)
    print(f"{project.key}：放进了 {len(chosen)} 个文件，没带进来 {len(left)} 个", file=out)
    for name in left[:40]:
        print(f"  没带：{name}", file=out)
    if len(left) > 40:
        print(f"  ……还有 {len(left) - 40} 个", file=out)
    return len(chosen)
