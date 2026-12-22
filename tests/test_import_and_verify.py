"""Bringing a project in, the key scan, and the check that its code has not changed."""

from __future__ import annotations

import io
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

from polybeta import cli, importer, integrity, registry, secretscan
from polybeta.registry import PROJECTS, ROOT

# Made up here, and put together so that the scan of this repository does not find it.
FAKE_KEY = "0123456789abcdef" * 2 + "." + "Ab1" * 5 + "Z"

FILES = {
    "ghostpoly/__init__.py": b"X = 1\r\n",  # line endings are kept
    "ghostpoly/data/feed.py": b"Y = 2\n",  # a package called data is code
    "config/config.yaml": b"model: {}\n",
    "tests/test_x.py": b"def test_x(): pass\n",
    ".env.example": b"KEY=\n",
    "data/research/choices.json": b"{}\n",
}
LEFT_OUT = {
    ".env": b"KEY=" + FAKE_KEY.encode(),
    "config.yaml": b"key: " + FAKE_KEY.encode(),
    "data/ghost.db": b"\0",
    "data/raw/a.csv": b"1\n",
    "reports/r.md": b"r\n",
    "ghostpoly/__pycache__/x.pyc": b"\0",
}


@pytest.fixture
def ghost(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(integrity, "MANIFESTS", tmp_path / "manifests")
    return registry.Project(
        key="ghost",
        name="测试",
        leagues=("X",),
        aliases=(),
        entry=("-m", "ghostpoly"),
        marker="ghostpoly/__init__.py",
        source="某个 zip",
        keep=("data/research/**",),
    )


def package(tmp_path: Path, files: dict[str, bytes], top: str = "ghost-poly/") -> Path:
    path = tmp_path / "ghost.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(top + name, data)
    return path


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("top", ["ghost-poly/", "", "ghost_1a2b/project/"])
def test_import_copies_code_unchanged_and_leaves_keys_and_data(ghost, tmp_path, top):
    out = io.StringIO()
    importer.bring_in(ghost, package(tmp_path, {**FILES, **LEFT_OUT}, top), out=out)
    assert tree(ghost.path) == FILES
    for name in LEFT_OUT:
        assert f"没带：{name}\n" in out.getvalue()
    assert FAKE_KEY not in out.getvalue()
    assert not integrity.compare(ghost)


@pytest.mark.parametrize("extra", [{"ghostpoly/a.py": f"K = '{FAKE_KEY}'\n".encode()}])
def test_import_refuses_a_package_with_a_key_and_writes_nothing(ghost, tmp_path, extra):
    with pytest.raises(importer.ImportRefused) as refused:
        importer.bring_in(ghost, package(tmp_path, {**FILES, **extra}), out=io.StringIO())
    assert "ghostpoly/a.py 第 1 行" in str(refused.value)
    assert FAKE_KEY not in str(refused.value)
    assert not ghost.path.exists()


def test_import_leaves_what_lies_beside_the_code_and_says_so(ghost, tmp_path):
    files = {f"project/{n}": d for n, d in FILES.items()} | {"forward_test/bets.csv": b"1\n"}
    out = io.StringIO()
    importer.bring_in(ghost, package(tmp_path, files), out=out)
    assert tree(ghost.path) == FILES
    assert "（代码目录之外）ghost-poly/forward_test/bets.csv" in out.getvalue()


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_import_finds_a_key_inside_an_archive(ghost, tmp_path, kind):
    line = f"\nK = '{FAKE_KEY}'\n".encode()
    buffer = io.BytesIO()
    if kind == "zip":
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("old/a.py", line)
    else:
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            entry = tarfile.TarInfo("old/a.py")
            entry.size = len(line)
            archive.addfile(entry, io.BytesIO(line))
    files = {**FILES, f"docs/old.{kind}": buffer.getvalue()}
    with pytest.raises(importer.ImportRefused, match=rf"docs/old.{kind}!old/a.py 第 2 行"):
        importer.bring_in(ghost, package(tmp_path, files), out=io.StringIO())
    assert not ghost.path.exists()


def test_import_finds_a_known_key_of_any_shape(ghost, tmp_path):
    files = {**FILES, "ghostpoly/a.py": b"\nK = 'plain-looking-value'\n"}
    with pytest.raises(importer.ImportRefused, match="a.py 第 2 行：POLY_X 的值"):
        importer.bring_in(
            ghost,
            package(tmp_path, files),
            out=io.StringIO(),
            known={"POLY_X": "plain-looking-value"},
        )


@pytest.mark.parametrize("name", ["../evil.py", "/evil.py", "a/../../evil.py", "C:/evil.py"])
def test_import_refuses_paths_outside_the_package(ghost, tmp_path, name):
    with pytest.raises(importer.ImportRefused, match="越界"):
        importer.bring_in(ghost, package(tmp_path, {name: b""}, ""), out=io.StringIO())


def test_import_refuses_the_wrong_package_and_a_second_import(ghost, tmp_path):
    with pytest.raises(importer.ImportRefused, match="没找到"):
        importer.bring_in(ghost, package(tmp_path, {"other.py": b""}), out=io.StringIO())
    good = package(tmp_path, FILES)
    importer.bring_in(ghost, good, out=io.StringIO())
    with pytest.raises(importer.ImportRefused, match="已经有代码"):
        importer.bring_in(ghost, good, out=io.StringIO())


def test_verify_sees_code_change_and_ignores_the_rest(ghost, tmp_path):
    importer.bring_in(ghost, package(tmp_path, FILES), out=io.StringIO())
    (ghost.path / "README.md").write_text("new")
    (ghost.path / "tests/test_x.py").write_text("new")
    (ghost.path / "config.yaml").write_text("mine: 1")
    (ghost.path / "data/raw.py").write_text("x")
    assert not integrity.compare(ghost)
    (ghost.path / "ghostpoly/__init__.py").write_bytes(b"X = 1\n")  # only the line ending
    (ghost.path / "config/config.yaml").unlink()
    (ghost.path / "ghostpoly/new.py").write_text("")
    difference = integrity.compare(ghost)
    assert difference.changed == ("ghostpoly/__init__.py",)
    assert difference.missing == ("config/config.yaml",)
    assert difference.added == ("ghostpoly/new.py",)


@pytest.mark.parametrize("project", PROJECTS, ids=lambda p: p.key)
def test_present_projects_are_as_they_were_brought_in(project):
    if not project.present:
        pytest.skip("代码未就位")
    difference = integrity.compare(project)
    assert difference is not None, f"poly verify {project.key} --update"
    assert not difference, difference


def test_verify_command_says_what_changed(monkeypatch):
    changed = integrity.Difference(changed=("src/nbapoly/scan.py",), missing=(), added=())
    monkeypatch.setattr(integrity, "compare", lambda project: changed)
    out = io.StringIO()
    assert cli.main(["verify", "nba"], out=out) == 1
    assert "改了：src/nbapoly/scan.py" in out.getvalue() and "2027-02-08" in out.getvalue()
    assert cli.main(["verify", "--update"], out=io.StringIO()) == 2


def test_import_command_reports_a_missing_file():
    out = io.StringIO()
    assert cli.main(["import", "france", "/nowhere/x.zip"], out=out) == 2
    assert "没有这个文件" in out.getvalue()


def test_no_key_in_the_repository():
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8"
    )
    if listed.returncode:
        pytest.skip("不是 git 检出")
    paths = [ROOT / name for name in listed.stdout.split("\0") if name]
    assert paths
    assert secretscan.scan_files(ROOT, [p for p in paths if p.is_file()]) == []


@pytest.mark.parametrize(
    "text",
    [
        "ODDS_API_KEY=" + "0123456789abcdef" * 2,
        "api_key: '" + "sk-" + "a1B2" * 8 + "'",
        "PRIVATE_KEY = 0x" + "ab" * 32,
        "https://x.test/v4?apiKey=" + "0123456789abcdef" * 2,
    ],
)
def test_scan_knows_the_keys_these_projects_use(text):
    assert secretscan.scan_text("a", text)


@pytest.mark.parametrize(
    "text",
    [
        "conditionId = 0x" + "ab" * 32,
        "ODDS_API_KEY=",
        'api_key = os.environ["ODDS_API_KEY"]',
        "sha256 5d35b851" + "0" * 56,
        "?token_id=" + "1" * 70,
    ],
)
def test_scan_leaves_ordinary_lines_alone(text):
    assert not secretscan.scan_text("a", text)
