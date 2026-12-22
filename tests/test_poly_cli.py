"""The ``poly`` entry point: choosing a project, its environment, the live guard."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest

from polybeta import cli, env, registry, safety
from polybeta.registry import PROJECTS, ROOT, find


class Recorder:
    def __init__(self, status: int = 0) -> None:
        self.calls: list[tuple[list[str], Path, dict[str, str]]] = []
        self.status = status

    def __call__(self, cmd, *, cwd, env):  # noqa: A002 - same keywords as subprocess.call
        self.calls.append((list(cmd), Path(cwd), dict(env)))
        return self.status


def test_every_project_has_a_unique_key_and_aliases():
    words: list[str] = []
    for p in PROJECTS:
        words.append(p.key)
        words.extend(a.lower() for a in p.aliases)
    assert len(words) == len(set(words))


@pytest.mark.parametrize(
    "word,key",
    [
        ("nba", "nba"),
        ("NBA", "nba"),
        ("epl", "england"),
        ("英冠", "england"),
        ("laliga", "spain"),
        ("bundesliga", "germany"),
        ("serie-a", "italy"),
        ("ligue1", "france"),
        ("法乙", "france"),
    ],
)
def test_aliases_select_their_project(word, key):
    project = find(word)
    assert project is not None and project.key == key


def test_unknown_word_lists_projects():
    out = io.StringIO()
    assert cli.main(["cricket"], out=out, runner=Recorder()) == 2
    assert "不认识" in out.getvalue()


def test_list_marks_present_projects():
    out = io.StringIO()
    assert cli.main([], out=out, runner=Recorder()) == 0
    text = out.getvalue()
    for p in PROJECTS:
        assert f"| {p.key} |" in text


def test_nba_command_runs_from_its_directory(monkeypatch):
    monkeypatch.delenv("POLY_ALLOW_LIVE", raising=False)
    rec = Recorder()
    assert cli.main(["nba", "lines", "--all"], out=io.StringIO(), runner=rec) == 0
    ((cmd, cwd, child_env),) = rec.calls
    assert cmd == [sys.executable, "-m", "nbapoly", "lines", "--all"]
    assert cwd == ROOT / "projects" / "nba"
    assert child_env["PYTHONPATH"].startswith(str(ROOT / "projects" / "nba" / "src"))


def test_shortcut_runs_the_scheduled_script():
    nba = find("nba")
    assert cli.project_command(nba, ["routine", "r", "b", "--daily"]) == [
        "bash",
        "scripts/routine_scan.sh",
        "r",
        "b",
        "--daily",
    ]


def test_missing_project_says_where_its_code_comes_from(monkeypatch, tmp_path):
    fake = registry.Project(
        key="ghost",
        name="测试",
        leagues=("X",),
        aliases=(),
        entry=("-m", "ghost"),
        marker="ghost/__init__.py",
        source="某个 zip",
    )
    monkeypatch.setattr(registry, "PROJECTS_DIR", tmp_path)
    out = io.StringIO()
    rec = Recorder()
    assert cli.run_project(fake, ["scan"], out=out, environ={}, runner=rec) == 3
    assert not rec.calls
    assert "某个 zip" in out.getvalue()


@pytest.mark.parametrize(
    "argv",
    [
        ["scan", "--live"],
        ["scan", "--mode", "live"],
        ["scan", "--mode=LIVE"],
        ["--real"],
        # argparse takes these for --live and --mode live
        ["scan", "--li", "--confirm"],
        ["scan", "--l"],
        ["scan", "--live=1"],
        ["scan", "--mo", "live"],
    ],
)
def test_live_requests_are_refused_without_the_switch(argv):
    out = io.StringIO()
    rec = Recorder()
    assert cli.run_project(find("nba"), argv, out=out, environ={}, runner=rec) == 4
    assert not rec.calls
    assert "POLY_ALLOW_LIVE" in out.getvalue()


@pytest.mark.parametrize(
    "argv",
    [
        ["scan", "--limit", "5"],
        ["scan", "--refit"],
        ["scan", "--mode", "paper"],
        ["--leagues", "live"],
    ],
)
def test_other_options_are_not_taken_for_live_ones(argv):
    assert safety.live_request(argv) is None


def test_every_projects_wallet_names_arrive_empty():
    given = {name: "secret" for name in safety.WALLET_NAMES}
    for p in PROJECTS:
        child = env.project_environment(p.key, given, {}, allow_live=False)
        assert {child[name] for name in safety.WALLET_NAMES} == {""}
        child = env.project_environment(p.key, given, {}, allow_live=True)
        assert {child[name] for name in safety.WALLET_NAMES} == {"secret"}


def test_scripts_find_this_python(monkeypatch):
    rec = Recorder()
    cli.run_project(find("nba"), ["routine", "r", "b"], out=io.StringIO(), environ={}, runner=rec)
    ((_, _, child_env),) = rec.calls
    assert child_env["PATH"].split(os.pathsep)[0] == str(Path(sys.executable).parent)


def test_project_specific_live_words():
    assert safety.live_request(["live-check"], find("england").live_words) == "live-check"
    assert safety.live_request(["scan", "--paper"], find("england").live_words) is None


def test_switch_in_env_file_does_not_count(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    (tmp_path / ".env").write_text("POLY_ALLOW_LIVE=1\nPOLY_PRIVATE_KEY=abc\n", encoding="utf-8")
    out = io.StringIO()
    rec = Recorder()
    assert cli.run_project(find("nba"), ["scan", "--live"], out=out, environ={}, runner=rec) == 4
    assert cli.run_project(find("nba"), ["scan"], out=out, environ={}, runner=rec) == 0
    ((_, _, child_env),) = rec.calls
    assert child_env["POLY_PRIVATE_KEY"] == ""
    assert "POLY_ALLOW_LIVE" not in child_env


def test_unified_keys_reach_the_projects_own_names():
    child = env.project_environment(
        "nba", {}, {"POLY_GLM_API_KEY": "k1", "POLY_PRIVATE_KEY": "w"}, allow_live=False
    )
    assert child["NBAPOLY_GLM_API_KEY"] == "k1"
    assert child["POLY_PRIVATE_KEY"] == ""


def test_callers_environment_wins_over_env_file():
    child = env.project_environment(
        "nba",
        {"NBAPOLY_GLM_API_KEY": "mine", "POLY_GLM_API_KEY": "shell"},
        {"POLY_GLM_API_KEY": "file"},
        allow_live=False,
    )
    assert child["NBAPOLY_GLM_API_KEY"] == "mine"
    assert child["POLY_GLM_API_KEY"] == "shell"


def test_env_file_parsing(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# comment\n\nexport A=1\nB = \"two words\"\nC='x'\nnot a pair\nD=\n"
        "E=5  # why\nF=   # nothing\nG='a # b' # c\nH=a#b\n",
        encoding="utf-8-sig",  # as Windows Notepad saves it
    )
    assert env.read_env_file(path) == {
        "A": "1",
        "B": "two words",
        "C": "x",
        "D": "",
        "E": "5",
        "F": "",
        "G": "a # b",
        "H": "a#b",
    }
    assert env.read_env_file(tmp_path / "missing") == {}


def test_env_example_lists_every_unified_key():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in env.ALIASES:
        assert f"\n{name}=" in text


def test_test_command_runs_each_project_in_its_own_process(monkeypatch):
    rec = Recorder()
    out = io.StringIO()
    assert cli.main(["test", "nba", "--", "-k", "fees"], out=out, runner=rec) == 0
    ((cmd, cwd, _),) = rec.calls
    assert cwd == ROOT / "projects" / "nba"
    assert cmd[-3:] == ["tests", "-k", "fees"]
    assert "| nba | 通过 |" in out.getvalue()


def test_tests_never_see_a_wallet(monkeypatch):
    monkeypatch.setenv("POLYMARKET_PRIVATE_KEY", "secret")
    monkeypatch.setenv("POLY_ALLOW_LIVE", "1")
    rec = Recorder()
    assert cli.main(["test", "nba"], out=io.StringIO(), runner=rec) == 0
    ((_, _, child_env),) = rec.calls
    assert child_env["POLYMARKET_PRIVATE_KEY"] == ""
    assert "POLY_ALLOW_LIVE" not in child_env


def test_side_by_side_runs_keep_each_result(monkeypatch):
    def fake(cmd, *, cwd, env):
        return (0, "fine\n") if cwd == ROOT else (1, "one failed\n")

    monkeypatch.setattr(cli, "_run_quietly", fake)
    out = io.StringIO()
    assert cli.main(["test", "poly", "nba", "-j", "2"], out=out) == 1
    text = out.getvalue()
    assert "fine" in text and "one failed" in text
    assert "| poly | 通过 |" in text and "| nba | 失败（退出码 1） |" in text


def test_pytest_options_pass_through():
    rec = Recorder()
    assert cli.main(["test", "nba", "-x", "--", "-k", "fees"], out=io.StringIO(), runner=rec) == 0
    ((cmd, _, _),) = rec.calls
    assert cmd[-4:] == ["tests", "-x", "-k", "fees"]


def test_test_command_reports_failures():
    out = io.StringIO()
    assert cli.main(["test", "nba"], out=out, runner=Recorder(status=1)) == 1
    assert "失败" in out.getvalue()


def test_every_present_project_keeps_its_tests():
    for p in PROJECTS:
        if p.present:
            assert (p.path / p.tests).is_dir(), p.key


def test_registered_settings_are_defaults_only():
    england = find("england")
    given = dict(allow_live=False, defaults=england.defaults)
    assert env.project_environment("england", {}, {}, **given)["LLM_MODEL"] == "glm-5.3-flash"
    mine = env.project_environment("england", {"LLM_MODEL": "other"}, {}, **given)
    assert mine["LLM_MODEL"] == "other"


def test_setup_places_settings_once(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "PROJECTS_DIR", tmp_path)
    for p in PROJECTS:
        marker = p.path / p.marker
        marker.parent.mkdir(parents=True)
        marker.touch()
    (tmp_path / "spain/config.yaml").write_text("mine: 1\n", encoding="utf-8")
    assert cli.main(["setup"], out=io.StringIO()) == 0
    assert (tmp_path / "spain/config.yaml").read_text(encoding="utf-8") == "mine: 1\n"
    for key in ("germany", "france"):
        kept = (ROOT / "settings" / f"{key}.yaml").read_bytes()
        assert (tmp_path / key / "config.yaml").read_bytes() == kept
    assert not (tmp_path / "england/config.yaml").exists()


def test_a_project_without_its_settings_warns(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(registry, "PROJECTS_DIR", tmp_path)
    (tmp_path / "spain").mkdir()
    (tmp_path / "spain/main.py").touch()
    cli.run_project(find("spain"), ["perf"], out=io.StringIO(), environ={}, runner=Recorder())
    assert "poly setup" in capsys.readouterr().err


def test_offline_plugin_refuses_the_internet_at_once(tmp_path):
    (tmp_path / "test_net.py").write_text(
        "import requests, pytest, socket\n"
        "def test_out():\n"
        "    with pytest.raises(requests.ConnectionError):\n"
        "        requests.get('https://example.com', timeout=5)\n"
        "def test_here():\n"
        "    with socket.socket() as s:\n"
        "        s.bind(('127.0.0.1', 0)); s.listen()\n"
        "        socket.create_connection(s.getsockname(), timeout=5).close()\n",
        encoding="utf-8",
    )
    code = cli._run_quietly(
        [sys.executable, "-m", "pytest", "-q", "-p", "polybeta.offline", str(tmp_path)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert code[0] == 0, code[1]
