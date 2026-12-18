"""``poly``: the one entry point of poly-beta.

    poly                         列出全部项目和它们的状态
    poly list
    poly <项目> <命令...>         运行该项目自己的命令行，例如 poly nba scan --own --db data/nbapoly.sqlite
    poly <项目> --help           该项目自己的帮助
    poly test [项目...] [-- pytest 参数]
                                 跑测试：不写项目就跑 poly 自己的和全部已就位的项目，
                                 每个项目单独一个进程
    poly doctor                  检查 Python、依赖、.env 里配了哪些 key（只列名字）

<项目> 是 nba、england、spain、germany、italy、france，也可以用联赛名，例如 epl、laliga、
bundesliga、serie-a、ligue1、英超、西甲。

Each project's command runs as its own process, from ``projects/<项目>/`` (so its
``data/``, ``config.yaml`` and ``reports/`` stay where that project expects them),
with ``.env`` loaded and real trading refused unless POLY_ALLOW_LIVE=1.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Sequence, TextIO

from . import env as envmod
from . import safety
from .registry import PROJECTS, ROOT, Project, find

Runner = Callable[..., int]


def _run(cmd: Sequence[str], *, cwd: Path, env: dict[str, str]) -> int:
    return subprocess.call(list(cmd), cwd=str(cwd), env=env)


def _usage(out: TextIO) -> None:
    print((__doc__ or "").split("\n\nEach project")[0].strip("\n"), file=out)


def _listing(out: TextIO) -> None:
    print("poly-beta 项目一览\n", file=out)
    print("| 项目 | 联赛 | 代码 | 启动方式 | 来源 |", file=out)
    print("| --- | --- | --- | --- | --- |", file=out)
    for p in PROJECTS:
        state = "已就位" if p.present else "未就位"
        entry = "python " + " ".join(p.entry)
        print(f"| {p.key} | {'、'.join(p.leagues)} | {state} | `{entry}` | {p.source} |", file=out)
    print("\n用法：poly <项目> <命令...>，例如 poly nba --help", file=out)


def _pythonpath(project: Project, base: dict[str, str]) -> str:
    parts = [str(project.path / p) for p in project.python_paths]
    parts.append(str(ROOT / "src"))
    if base.get("PYTHONPATH"):
        parts.append(base["PYTHONPATH"])
    return os.pathsep.join(parts)


def project_command(project: Project, argv: Sequence[str]) -> list[str]:
    """The command line that runs ``argv`` in ``project``."""
    if argv and argv[0] in project.shortcuts:
        head = list(project.shortcuts[argv[0]])
        if head and head[0] == "python":
            head[0] = sys.executable
        return head + list(argv[1:])
    return [sys.executable, *project.entry, *argv]


def run_project(
    project: Project,
    argv: Sequence[str],
    *,
    out: TextIO,
    environ: dict[str, str],
    runner: Runner = _run,
) -> int:
    if not project.present:
        print(
            f"{project.name}（{project.key}）的代码还没放进 projects/{project.key}/。\n"
            f"来源：{project.source}",
            file=out,
        )
        return 3
    allowed = safety.allow_live(environ)
    asked = safety.live_request(argv, project.live_words)
    if asked and not allowed:
        print(
            f"拒绝运行：参数 {asked} 会让 {project.name} 真实下单。poly-beta 只做模拟盘；"
            "确实要用真钱时，先在命令行环境里设 POLY_ALLOW_LIVE=1（.env 里设无效），"
            "并通过该项目自己的实盘闸门。",
            file=out,
        )
        return 4
    file_values = envmod.read_env_file(ROOT / ".env")
    file_values.pop("POLY_ALLOW_LIVE", None)
    child_env = envmod.project_environment(project.key, environ, file_values, allow_live=allowed)
    child_env["PYTHONPATH"] = _pythonpath(project, environ)
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    return runner(project_command(project, argv), cwd=project.path, env=child_env)


def run_tests(
    keys: Sequence[str],
    *,
    out: TextIO,
    environ: dict[str, str],
    runner: Runner = _run,
    extra: Sequence[str] = (),
) -> int:
    """Each project's tests in a process of its own (their test helpers share names)."""
    chosen: list[Project] = []
    own = not keys or "poly" in keys
    for key in keys:
        if key == "poly":
            continue
        project = find(key)
        if project is None:
            print(f"不认识的项目：{key}", file=out)
            return 2
        chosen.append(project)
    if not keys:
        chosen = [p for p in PROJECTS if p.present]
    results: list[tuple[str, int]] = []
    base_env = dict(environ)
    base_env.setdefault("PYTHONIOENCODING", "utf-8")
    if own:
        env = dict(base_env, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), base_env.get("PYTHONPATH", "")]))
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", *extra]
        print("== poly 自己的测试", file=out, flush=True)
        results.append(("poly", runner(cmd, cwd=ROOT, env=env)))
    for project in chosen:
        if not project.present:
            print(f"== {project.key}：代码未就位，跳过", file=out, flush=True)
            results.append((project.key, 3))
            continue
        env = dict(base_env, PYTHONPATH=_pythonpath(project, base_env))
        cmd = [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--rootdir", str(project.path), project.tests, *extra,
        ]
        print(f"== {project.key}（{project.name}）的测试", file=out, flush=True)
        results.append((project.key, runner(cmd, cwd=project.path, env=env)))
    print("\n| 测试 | 结果 |\n| --- | --- |", file=out)
    for key, code in results:
        state = "通过" if code == 0 else ("跳过（代码未就位）" if code == 3 else f"失败（退出码 {code}）")
        print(f"| {key} | {state} |", file=out)
    failed = [code for key, code in results if code not in (0, 3)]
    return 1 if failed else 0


# Modules each project imports at start; doctor says which are missing.
REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "nba": ("numpy", "requests", "pdfplumber"),
}


def doctor(*, out: TextIO, environ: dict[str, str]) -> int:
    ok = sys.version_info >= (3, 11)
    print(f"Python {sys.version.split()[0]}：{'可以' if ok else '需要 3.11 或更高'}", file=out)
    for project in PROJECTS:
        if not project.present:
            print(f"{project.key}：代码未就位", file=out)
            continue
        missing = [m for m in REQUIREMENTS.get(project.key, ()) if importlib.util.find_spec(m) is None]
        state = "依赖齐全" if not missing else "缺少 " + "、".join(missing)
        print(f"{project.key}：{state}", file=out)
        ok = ok and not missing
    values = envmod.read_env_file(ROOT / ".env")
    values.update(environ)
    have = envmod.configured(values)
    print("已配置的 key：" + ("、".join(have) if have else "无（见 .env.example）"), file=out)
    print(
        "真实下单：" + ("已允许（POLY_ALLOW_LIVE=1）" if safety.allow_live(environ) else "关闭"),
        file=out,
    )
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None, runner: Runner = _run) -> int:
    out = out if out is not None else sys.stdout
    args = list(sys.argv[1:] if argv is None else argv)
    environ = envmod.environ()
    if not args or args[0] in ("list", "ls"):
        _listing(out)
        return 0
    if args[0] in ("-h", "--help", "help"):
        _usage(out)
        return 0
    if args[0] == "test":
        rest = args[1:]
        extra: list[str] = []
        if "--" in rest:
            cut = rest.index("--")
            rest, extra = rest[:cut], rest[cut + 1 :]
        keys = [a for a in rest if not a.startswith("-")]
        extra = [a for a in rest if a.startswith("-")] + extra
        return run_tests(keys, out=out, environ=environ, runner=runner, extra=extra)
    if args[0] == "doctor":
        return doctor(out=out, environ=environ)
    project = find(args[0])
    if project is None:
        print(f"不认识的项目或命令：{args[0]}\n", file=out)
        _listing(out)
        return 2
    return run_project(project, args[1:], out=out, environ=environ, runner=runner)


def entry() -> None:
    """Console script ``poly``, ``python poly.py`` and ``python -m polybeta``."""
    try:
        status = main()
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader went away (``| head``): stop quietly instead of with a traceback.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        status = 1
    except KeyboardInterrupt:
        status = 130
    sys.exit(status)
