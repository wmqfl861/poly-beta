"""``poly``: the one entry point of poly-beta.

    poly                         列出全部项目和它们的状态
    poly list
    poly <项目> <命令...>         运行该项目自己的命令行，例如 poly nba scan --own --db data/nbapoly.sqlite
    poly <项目> --help           该项目自己的帮助
    poly test [项目...] [-j N] [-- pytest 参数]
                                 跑测试：不写项目就跑 poly 自己的和全部已就位的项目，
                                 每个项目单独一个进程，同时跑（-j 1 改成一个接一个）
    poly verify [项目...]        核对各项目的代码和配置有没有变过（前向检验靠它们不变）；
                                 改动是有意的，就加 --update 重新登记
    poly import <项目> <zip>     把一个项目的代码包原样放进来，先查有没有 key
    poly results [项目...]       各项目模拟盘的成绩，用同一把尺子算
    poly health                  哪些定时命令上次没跑好、哪些很久没跑（有问题时退出码 1）
    poly backup <目录> [项目...] 把各项目的账本备份一份，不让过期的副本盖掉新的
    poly restore <目录> [项目...] 这里没有的账本从备份取回来（已有的不动）
    poly setup                   把现行前向检验用的设置放进各项目的 config.yaml（已有的不动）
    poly doctor                  检查 Python、依赖、.env 里配了哪些 key（只列名字）

<项目> 是 soccer、nba、england、spain、germany、italy、france，也可以用联赛名，例如 epl、laliga、
bundesliga、serie-a、ligue1、英超、西甲。

Each project's command runs as its own process, from ``projects/<项目>/`` (so its
``data/``, ``config.yaml`` and ``reports/`` stay where that project expects them),
with ``.env`` loaded and real trading refused unless POLY_ALLOW_LIVE=1.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence, TextIO

from . import env as envmod
from . import importer, integrity, safety, upkeep
from .registry import PROJECTS, ROOT, Project, find

Runner = Callable[..., int]


def _run(cmd: Sequence[str], *, cwd: Path, env: dict[str, str]) -> int:
    return subprocess.call(list(cmd), cwd=str(cwd), env=env)


def _run_quietly(cmd: Sequence[str], *, cwd: Path, env: dict[str, str]) -> tuple[int, str]:
    """Run with the output kept, for commands that run side by side."""
    with tempfile.TemporaryFile() as kept:
        code = subprocess.call(
            list(cmd), cwd=str(cwd), env=env, stdout=kept, stderr=subprocess.STDOUT
        )
        kept.seek(0)
        return code, kept.read().decode("utf-8", errors="replace")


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
    child_env = envmod.project_environment(
        project.key, environ, file_values, allow_live=allowed, defaults=project.defaults
    )
    if project.settings and not (project.path / "config.yaml").exists():
        print(
            f"提醒：projects/{project.key}/config.yaml 还没有，会用程序内置的默认设置，"
            "和现行前向检验的不一样。先运行 poly setup。",
            file=sys.stderr,
        )
    child_env["PYTHONPATH"] = _pythonpath(project, environ)
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    # A project's shell scripts call plain ``python``: make that this same Python, with
    # its installed dependencies, also when no virtual environment is active.
    child_env["PATH"] = os.pathsep.join(
        [str(Path(sys.executable).parent), environ.get("PATH", os.defpath)]
    )
    began = datetime.now(timezone.utc)
    code = runner(project_command(project, argv), cwd=project.path, env=child_env)
    if not {"-h", "--help"} & set(argv):
        upkeep.note_run(project.key, argv, began, code)
    return code


def run_tests(
    keys: Sequence[str],
    *,
    out: TextIO,
    environ: dict[str, str],
    runner: Runner = _run,
    extra: Sequence[str] = (),
    jobs: int | None = None,
) -> int:
    """Each project's tests in a process of its own (their test helpers share names),
    ``jobs`` at a time: by default as many as there are processors, at most four."""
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
        chosen = list(PROJECTS)
    base_env = dict(environ)
    base_env.setdefault("PYTHONIOENCODING", "utf-8")
    # No test has any business with a wallet, whatever the shell has set.
    safety.blank_wallet(base_env)
    base_env.pop("POLY_ALLOW_LIVE", None)
    # Side by side, each process keeps to one thread: numpy would start one per processor
    # in every one of them, and they would mostly wait for each other.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        base_env.setdefault(name, "1")
    pytest = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    results: dict[str, int] = {}
    runs: list[tuple[str, str, list[str], Path, dict[str, str]]] = []
    if own:
        paths = [str(ROOT / "src"), base_env.get("PYTHONPATH", "")]
        env = dict(base_env, PYTHONPATH=os.pathsep.join(p for p in paths if p))
        results["poly"] = 0
        runs.append(("poly", "poly 自己的测试", [*pytest, "tests", *extra], ROOT, env))
    for project in chosen:
        results[project.key] = 3
        if project.present:
            cmd = [
                *pytest,
                "-p",
                "polybeta.offline",
                "--rootdir",
                str(project.path),
                project.tests,
                *extra,
            ]
            env = {**project.defaults, **base_env, "PYTHONPATH": _pythonpath(project, base_env)}
            title = f"{project.key}（{project.name}）的测试"
            runs.append((project.key, title, cmd, project.path, env))
    jobs = min(jobs or min(os.cpu_count() or 1, 4), len(runs))
    if jobs > 1 and runner is _run:
        print(f"同时跑 {jobs} 组测试，跑完一起显示……", file=out, flush=True)
        with ThreadPoolExecutor(jobs) as pool:
            waiting = [
                (key, title, pool.submit(_run_quietly, cmd, cwd=cwd, env=env))
                for key, title, cmd, cwd, env in runs
            ]
            for key, title, run in waiting:
                results[key], text = run.result()
                print(f"== {title}\n{text.rstrip()}", file=out, flush=True)
    else:
        for key, title, cmd, cwd, env in runs:
            print(f"== {title}", file=out, flush=True)
            results[key] = runner(cmd, cwd=cwd, env=env)
    absent = {p.key for p in chosen if not p.present}
    print("\n| 测试 | 结果 |\n| --- | --- |", file=out)
    for key, code in results.items():
        state = "通过" if code == 0 else f"失败（退出码 {code}）"
        print(f"| {key} | {'跳过（代码未就位）' if key in absent else state} |", file=out)
    return 1 if any(code for key, code in results.items() if key not in absent) else 0


def verify(keys: Sequence[str], *, out: TextIO, update: bool = False) -> int:
    """Compare each project with its manifest, or write the manifests again."""
    chosen: list[Project] = []
    for key in keys:
        project = find(key)
        if project is None:
            print(f"不认识的项目：{key}", file=out)
            return 2
        chosen.append(project)
    if update and not chosen:
        print("--update 要写明是哪个项目，例如 poly verify nba --update", file=out)
        return 2
    status = 0
    for project in chosen or PROJECTS:
        if not project.present:
            print(f"{project.key}：代码未就位", file=out)
            continue
        if update:
            print(f"{project.key}：重新登记了 {integrity.write_manifest(project)} 个文件", file=out)
            continue
        difference = integrity.compare(project)
        if difference is None:
            print(f"{project.key}：没有登记过，先运行 poly verify {project.key} --update", file=out)
            status = 1
        elif difference:
            status = 1
            print(f"{project.key}：和登记的不一样", file=out)
            for word, names in (
                ("改了", difference.changed),
                ("少了", difference.missing),
                ("多了", difference.added),
            ):
                for name in names:
                    print(f"  {word}：{name}", file=out)
            print(f"  样本：{project.sample}", file=out)
        else:
            print(f"{project.key}：代码和配置没有变过", file=out)
    return status


def bring_in(args: Sequence[str], *, out: TextIO) -> int:
    """``poly import <项目> <zip 或目录>``."""
    if len(args) != 2:
        print("用法：poly import <项目> <zip 或目录>", file=out)
        return 2
    project, package = find(args[0]), Path(args[1]).expanduser()
    if project is None:
        print(f"不认识的项目：{args[0]}", file=out)
        return 2
    if not package.exists():
        print(f"没有这个文件：{package}", file=out)
        return 2
    values = envmod.read_env_file(ROOT / ".env")
    known = {n: values[n] for n in (*envmod.ALIASES, *safety.WALLET_NAMES) if values.get(n)}
    try:
        importer.bring_in(project, package, out=out, known=known)
    except importer.ImportRefused as error:
        print(f"没有导入：{error}", file=out)
        return 5
    print(f"接着运行 poly test {project.key}", file=out)
    return 0


def setup(*, out: TextIO) -> int:
    """Put each project's current settings in its ``config.yaml``, never over one."""
    for project in PROJECTS:
        if not (project.settings and project.present):
            continue
        target = project.path / "config.yaml"
        if target.exists():
            print(f"{project.key}：已经有 config.yaml，没有动它", file=out)
            continue
        shutil.copyfile(ROOT / "settings" / f"{project.key}.yaml", target)
        print(f"{project.key}：放好了 projects/{project.key}/config.yaml", file=out)
    return 0


def doctor(*, out: TextIO, environ: dict[str, str]) -> int:
    ok = sys.version_info >= (3, 11)
    print(f"Python {sys.version.split()[0]}：{'可以' if ok else '需要 3.11 或更高'}", file=out)
    for project in PROJECTS:
        if not project.present:
            print(f"{project.key}：代码未就位", file=out)
            continue
        missing = [m for m in project.requires if importlib.util.find_spec(m) is None]
        state = "依赖齐全" if not missing else "缺少 " + "、".join(missing)
        difference = integrity.compare(project)
        if difference is None or difference:
            state += "；代码和登记的不一样（看 poly verify）"
        if project.settings and not (project.path / "config.yaml").exists():
            state += "；还没有 config.yaml（运行 poly setup）"
        if (project.path / ".env").exists():
            state += f"；projects/{project.key}/.env 还在，建议并到根目录的 .env"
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


def main(
    argv: Sequence[str] | None = None, *, out: TextIO | None = None, runner: Runner = _run
) -> int:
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
        parser = argparse.ArgumentParser(prog="poly test", allow_abbrev=False)
        parser.add_argument("projects", nargs="*", metavar="项目")
        parser.add_argument("-j", "--jobs", type=int, help="同时跑几组（1 = 一个接一个）")
        rest, extra = args[1:], []
        if "--" in rest:
            cut = rest.index("--")
            rest, extra = rest[:cut], rest[cut + 1 :]
        chosen, options = parser.parse_known_intermixed_args(rest)
        return run_tests(
            chosen.projects,
            out=out,
            environ=environ,
            runner=runner,
            extra=[*options, *extra],
            jobs=chosen.jobs,
        )
    if args[0] == "verify":
        keys = [a for a in args[1:] if a != "--update"]
        return verify(keys, out=out, update="--update" in args[1:])
    if args[0] == "import":
        return bring_in(args[1:], out=out)
    if args[0] == "setup":
        return setup(out=out)
    if args[0] == "health":
        return upkeep.health(out=out)
    if args[0] in ("results", "backup", "restore"):
        words = args[1:]
        if args[0] != "results" and not words:
            print(f"用法：poly {args[0]} <目录> [项目...]", file=out)
            return 2
        folder = Path(words.pop(0)).expanduser() if args[0] != "results" else None
        projects = upkeep.chosen(words, PROJECTS)
        if isinstance(projects, str):
            print(f"不认识的项目：{projects}", file=out)
            return 2
        if folder is not None:
            step = upkeep.backup if args[0] == "backup" else upkeep.restore
            return step(folder, projects, out=out)
        from .results import results

        return results(projects, out=out)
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
