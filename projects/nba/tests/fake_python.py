"""A stand-in for ``python`` in the scheduled run's tests (``test_routine_scan.py``).

It writes every call down (``FAKE_PYTHON_LOG``, one JSON line each) and answers
each nbapoly command with fixed output; the commands named in
``FAKE_PYTHON_FAIL`` (comma-separated, as in the log, each with ``=STATUS`` for
an exit status other than 1) fail. ``-c`` snippets run in the real
interpreter, and so does ``scripts/backup_db.py``, without the wait it allows a
network mount to settle.
"""

import json
import os
import runpy
import sys
import time
from pathlib import Path

argv = sys.argv[1:]
failing = dict(
    (entry.split("=") + ["1"])[:2] for entry in os.environ.get("FAKE_PYTHON_FAIL", "").split(",")
)
failing.pop("", None)

#: Commands whose second word names what they do.
GROUPS = {"history", "injuries", "morale", "own", "players"}

#: The first lines of the scan's report, as the scheduled tasks read them.
REPORT = [
    "# NBA 盘口扫描（2026-12-14 13:49 CST）",
    "",
    "检查了 7 场比赛的 1392 个可买结果。模拟盘这次记了：第一版已停；自建模型 1 笔；球员模型 0 笔。"
    "全部只记录，不是下注建议。",
    "",
    "## 自建模型模拟盘（只记录，不建议下注）",
]


def command(argv: list[str]) -> str:
    if argv[:2] == ["-m", "nbapoly"]:
        words = argv[2:]
        return " ".join(words[:2]) if words[0] in GROUPS else words[0]
    if argv[0] == "-c":
        return "-c"
    return Path(argv[0]).name


def answer(name: str, argv: list[str]) -> None:
    if name == "ingest":
        print("读到 2 场比赛。")
        if os.environ.get("FAKE_PYTHON_INCOMPLETE"):
            print(
                "收盘价这次没取全：data-api.polymarket.com failed after 3 attempts: HTTP 502。"
                "已取到的留在库里，下次运行会接着取。"
            )
            print("没有赛果的比赛，Polymarket 的结算这次没取全：HTTP 502。下次运行会再取。")
    elif name == "scan":
        lines = REPORT[:2] if name in failing else REPORT
        print("\n".join(lines))
    elif name == "ledger":
        Path(argv[argv.index("--csv") + 1]).write_text("规则,比赛\n", encoding="utf-8")
        print("# 模拟盘账本（只记录，不是下注建议）")
    else:
        print(f"{name}: done")


name = command(argv)
with open(os.environ["FAKE_PYTHON_LOG"], "a", encoding="utf-8") as log:
    call = {"command": name, "argv": argv, "key": os.environ.get("NBAPOLY_GLM_API_KEY")}
    log.write(json.dumps(call, ensure_ascii=False) + "\n")
if name == "-c":
    os.execv(sys.executable, [sys.executable, *argv])
if name == "backup_db.py":
    time.sleep = lambda seconds: None  # the copy lands on a local disk here
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")
    sys.exit(0)
answer(name, argv)
if name in failing:
    print(f"{name} failed: Traceback (most recent call last)", file=sys.stderr)
    sys.exit(int(failing[name]))
