"""本次运行状态（审核方案 F18）：数据源失败、退回、跳过等情况集中记下来，放在报告最前面的「本次运行状态」一节。

以前这些只打一行 WARNING 日志，报告里看不出来。各处新增的提示（读完新闻后重取订单簿失败、新闻没读成、
特征模型退回 DC 等）都写到这里。文字写进报告前会过一遍 logutil.redact()。
"""
from __future__ import annotations

import threading
from collections import OrderedDict

from .logutil import redact

LEVELS = {"error": "错误", "warn": "警告", "info": "提示"}
_ORDER = {"error": 0, "warn": 1, "info": 2}
MAX_LINES = 40


class RunStatus:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []     # (级别, 来源, 文字)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.items = []

    def add(self, level: str, source: str, text: str) -> None:
        """level: "error" | "warn" | "info"。完全相同的条目只记一次。"""
        level = level if level in LEVELS else "warn"
        item = (level, str(source), redact(str(text)))
        with self._lock:
            if item not in self.items:
                self.items.append(item)

    def has(self, level: str | None = None, source_prefix: str = "") -> bool:
        return any((level is None or lv == level) and src.startswith(source_prefix) for lv, src, _ in self.items)

    def lines(self) -> list[str]:
        """报告顶部「本次运行状态」一节。没有条目时只有一行「全部数据源正常」。
        同一类来源（如 Google News 各队）超过 3 条时合并成一行。"""
        head = ["", "## 本次运行状态", ""]
        with self._lock:
            items = sorted(self.items, key=lambda x: _ORDER[x[0]])
        if not items:
            return head + ["- 全部数据源正常。"]
        groups: OrderedDict[tuple[str, str], list[tuple[str, str]]] = OrderedDict()
        for lv, src, txt in items:
            groups.setdefault((lv, src.split(" ")[0]), []).append((src, txt))
        out = []
        for (lv, kind), xs in groups.items():
            if len(xs) > 3:
                words = [s.split(" ") for s, _ in xs]
                common = []
                for parts in zip(*words):
                    if len(set(parts)) != 1:
                        break
                    common.append(parts[0])
                kind = " ".join(common) or kind
                names = "、".join(s for s, _ in xs[:3])
                out.append(f"- 【{LEVELS[lv]}】{kind} 共 {len(xs)} 处：{names} 等；第一条：{xs[0][1]}")
            else:
                out += [f"- 【{LEVELS[lv]}】{s}：{t}" for s, t in xs]
        if len(out) > MAX_LINES:
            out = out[:MAX_LINES] + [f"- 另有 {len(out) - MAX_LINES} 条，见日志。"]
        return head + out


STATUS = RunStatus()
