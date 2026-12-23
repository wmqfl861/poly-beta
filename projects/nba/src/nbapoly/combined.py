"""The two models' paper bets of a scan as one recommendation per game: 综合推荐.

On 2026-12-18 Ak asked why the player model and our own model are kept apart
("球员模型和自建模型分开是怎么回事？要结合考虑的啊"). They are not two opinions:
our own model is the player model's margin and points moved toward Polymarket's
main lines (``nbapoly.ownmodel``: 10% of the way for spreads, 30% for totals),
and the player model's rules follow the player model alone: on spreads when it is
3 points from Polymarket (``nbapoly.liveplayers``), on game totals, since
2026-12-22, when it is 4 (``nbapoly.playertotals``). Each rule keeps recording its
own paper bets for its registered test; this only reads what they recorded and
shows one recommendation per game and kind of line:

- a spread or total our own model bet on is the recommendation, with its line,
  ask and stake (its fair value is the player model's, moved toward the market);
- one the player model's rule of that kind also bet on, on the same side, is marked
  as the two models agreeing; on the other side, as the two at odds. Both start from
  the same margin and total, so agreeing says the gap is wide, not that a second
  opinion backs it;
- one only the player model's rule bet on is listed after, not as a
  recommendation: moved toward the market it did not leave the 1% edge.

Nothing here is recorded, and the stakes are not added up: a game's spread, or its
total, is one bet, whichever rules picked it. All of it is paper trading, not advice.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo
from typing import Any

from .liveplayers import RULE as PLAYERS_RULE
from .liveplayers import THRESHOLD as SPREAD_THRESHOLD
from .ownmodel import RULES as OWN_RULES
from .ownmodel import W_MARGIN, W_TOTAL
from .playertotals import RULE as PLAYERS_TOTAL_RULE
from .playertotals import THRESHOLD as TOTAL_THRESHOLD
from .report import _slug_matchup, _table

HEADING = "## 综合推荐（两个模型合成一份，只记录，不建议下注）"

#: The player model's rule on each kind of line, beside our own model's.
PLAYER_RULES = {"spread": PLAYERS_RULE, "total": PLAYERS_TOTAL_RULE}

_KIND_ZH = {"spread": "让分", "total": "总分"}


@dataclass(frozen=True)
class Pick:
    """One recommendation: the own model's bet on a game's spread or total."""

    game: str
    start: datetime
    kind: str  # "spread" or "total"
    label: str
    ask: float
    fair: float  # the fair chance the own model bought it at
    stake: float
    polymarket: float  # Polymarket's home margin or total when recorded
    model: float  # the player model's (our own model's before moving it)
    players: Mapping[str, Any] | None = None  # the player model's record of the kind, if any

    @property
    def agreement(self) -> str | None:
        """How the player model's rule saw the line: agree, odds, or None when it did not bet."""
        if not _bet(self.players):
            return None
        assert self.players is not None
        return "agree" if team(self.players["label"]) == team(self.label) else "odds"


def team(label: str) -> str:
    """The side of an outcome's label: "Bucks" of "Bucks +5.5", "全场大" of "全场大 221.5"."""
    return label.rsplit(" ", 1)[0]


def _bet(row: Mapping[str, Any] | None) -> bool:
    return row is not None and bool(row.get("token_id"))


def _start(row: Mapping[str, Any]) -> datetime:
    return datetime.fromisoformat(row["start"])


def merge(
    calls: Mapping[str, Mapping[str, Mapping[str, Any]]],
    games: Iterable[str],
    recorded: str | None = None,
) -> tuple[list[Pick], list[Mapping[str, Any]]]:
    """The recommendations of ``games``, and the player model's bets that are not one.

    ``calls`` gives each rule's records by game, as ``Store.totals_b_calls`` does.
    With ``recorded`` (a ``taken_at`` of the table) only the bets recorded then are
    given: the rules can record a game at different scans, as when one is new.
    """
    picks: list[Pick] = []
    alone: list[Mapping[str, Any]] = []
    for game in games:
        for kind, rule in OWN_RULES.items():
            row = calls.get(rule, {}).get(game)
            played = calls.get(PLAYER_RULES[kind], {}).get(game)
            bought = row if _bet(row) else played
            if not _bet(bought) or (recorded is not None and bought["taken_at"] != recorded):
                continue
            if bought is not row:
                alone.append(bought)
                continue
            picks.append(
                Pick(
                    game,
                    _start(row),
                    kind,
                    row["label"],
                    row["best_ask"],
                    row["fair"],
                    row["stake"],
                    row["polymarket"],
                    row["model"],
                    played,
                )
            )
    picks.sort(key=lambda p: (p.start, p.game, p.kind))
    alone.sort(key=lambda row: (row["start"], row["game"]))
    return picks, alone


def _margin(home_margin: float, game: str) -> str:
    """A home margin in words: who wins by how much."""
    away, home = _slug_matchup(game).split(" @ ")
    if abs(home_margin) < 0.05:
        return "两队打平"
    return f"{home if home_margin > 0 else away}赢 {abs(home_margin):.1f} 分"


def _why(pick: Pick) -> str:
    if pick.kind == "total":
        numbers = f"球员模型算总分 {pick.model:.1f}，Polymarket 算 {pick.polymarket:.1f}"
    else:
        numbers = (
            f"球员模型算{_margin(pick.model, pick.game)}，"
            f"Polymarket 算{_margin(pick.polymarket, pick.game)}"
        )
    if pick.agreement == "agree":
        return f"两个模型一致：球员模型也买了 {pick.players['label']}；{numbers}"
    if pick.agreement == "odds":
        return f"两个模型相反：球员模型买了 {pick.players['label']}；{numbers}"
    if pick.players is None:
        return f"只有自建模型：球员模型这场没记；{numbers}"
    return f"只有自建模型：球员模型没下（{pick.players['note']}）；{numbers}"


def markdown(picks: list[Pick], alone: list[Mapping[str, Any]], tz: tzinfo) -> str:
    """The section of the scan report."""
    lines = [
        HEADING,
        "",
        "**只记录，不是下注建议。** 自建模型就是球员模型的净胜分和总分往 Polymarket 主盘收缩"
        f"（让分信 {W_MARGIN:.0%}、总分信 {W_TOTAL:.0%}）后的公平值，所以两个模型合成一份：每场让分、"
        "总分各最多一条推荐，按自建模型挑的线和金额。球员模型自己也在同一边下注的（和 Polymarket "
        f"差得够多：让分 {SPREAD_THRESHOLD:.0f} 分、总分 {TOTAL_THRESHOLD:.0f} 分以上），标“两个模型一致”；"
        "两边用的是同一组数，一致只说明差得多，不是多一份证据。"
        "只有球员模型看好、往市场价收缩后扣掉成本不到 1% 优势的，列在后面，不算推荐。"
        "下面每条规则各自的模拟盘照旧记，这一节不另记、金额不相加。",
        "",
    ]
    if picks:
        lines.append(f"这次新记录的比赛里有 {len(picks)} 条推荐：")
        lines.append("")
        rows = [
            [
                _slug_matchup(p.game),
                f"{p.start.astimezone(tz):%m-%d %H:%M}",
                _KIND_ZH[p.kind],
                p.label,
                f"{p.ask:.2f}",
                f"{p.fair:.1%}",
                f"{p.stake:.2f}",
                _why(p),
            ]
            for p in picks
        ]
        lines += _table(
            ["比赛", "开赛", "盘口", "推荐", "卖价", "公平概率", "金额（美元）", "两个模型"], rows
        )
    else:
        lines.append("这次新记录的比赛里没有推荐。")
    if alone:
        listed = "；".join(
            f"{_slug_matchup(row['game'])} {row['label']}（卖价 {row['best_ask']:.2f}）"
            for row in alone
        )
        lines += ["", f"只有球员模型看好、不算推荐的（球员模型的模拟盘照记）：{listed}。"]
    return "\n".join(lines)


def section(store: Any, taken_at: datetime, tz: tzinfo) -> str | None:
    """The section for the games this scan recorded, or None when it recorded none."""
    rules = (*OWN_RULES.values(), *PLAYER_RULES.values())
    calls = {rule: store.totals_b_calls(rule) for rule in rules}
    stamp = taken_at.astimezone(timezone.utc).isoformat(timespec="seconds")
    new = sorted(
        {game for rows in calls.values() for game, row in rows.items() if row["taken_at"] == stamp}
    )
    if not new:
        return None
    return markdown(*merge(calls, new, stamp), tz)


def add_to_report(text: str, section: str) -> str:
    """The scan report with the section before its first section (after the summary line)."""
    at = text.find("\n## ")
    if at < 0:
        return text.rstrip("\n") + "\n\n" + section + "\n"
    return text[:at] + "\n\n" + section + "\n" + text[at:]
