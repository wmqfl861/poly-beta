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

Since 2026-12-29 the team totals (``nbapoly.teamtotals``) come after them in a part of
their own. Ak asked for recommendations from each of the three models there ("自建模型，球员
模型，和新算法，都要加上比赛两队的单队大小分的模型，并给推荐"), so a side any of them bought
is one: with the line, ask and stake of the first that did in the order own model, new
algorithm, player model, and marked with which of them bought it.

Nothing here is recorded, and the stakes are not added up: a game's spread, or its
total, is one bet, whichever rules picked it, and team totals in the direction of the
game's total are the same opinion as it. All of it is paper trading, not advice.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo
from typing import Any

from .liveplayers import RULE as PLAYERS_RULE
from .liveplayers import THRESHOLD as SPREAD_THRESHOLD
from .ownmodel import RULES as OWN_RULES
from .ownmodel import TOTAL_RULE, W_MARGIN, W_TOTAL
from .playertotals import RULE as PLAYERS_TOTAL_RULE
from .playertotals import THRESHOLD as TOTAL_THRESHOLD
from .recentform import RULE as FORM_TOTAL_RULE
from .report import _slug_matchup, _table
from .teamtotals import FORM, MODELS, PLAYERS, SIDES, Model
from .teamtotals import RULES as TEAM_RULES

HEADING = "## 综合推荐（两个模型合成一份，只记录，不建议下注）"
SIDES_HEADING = "### 单队大小分（三个模型合成一份）"

#: The player model's rule on each kind of line, beside our own model's.
PLAYER_RULES = {"spread": PLAYERS_RULE, "total": PLAYERS_TOTAL_RULE}

#: The rules on game totals, and what their bets are called beside a team total's.
TOTAL_RULES = {
    TOTAL_RULE: "自建模型",
    FORM_TOTAL_RULE: "总分新算法",
    PLAYERS_TOTAL_RULE: "球员模型",
}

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


@dataclass(frozen=True)
class SidePick:
    """One recommendation on a side's points: the bet of the first model that made one."""

    game: str
    start: datetime
    side: str  # "home" or "away"
    by: Model  # whose bet it is
    label: str
    ask: float
    fair: float
    stake: float
    polymarket: float  # the side's points by Polymarket's main lines when recorded
    model: float  # by the model whose bet it is, before moving it toward them
    others: Mapping[Model, Mapping[str, Any] | None]  # the other models' records of the side
    twin: str | None = None  # a bet in this direction on the game's total, or on the other
    # side's points when there is none on the total: the same opinion


def _direction(label: str) -> str:
    """大 or 小, of "全场大 221.5" and of "Hawks 大 115.5"."""
    return label.rsplit(" ", 1)[0][-1]


def merge_sides(
    calls: Mapping[str, Mapping[str, Mapping[str, Any]]],
    games: Iterable[str],
    recorded: str | None = None,
) -> list[SidePick]:
    """The recommendations on the sides' points of ``games``.

    As :func:`merge`: ``calls`` gives each rule's records by game, those on game totals
    among them, and with ``recorded`` only the bets recorded then are given.
    """
    picks: list[SidePick] = []
    for game in games:
        rows = {
            side: {model: calls.get(model.rule_of(side), {}).get(game) for model in MODELS}
            for side in SIDES
        }
        first = {
            side: next((model for model in MODELS if _bet(found[model])), None)
            for side, found in rows.items()
        }
        totals = [
            f"{row['label']}（{name}）"
            for rule, name in TOTAL_RULES.items()
            if _bet(row := calls.get(rule, {}).get(game))
        ]
        for side, facing in zip(SIDES, reversed(SIDES)):
            by, other = first[side], first[facing]
            if by is None:
                continue
            row = rows[side][by]
            assert row is not None
            if recorded not in (None, row["taken_at"]):
                continue
            alike = [*totals, *([rows[facing][other]["label"]] if other is not None else [])]
            same = [bet for bet in alike if _direction(bet) == _direction(row["label"])]
            picks.append(
                SidePick(
                    game,
                    _start(row),
                    side,
                    by,
                    row["label"],
                    row["best_ask"],
                    row["fair"],
                    row["stake"],
                    row["polymarket"],
                    row["model"],
                    {model: found for model, found in rows[side].items() if model is not by},
                    same[0] if same else None,
                )
            )
    picks.sort(key=lambda p: (p.start, p.game, SIDES.index(p.side)))
    return picks


def _why_side(pick: SidePick) -> str:
    """Which models bought a side, and their numbers."""
    bought, rest = [pick.by], []
    for model, row in pick.others.items():
        if row is None:
            rest.append(f"{model.name}没记")
        elif not _bet(row):
            rest.append(f"{model.name}没下（{row['note']}）")
        elif _direction(row["label"]) == _direction(pick.label):
            bought.append(model)
            if row["label"] != pick.label:
                rest.append(f"{model.name}买的是 {row['label']}")
        else:
            rest.append(f"{model.name}相反，买了 {row['label']}")
    names = "、".join(model.name for model in MODELS if model in bought)
    text = "，".join([f"{names}都买" if len(bought) > 1 else f"只有{names}买", *rest])
    # The own model's points before moving them are the player model's.
    who = pick.by.name if pick.by is FORM else PLAYERS.name
    text += f"；{who}算这队 {pick.model:.1f} 分，Polymarket 算 {pick.polymarket:.1f} 分"
    if pick.twin is not None:
        gap = "" if pick.twin.endswith("）") else " "
        text += f"；和 {pick.twin}{gap}是同一个判断，只选一笔"
    return text


def sides_markdown(picks: list[SidePick], tz: tzinfo) -> str:
    """The section's part on team totals."""
    lines = [
        SIDES_HEADING,
        "",
        "自建模型、新算法、球员模型里有一个在这队下注，就是一条推荐，每队最多一条，最后一栏写明是哪几个模型。"
        "线、公平概率和金额依次取自建模型、新算法、球员模型里第一个下注的；球员模型不往 Polymarket 收缩，"
        "只有它买的，公平概率和金额都偏大。三个模型的数大半是同一组，都买只说明差得多，不是多一份证据。"
        "同一场的全场大小分和两队的单队大小分，方向一样的是同一个判断，要跟只选一笔，金额不相加。",
        "",
    ]
    if not picks:
        return "\n".join([*lines, "这次新记录的球队里没有推荐。"])
    lines += [f"这次新记录的球队里有 {len(picks)} 条推荐：", ""]
    rows = [
        [
            _slug_matchup(p.game),
            f"{p.start.astimezone(tz):%m-%d %H:%M}",
            _slug_matchup(p.game).split(" @ ")[SIDES.index(p.side)],
            p.label,
            f"{p.ask:.2f}",
            f"{p.fair:.1%}",
            f"{p.stake:.2f}",
            _why_side(p),
        ]
        for p in picks
    ]
    return "\n".join(
        lines
        + _table(
            ["比赛", "开赛", "球队", "推荐", "卖价", "公平概率", "金额（美元）", "哪个模型"], rows
        )
    )


def section(store: Any, taken_at: datetime, tz: tzinfo) -> str | None:
    """The section for the games this scan recorded, or None when it recorded none."""
    rules = (*OWN_RULES.values(), *PLAYER_RULES.values())
    calls = {rule: store.totals_b_calls(rule) for rule in {*rules, *TOTAL_RULES, *TEAM_RULES}}
    stamp = taken_at.astimezone(timezone.utc).isoformat(timespec="seconds")

    def recorded(among: Iterable[str]) -> list[str]:
        rows = [row for rule in among for row in calls[rule].values()]
        return sorted({row["game"] for row in rows if row["taken_at"] == stamp})

    new, on_sides = recorded(rules), recorded(TEAM_RULES)
    if not new and not on_sides:
        return None
    if new:
        text = markdown(*merge(calls, new, stamp), tz)
    else:
        text = f"{HEADING}\n\n**只记录，不是下注建议。** 这次没有新记录让分和总分，只新记录了单队大小分。"
    if on_sides:
        text += "\n\n" + sides_markdown(merge_sides(calls, on_sides, stamp), tz)
    return text


def add_to_report(text: str, section: str) -> str:
    """The scan report with the section before its first section (after the summary line)."""
    at = text.find("\n## ")
    if at < 0:
        return text.rstrip("\n") + "\n\n" + section + "\n"
    return text[:at] + "\n\n" + section + "\n" + text[at:]
