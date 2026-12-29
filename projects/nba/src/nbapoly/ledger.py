"""Every paper bet the scans have recorded, settled, in one place: the ledger (模拟盘账本).

On 2026-12-08 Ak asked for every recommendation and paper bet to be kept so that it
can be backtested ("我需要你把推荐或者模拟盘都记录起来，方便回测"). Since 2026-12-07
every pick the scans make is a paper bet, and the scan database keeps them: each
rule's records in ``totals_b_calls`` (one per game, with or without a bet), the first
version's bets in ``bets`` and other rules' in ``rule_bets``. The weekly review settles
them rule by rule; the ledger puts all of them in one table, settled the way the review
settles them (the final score with overtime; Polymarket's closing price), and
``scripts/routine_scan.sh`` writes it again after every scheduled scan: markdown to
read, and CSV with every record, bet or not, to backtest from.

A scan run on a copy of the database records nothing here: picks are recorded only by
the scans that write to the scan database itself.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo
from typing import Any

from .livespreads import RULE as SPREADS_DK_RULE
from .liveplayers import RULE as PLAYERS_RULE
from .livetotals import RULE as TOTALS_RULE
from .newsmargin import RULE as NEWS_SPREAD_RULE
from .ownmodel import SPREAD_RULE as OWN_SPREAD_RULE
from .ownmodel import TOTAL_RULE as OWN_TOTAL_RULE
from .playertotals import RULE as PLAYERS_TOTAL_RULE
from .recentform import RULE as FORM_TOTAL_RULE
from .report import STAND_IN_MARK, _slug_matchup, _table
from .review import SettledBet, _Closing, _finals, _settle
from .spreadform import RULE as FORM_SPREAD_RULE
from .store import LoggedBet
from .teamtotals import KIND as TEAM_TOTAL
from .teamtotals import RULES as TEAM_RULES
from .withplayers import SPREADS_RULE as SPREADS_PLAYERS_RULE
from .withplayers import TOTALS_RULE as TOTALS_PLAYERS_RULE

#: The first rule of totals model B, its advice withdrawn on 2026-12-06 (``nbapoly.store``).
WITHDRAWN_RULE = "withdrawn"
#: What the first version's own bets (the ``bets`` table) are filed under here.
FIRST_RULE = "first"
STOPPED = "2026-12-08 停"
#: Each rule's name, whether it still records, and the kind of line it bets; in this order.
#: A model's team totals are kept under a rule for each side (``nbapoly.teamtotals``), which
#: go by one name and are counted together.
RULES: dict[str, tuple[str, str, str]] = {
    OWN_SPREAD_RULE: ("自建模型·让分", "在记", "spread"),
    OWN_TOTAL_RULE: ("自建模型·总分", "在记", "total"),
    FORM_TOTAL_RULE: ("自建模型·总分（加近期状态）", "在记", "total"),
    FORM_SPREAD_RULE: ("自建模型·让分（新算法）", "在记", "spread"),
    NEWS_SPREAD_RULE: ("自建模型·让分（加新闻）", "在记", "spread"),
    PLAYERS_RULE: ("球员模型·让分", "在记", "spread"),
    PLAYERS_TOTAL_RULE: ("球员模型·总分", "在记", "total"),
    **{rule: (model.ledger, "在记", TEAM_TOTAL) for rule, model in TEAM_RULES.items()},
    TOTALS_RULE: ("总分新模型", STOPPED, "total"),
    TOTALS_PLAYERS_RULE: ("总分新模型＋球员模型", STOPPED, "total"),
    SPREADS_DK_RULE: ("让分跟 DraftKings", STOPPED, "spread"),
    SPREADS_PLAYERS_RULE: ("让分跟 DraftKings＋球员模型", STOPPED, "spread"),
    WITHDRAWN_RULE: ("总分新模型的实时建议", "2026-12-06 撤回", "total"),
    FIRST_RULE: ("第一版", STOPPED, ""),
}
HEADING = "# 模拟盘账本（只记录，不是下注建议）"
#: Where the scheduled scans keep it, beside their reports.
NAME = "模拟盘账本"


@dataclass(frozen=True)
class Line:
    """A rule's record of a game: what it read then, and its bet if it made one."""

    rule: str
    game: str  # Polymarket's game slug
    taken_at: datetime
    start: datetime | None
    note: str = ""  # what was bought, or why nothing was
    polymarket: float | None = None  # the rule's reading of Polymarket's line then
    model: float | None = None  # the line the rule set against it
    settled: SettledBet | None = None  # the bet with its close and result; None without a bet
    #: The final score, (home, away), overtime included; None until the game is final.
    score: tuple[int, int] | None = None
    #: What a share paid on Polymarket, when no final score came to settle the bet by.
    paid: float | None = None

    @property
    def bet(self) -> LoggedBet | None:
        return None if self.settled is None else self.settled.bet

    @property
    def result(self) -> str:
        """赢, 输, 走 (a push: the stake comes back) or 五五开 (the game was called off and
        Polymarket paid half a dollar a share); 未赛 until final; empty without a bet."""
        if self.settled is None:
            return ""
        if self.paid is not None:
            return {1.0: "赢", 0.0: "输", 0.5: "五五开"}.get(self.paid, f"付 {self.paid:g}")
        if self.score is None:
            return "未赛"
        if self.settled.won is None:
            return "走"
        return "赢" if self.settled.won else "输"

    @property
    def profit(self) -> float | None:
        """USDC won or lost; None without a bet or until it is settled."""
        if self.settled is None:
            return None
        if self.paid is not None:
            return self.settled.bet.shares * self.paid - self.settled.bet.stake
        if self.score is None:
            return None
        if self.settled.won is None:
            return 0.0
        bet = self.settled.bet
        return bet.shares - bet.stake if self.settled.won else -bet.stake


def lines(store: Any) -> list[Line]:
    """Every record in the scan database that the ledger shows, oldest first."""
    final, closing = _finals(store), _Closing(store)
    games: dict[str, tuple[Any, datetime]] = {}
    for market, _terms in store.all_markets():
        if market.start is not None:
            games.setdefault(market.game.slug, (market.game, market.start))

    def score(slug: str, start: datetime | None) -> tuple[int, int] | None:
        """The final score: of the start Polymarket lists now (a postponed game's new day,
        which is how Polymarket settles it), or else of the start on the record."""
        known = games.get(slug)
        if known is None:
            return None
        found = final(known[0], known[1])
        return found if found is not None or start is None else final(known[0], start)

    paid = store.payouts()
    out: list[Line] = []
    for rule in store.totals_b_rules():
        calls = store.totals_b_calls(rule)
        logged = _calls_as_bets(calls)
        by_game = {s.bet.game: s for s in _settle(store, logged, final, closing)}
        for slug, row in calls.items():
            start = _moment(row.get("start"))
            out.append(
                Line(
                    rule=rule,
                    game=slug,
                    taken_at=datetime.fromisoformat(str(row["taken_at"])),
                    start=start,
                    note=str(row.get("note") or ""),
                    polymarket=_number(row.get("polymarket")),
                    model=_number(row.get("model")),
                    settled=by_game.get(slug),
                    score=score(slug, start),
                    paid=paid.get(str(row.get("token_id"))),
                )
            )
    for rule, logged in [(FIRST_RULE, store.bets())] + [
        (rule, store.rule_bets(rule)) for rule in store.rule_bets_rules()
    ]:
        for settled in _settle(store, logged, final, closing):
            bet = settled.bet
            note = bet.label if bet.held is None else f"{bet.label}（没下：{bet.held}）"
            out.append(
                Line(
                    rule=rule,
                    game=bet.game,
                    taken_at=bet.taken_at,
                    start=settled.start,
                    note=note,
                    settled=settled,
                    score=score(bet.game, settled.start),
                    paid=paid.get(bet.token_id),
                )
            )
    return sorted(out, key=lambda line: (line.taken_at, _order(line.rule), line.game))


def unscored(store: Any, started_before: datetime) -> list[str]:
    """The tokens of the paper bets still open on games that should have ended: the start,
    as Polymarket lists it now, was before ``started_before`` and no final score came."""
    waiting = set()
    for line in lines(store):
        if line.settled is None or line.profit is not None:
            continue
        start = line.settled.start or line.start
        if start is not None and start < started_before:
            waiting.add(line.settled.bet.token_id)
    return sorted(waiting)


def _calls_as_bets(calls: Mapping[str, Mapping[str, Any]]) -> list[LoggedBet]:
    """The records with a bet, as bets are logged; oldest first."""
    out = []
    for row in calls.values():
        if not row.get("token_id"):
            continue
        shares, stake, fair = float(row["shares"]), float(row["stake"]), float(row["fair"])
        out.append(
            LoggedBet(
                token_id=str(row["token_id"]),
                taken_at=datetime.fromisoformat(str(row["taken_at"])),
                game=str(row["game"]),
                kind="",
                label=str(row["label"]),
                model_prob=fair,
                market_prob=None,
                final_prob=fair,
                shares=shares,
                stake=stake,
                avg_price=float(row["avg_price"]),
                cost_per_share=stake / shares if shares else 0.0,
                taker_limit=None if row.get("taker_limit") is None else float(row["taker_limit"]),
            )
        )
    return sorted(out, key=lambda bet: (bet.taken_at, bet.game))


def _moment(value: Any) -> datetime | None:
    return None if value in (None, "") else datetime.fromisoformat(str(value))


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def _order(rule: str) -> int:
    return list(RULES).index(rule) if rule in RULES else len(RULES)


def _name(rule: str) -> str:
    return RULES[rule][0] if rule in RULES else rule


def _state(rule: str) -> str:
    return RULES[rule][1] if rule in RULES else ""


def _score(line: Line) -> str:
    """The final score as the matchup is written: away first."""
    if line.score is None:
        return ""
    home, away = line.score
    return f"{away}–{home}"


def _money(value: float | None) -> str:
    return "" if value is None else f"{value:+.2f}"


def markdown(found: Sequence[Line], now: datetime, tz: tzinfo) -> str:
    """The ledger to read: each rule's totals, then every paper bet."""
    out = [
        HEADING,
        "",
        f"更新于 {now.astimezone(tz):%Y-%m-%d %H:%M}（{_zone(tz)}）。每次定时扫描之后按扫描数据库重写："
        "所有规则记下的每一笔模拟下注（2026-12-07 起扫描给的推荐都是模拟盘），按赛果（含加时）"
        "结算，并看买入成本比 Polymarket 的收盘价高还是低。回测没有证明哪条规则能赚钱，"
        "这些都只是记录。每条规则每场比赛只记一次（单队大小分是每队一次，一场两条）；"
        "没下注的记录（为什么没下）在同名的 CSV 里，CSV 也有每一笔的全部数字，回测用它。",
        "",
        "## 按规则汇总",
        "",
    ]
    header = [
        "规则", "状态", "记录（每场一条）", "模拟下注", "投入", "已赛完",
        "赢 / 输 / 走", "盈亏（美元）", "有收盘价的", "买入成本比收盘价",
    ]  # fmt: skip
    rows = []
    rules = sorted({line.rule for line in found}, key=lambda rule: (_order(rule), rule))
    named = dict.fromkeys((_name(rule), _state(rule)) for rule in rules)
    for name, state in named:
        mine = [line for line in found if (_name(line.rule), _state(line.rule)) == (name, state)]
        rows.append([name, state, *_totals(mine)])
    if len(named) > 1:
        rows.append(["合计", "", *_totals(found)])
    if rows:
        out += _table(header, rows)
    else:
        out.append("扫描数据库里还没有任何规则的记录。")
    out += ["", "## 每一笔模拟下注", ""]
    bets = [line for line in found if line.settled is not None]
    if not bets:
        out.append("还没有模拟下注。")
        return "\n".join(out)
    header = [
        "记录时间", "规则", "比赛", "开赛", "买入", "买入均价", "每份成本", "金额",
        "公平概率", "收盘价", "收盘价 − 成本", "比分", "结果", "盈亏（美元）",
    ]  # fmt: skip
    rows = []
    for line in bets:
        settled, bet = line.settled, line.bet
        assert settled is not None and bet is not None
        close = "" if settled.close is None else f"{settled.close:.3f}"
        if settled.close_source == "scan":
            close += STAND_IN_MARK
        beat = settled.beat_close
        rows.append(
            [
                f"{line.taken_at.astimezone(tz):%m-%d %H:%M}",
                _name(line.rule),
                _slug_matchup(line.game),
                "" if line.start is None else f"{line.start.astimezone(tz):%m-%d %H:%M}",
                line.note if bet.held is not None else bet.label,
                f"{bet.avg_price:.3f}",
                f"{bet.cost_per_share:.4f}",
                f"${bet.stake:.2f}",
                f"{bet.final_prob:.1%}",
                close,
                "" if beat is None else f"{beat * 100:+.1f} 点",
                _score(line),
                line.result,
                _money(line.profit),
            ]
        )
    out += _table(header, rows)
    out += [
        "",
        "比分是客队–主队，含加时。“每份成本”是买入均价加吃单手续费，一份赢了得 1 美元；“收盘价 − 成本”为正，"
        "说明买的时候比收盘便宜。收盘价是 Polymarket 记录里开赛前 10 分钟到前 1 分钟买卖中间价的中位数，"
        f"比赛开打后才取得到；带 {STAND_IN_MARK} 的还没取到，先用开赛前最后一次扫描的中间价代替。"
        "“五五开”是比赛取消，按 Polymarket 的结算每份拿回 0.5 美元，汇总里算在“走”一栏。",
    ]
    return "\n".join(out)


def _totals(found: Sequence[Line]) -> list[str]:
    games = {(line.rule, line.game) for line in found}
    bets = [line for line in found if line.settled is not None]
    staked = sum(line.bet.stake for line in bets if line.bet is not None)
    done = [line for line in bets if line.profit is not None]
    wins = sum(line.result == "赢" for line in done)
    losses = sum(line.result == "输" for line in done)
    pushes = len(done) - wins - losses
    closed = [
        line.settled.beat_close
        for line in bets
        if line.settled is not None and line.settled.beat_close is not None
    ]
    beat = ""
    if closed:
        mean = sum(closed) / len(closed) * 100
        beat = f"{'低' if mean >= 0 else '高'} {abs(mean):.1f} 点"
    return [
        str(len(games)),
        str(len(bets)),
        f"${staked:.2f}",
        str(len(done)),
        f"{wins} / {losses} / {pushes}" if done else "",
        _money(sum(line.profit for line in done if line.profit is not None)) if done else "",
        str(len(closed)),
        beat,
    ]


#: The CSV's columns: every record, with or without a bet.
CSV_COLUMNS = (
    "记录时间", "规则", "规则代码", "状态", "比赛", "比赛代码", "开赛",
    "Polymarket 读数", "规则的线", "说明", "买入", "token_id", "公平概率", "买入均价",
    "每份成本", "份数", "金额", "收盘价", "收盘价来源", "客队得分", "主队得分", "结果", "盈亏",
)  # fmt: skip


def csv_text(found: Sequence[Line], tz: tzinfo) -> str:
    """Every record, bet or not, one row each: for backtesting. Times in ``tz``."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for line in found:
        settled, bet = line.settled, line.bet
        close = None if settled is None else settled.close
        source = "" if settled is None or settled.close_source is None else settled.close_source
        writer.writerow(
            [
                f"{line.taken_at.astimezone(tz):%Y-%m-%d %H:%M}",
                _name(line.rule),
                line.rule,
                _state(line.rule),
                _slug_matchup(line.game),
                line.game,
                "" if line.start is None else f"{line.start.astimezone(tz):%Y-%m-%d %H:%M}",
                "" if line.polymarket is None else f"{line.polymarket:.2f}",
                "" if line.model is None else f"{line.model:.2f}",
                line.note,
                "" if bet is None else bet.label,
                "" if bet is None else bet.token_id,
                "" if bet is None else f"{bet.final_prob:.4f}",
                "" if bet is None else f"{bet.avg_price:.4f}",
                "" if bet is None else f"{bet.cost_per_share:.4f}",
                "" if bet is None else f"{bet.shares:.4f}",
                "" if bet is None else f"{bet.stake:.2f}",
                "" if close is None else f"{close:.4f}",
                {"history": "Polymarket 记录", "scan": "最后一次扫描（代替）"}.get(source, ""),
                "" if line.score is None else line.score[1],
                "" if line.score is None else line.score[0],
                line.result,
                "" if line.profit is None else f"{line.profit:.2f}",
            ]
        )
    return buffer.getvalue()


def _zone(tz: tzinfo) -> str:
    key = getattr(tz, "key", None)
    return {"Asia/Shanghai": "北京时间", "UTC": "UTC"}.get(key or "", key or str(tz))


__all__ = ["Line", "csv_text", "lines", "markdown"]
