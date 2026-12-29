"""The own model's total, corrected for what it has been missing lately.

The player model rates players over three years and reads the league's scoring off the last
60 days, so it is slow to notice that a team, or the league, now plays to other totals. Its
own recent misses say so. For a game tonight

    total = the model's total
            + TEAM_SHARE   * (home side's recent miss + away side's recent miss)
            + LEAGUE_SHARE * the league's recent miss

* A miss is a finished game's points less what the model, fitted before that game, expects
  of the minutes that were played (so a player who sat out by surprise is no miss).
* A team's recent miss is the mean over its games of this season, each game back counting
  0.93 of the next (half as much after :data:`HALF_LIFE` games), as if it had
  :data:`TEAM_PRIOR` more games without a miss.
* The league's is the mean of the last 14 days', as if there were :data:`LEAGUE_PRIOR` more.

Fitted on the seasons before and tried on the next (regular season, once 200 games of the
last 60 days are in): over 2020-21 to 2026-27 so far the total was 18.14 points off the
result instead of 18.32, closer in each of the six full seasons and further in the first 114
games of this one (``docs/preregistration/own-total-form.md``). The same done to the margin
gained nothing and is not used.

The rule records every game beside ``own-total``, which stays exactly as it was registered;
only the total differs. Paper only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, Mapping, MutableMapping, Sequence

from .liveplayers import SCORING_HOUR
from .ownmodel import Own
from .playermodel import RESULT_DELAY, expected_points

#: The rule the calls are kept under, and the name its kept expectations go by: any change
#: to a number below, or to what the misses are measured from, gets a new one of both.
RULE = "own-total-form"
VERSION = "form-1"
RULES = {"total": RULE}

TEAM_SHARE = 0.36
LEAGUE_SHARE = 0.30
HALF_LIFE = 10.0
TEAM_PRIOR = 4.0
LEAGUE_DAYS = 14
LEAGUE_PRIOR = 20.0
#: How far back misses are read. Longer adds nothing: a game from before counts 1% or less.
LOOKBACK = timedelta(days=60)
#: Fewest finished games in that time: before that the correction was never tried.
MIN_GAMES = 200
#: The ratings a miss is measured from are fitted every so many days, as in the trial.
FIT_DAYS = 3
REGULAR_SEASON = 2
_DAY_SHIFT = timedelta(hours=8)

HEADING = "### 总分新算法：加上近期状态（只记录，不建议下注）"
REVIEW_HEADING = "## 总分新算法（加近期状态）模拟盘的成绩（只记录，不建议下注）"
COMPARISON_HEADING = "## 总分新算法和原来的比（不属于登记的检验）"


@dataclass(frozen=True)
class Miss:
    """How far one finished game's total was from what the model expected of it."""

    day: date
    season: int
    home: str
    away: str
    points: float


def us_day(start: datetime) -> date:
    return (start - _DAY_SHIFT).date()


def _fitted_at(start: datetime) -> datetime:
    """The moment whose ratings a game is measured from: a fit day's hour, before the game."""
    at = start.astimezone(timezone.utc).replace(hour=SCORING_HOUR, minute=0, second=0, microsecond=0)
    if at > start:
        at -= timedelta(days=1)
    return at - timedelta(days=at.toordinal() % FIT_DAYS)


def misses(context: Any, moment: datetime, kept: MutableMapping[str, float]) -> list[Miss]:
    """The misses of the games finished by ``moment``, at most :data:`LOOKBACK` ago.

    ``kept`` holds the totals the model expected, by game: those not in it are worked out
    and put there."""
    history = context.history
    until = moment - RESULT_DELAY
    recent = {
        index: game
        for index, game in enumerate(history.games)
        if until - LOOKBACK <= game.start < until
    }
    due = {index for index, game in recent.items() if game.espn_id not in kept}
    played: dict[int, dict[str, dict[str, float]]] = {index: {} for index in due}
    for index, player, team, minutes in zip(
        history.box_game, history.box_player, history.box_team, history.box_minutes
    ):
        if int(index) in due:
            played[int(index)].setdefault(team, {})[history.players[int(player)]] = float(minutes)
    out = []
    for index, game in recent.items():
        if index in due:
            home, away = (played[index].get(team) for team in (game.home, game.away))
            if not home or not away:
                continue  # no box score to measure it by
            ratings = context.scoring(_fitted_at(game.start))
            points = expected_points(ratings, home, away, neutral=game.neutral)
            kept[game.espn_id] = float(sum(points) + ratings.overtime)
        total = game.home_score + game.away_score
        out.append(
            Miss(us_day(game.start), game.season, game.home, game.away, total - kept[game.espn_id])
        )
    return out


def shift(found: Sequence[Miss], home: str, away: str, day: date, season: int) -> float | None:
    """Points to add to the model's total of a game on ``day``; None when too few are known.

    Only games of earlier US days count, as in the trial."""
    before = sorted((m for m in found if m.day < day), key=lambda m: m.day)
    if len(before) < MIN_GAMES:
        return None

    def recent(team: str) -> float:
        total, weight, factor = 0.0, 0.0, 0.5 ** (1.0 / HALF_LIFE)
        for miss in before:
            if miss.season == season and team in (miss.home, miss.away):
                total, weight = total * factor + miss.points, weight * factor + 1.0
        return total / (weight + TEAM_PRIOR)

    lately = [m.points for m in before if (day - m.day).days <= LEAGUE_DAYS]
    league = sum(lately) / (len(lately) + LEAGUE_PRIOR)
    return TEAM_SHARE * (recent(home) + recent(away)) + LEAGUE_SHARE * league


def corrected(own: Own, found: Sequence[Miss], game: Any) -> Own | str:
    """Our model of ``game`` with its total corrected, or why it is not."""
    if game.season_type != REGULAR_SEASON:
        return "只用于常规赛"
    points = shift(found, game.home, game.away, us_day(game.start), game.season)
    if points is None:
        return f"最近 {LOOKBACK.days} 天打完的比赛不到 {MIN_GAMES} 场"
    return replace(own, total=own.total + points)


def markdown(
    calls: Sequence[Any],
    earlier: Mapping[str, Mapping[str, Any]],
    before: Mapping[str, float],
    *,
    problem: str | None = None,
) -> str:
    """The scan report's section: the new calls. ``before`` is the uncorrected total by game."""
    from .ownmodel import _zh

    out = [HEADING, ""]
    if problem is not None:
        return "\n".join([*out, f"这次没记：{problem}。"])
    if calls:
        out += [
            "| 比赛 | Polymarket | 原来的算法 | 加上近期状态 | 公平值 | 模拟买入 | 卖价 | 公平概率 | 金额（美元） |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in calls:
            ask = chance = stake = "—"
            if c.bet is not None:
                ask, stake = f"{c.bet.quote.book.best_ask:.2f}", f"{c.bet.stake:.2f}"
                chance = f"{c.bet.final_prob:.3f}"
            out.append(
                f"| {_zh(c.game.away)} @ {_zh(c.game.home)} | {c.polymarket:.1f} "
                f"| {before.get(c.game.slug, float('nan')):.1f} | {c.model:.1f} | {c.fair:.1f} "
                f"| {c.bet.quote.label if c.bet is not None else c.note} "
                f"| {ask} | {chance} | {stake} |"
            )
    else:
        out.append("这次没有新记录的比赛。")
    if earlier:
        out += ["", f"之前已记录 {len(earlier)} 场（每场只记一次）。"]
    out += [
        "",
        "和上面的自建模型总分规则只差一处：模型的总分先按两队最近几场和联盟最近两周偏了多少修正。"
        "上面那条规则照登记的继续记，两条一起比。",
    ]
    return "\n".join(out)


def results_markdown(
    store: Any, tz: tzinfo, *, rule: str = RULE, kind: str = "total", heading: str = REVIEW_HEADING
) -> str | None:
    """The review's section on the rule: each bet with its closing price and result.

    ``rule``, ``kind`` and ``heading`` name another rule's (:mod:`nbapoly.spreadform`)."""
    from .ownmodel import logged_bets
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    calls = store.totals_b_calls(rule)
    if not calls:
        return None
    out = [heading, ""]
    logged = logged_bets(calls, kind)
    if not logged:
        return "\n".join([*out, f"记录了 {len(calls)} 场，还没有模拟下注。"])
    settled = _settle(store, logged, _finals(store), _Closing(store))
    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    out += _table(header, _bet_rows(settled, tz, held=False))
    summary = f"记录了 {len(calls)} 场，其中 {len(logged)} 场记了模拟下注。"
    return "\n".join([*out, "", summary + _bets_summary(settled)])


def comparison_markdown(
    store: Any,
    *,
    simulations: int = 100_000,
    rule: str = RULE,
    kind: str = "total",
    heading: str = COMPARISON_HEADING,
    name: str = "加近期状态",
    until: date | None = None,
) -> str | None:
    """Old total against new on the games both rules recorded in the same scan, so against
    the same line: which one the closing line and the result went toward. Not part of the
    registered check.

    ``rule``, ``kind``, ``heading`` and ``name`` are another new rule's, compared with the own
    model's of the kind (:mod:`nbapoly.spreadform`); ``until`` is the last US game day taken."""
    from .ownmodel import _KIND_ZH, check_rows, misses as misses_of, movement_slope, results_slope

    new = {row.game: row for row in check_rows(store, kind, rule=rule, simulations=simulations)}
    if not new:
        return None
    old = {row.game: row for row in check_rows(store, kind, simulations=simulations)}
    both = sorted(
        g
        for g in set(old) & set(new)
        if old[g].taken_at == new[g].taken_at and (until is None or new[g].day <= until)
    )
    out = [
        heading,
        "",
        f"两条规则在同一次扫描里都记了的 {len(both)} 场。斜率是 Polymarket 的{_KIND_ZH[kind]}到收盘、到赛果往模型那边走了差距的多少。",
        "",
        "| 算法 | 到收盘的斜率 | 到赛果的斜率 | 模型离赛果（分） |",
        "|---|---|---|---|",
    ]

    def cell(slope: Any) -> str:
        return "—" if slope is None else f"{slope.slope:+.3f} ± {slope.error:.3f}（{slope.games} 场）"

    for called, rows in (("原来的", old), (name, new)):
        used = [rows[game] for game in both]
        missed = misses_of(used, kind)
        off = "—" if missed is None else f"{missed[3]:.2f}"
        out.append(f"| {called} | {cell(movement_slope(used))} | {cell(results_slope(used))} | {off} |")
    return "\n".join(out)
