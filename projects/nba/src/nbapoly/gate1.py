"""Gate 1: how far the game model lands from the closing line, as ``docs/preregistration/gate1.md`` registers it.

Three steps, each its own function, run in this order:

1. :func:`audit_lines` checks each season's sportsbook lines (two providers that
   give both a spread and a total must agree to within 1.0 and 1.5 points,
   root mean square) and decides which seasons are scored.
2. :func:`tune` picks the model's few settings on 2016-17 alone, among
   candidates listed in advance.
3. :func:`evaluate` runs the model with those settings over every season and
   scores 2017-18 onward against the closing line and the results, next to the
   first version (team model plus line-ups) on the same games.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from datetime import date
from typing import Callable, Iterable, Mapping, Sequence

from .backtest import OVERTIME_POINTS, _lineups
from .espn import EspnGame, PlayerBox
from .gamemodel import (
    Closing,
    GameRow,
    HistoryData,
    ModelSettings,
    Prediction,
    lineup_known,
    rms,
    run,
)
from .players import PlayerSettings, margin_effect, total_effect
from .ratings import Forecast, walk_forward

#: Seasons whose lines are checked; later ones have DraftKings' closing line.
AUDITED = range(2016, 2024)
DRAFTKINGS_FROM = 2026
NO_LINES = (2024, 2025)
SPREAD_AGREEMENT = 1.0
TOTAL_AGREEMENT = 1.5
COVERAGE = 0.9
#: Added before any model run (see the amendment in the registration): numbers
#: outside these bounds are holes in the data, two lines of one game this far
#: apart are not both closing lines, and a season may lose this share of its
#: games to such conflicts and still be scored.
PLAUSIBLE_TOTAL = (150.0, 300.0)
PLAUSIBLE_SPREAD = 30.0
SPREAD_CONFLICT = 3.0
TOTAL_CONFLICT = 6.0
MAX_CONFLICTS = 0.05
TUNING_SEASON = 2017
FIRST_SCORED = 2018
WARMUP = 60
MARGIN_BAR = 2.4
TOTAL_BAR = 3.5
#: The last game day in this gate; later games are kept for validation.
LAST_DAY = date(2026, 12, 6)


@dataclass(frozen=True)
class ProviderCheck:
    provider: str
    games: int
    margin_error: float  # root mean square against the result
    total_error: float


@dataclass(frozen=True)
class PairGap:
    """How far two providers' numbers lie apart, root mean square, on the games kept."""

    first: str
    second: str
    games: int
    spread_gap: float
    total_gap: float

    @property
    def agree(self) -> bool:
        return self.spread_gap <= SPREAD_AGREEMENT and self.total_gap <= TOTAL_AGREEMENT


@dataclass(frozen=True)
class SeasonAudit:
    season: int
    games: int
    providers: tuple[ProviderCheck, ...]  # those giving both numbers for 90% of games
    pairs: tuple[PairGap, ...]
    #: Games dropped because two providers' numbers were too far apart to trust either.
    conflicts: int
    scored: bool
    reason: str


def _complete(lines: Mapping[str, tuple], provider: str) -> tuple[float, float] | None:
    """A provider's spread and total for a game, if it gave both and both are plausible."""
    entry = lines.get(provider)
    if entry is None or entry[0] is None or entry[1] is None:
        return None
    spread, total = float(entry[0]), float(entry[1])
    low, high = PLAUSIBLE_TOTAL
    if not low <= total <= high or abs(spread) > PLAUSIBLE_SPREAD:
        return None  # a total of 0 and the like: a hole in the data, not a line
    return spread, total


def _conflict(values: Sequence[tuple[float, float]]) -> bool:
    """Whether any two of a game's lines are too far apart to trust either."""
    if len(values) < 2:
        return False
    spreads = [v[0] for v in values]
    totals = [v[1] for v in values]
    return (
        max(spreads) - min(spreads) > SPREAD_CONFLICT or max(totals) - min(totals) > TOTAL_CONFLICT
    )


def audit_lines(data: HistoryData) -> list[SeasonAudit]:
    """Check each season's lines by the registered rule (as amended); no model is involved."""
    by_season: dict[int, list[GameRow]] = {}
    for game in data.games:
        by_season.setdefault(game.season, []).append(game)
    out = []
    for season in AUDITED:
        games = by_season.get(season, [])
        if not games:
            continue
        names = sorted({p for g in games for p in data.lines.get(g.espn_id, {})})
        usable = []
        for name in names:
            pairs = [(g, _complete(data.lines.get(g.espn_id, {}), name)) for g in games]
            pairs = [(g, line) for g, line in pairs if line is not None]
            if len(pairs) < COVERAGE * len(games):
                continue
            usable.append(
                ProviderCheck(
                    provider=name,
                    games=len(pairs),
                    margin_error=rms(
                        (g.home_score - g.away_score) + spread for g, (spread, _) in pairs
                    ),
                    total_error=rms(
                        (g.home_score + g.away_score) - total for g, (_, total) in pairs
                    ),
                )
            )
        chosen = [p.provider for p in usable]
        if len(chosen) < 2:
            out.append(SeasonAudit(season, len(games), tuple(usable), (), 0, False,
                                   f"只有 {len(chosen)} 个来源同时给出让分和总分"))  # fmt: skip
            continue
        kept: list[dict[str, tuple[float, float] | None]] = []
        conflicts = 0
        for game in games:
            lines = data.lines.get(game.espn_id, {})
            values = {name: _complete(lines, name) for name in chosen}
            if _conflict([v for v in values.values() if v is not None]):
                conflicts += 1
            else:
                kept.append(values)
        gaps = []
        for first, second in itertools.combinations(chosen, 2):
            both = [(v[first], v[second]) for v in kept if v[first] and v[second]]
            gaps.append(
                PairGap(
                    first,
                    second,
                    len(both),
                    rms(a[0] - b[0] for a, b in both),  # type: ignore[index]
                    rms(a[1] - b[1] for a, b in both),  # type: ignore[index]
                )
            )
        agree = all(gap.agree for gap in gaps)
        few = conflicts <= MAX_CONFLICTS * len(games)
        if not agree:
            reason = "来源之间相差太多"
        elif not few:
            reason = f"相互矛盾、剔除的比赛超过 {MAX_CONFLICTS:.0%}"
        else:
            reason = f"{len(chosen)} 个来源一致"
            if season < FIRST_SCORED:
                reason += "（这一季不在评分范围）"
        scored = agree and few and season >= FIRST_SCORED
        out.append(
            SeasonAudit(season, len(games), tuple(usable), tuple(gaps), conflicts, scored, reason)
        )
    return out


def closing_lines(data: HistoryData, audit: Sequence[SeasonAudit]) -> dict[str, Closing]:
    """The line each game is fitted to: DraftKings' close from 2025-26, else the mean of the audited providers.

    Seasons that fail the audit still give lines to learn from (the mean of
    whatever providers give both numbers); they are only kept out of the score.
    A game whose lines contradict each other has none.
    """
    chosen = {a.season: [p.provider for p in a.providers] for a in audit}
    out: dict[str, Closing] = {}
    for game in data.games:
        lines = data.lines.get(game.espn_id, {})
        if game.season >= DRAFTKINGS_FROM:
            line = _complete(lines, "DraftKings")
            if line is not None:
                out[game.espn_id] = Closing(*line)
            continue
        providers = chosen.get(game.season) or [p for p in lines if _complete(lines, p)]
        values = [line for p in providers if (line := _complete(lines, p)) is not None]
        if values and not _conflict(values):
            out[game.espn_id] = Closing(
                sum(v[0] for v in values) / len(values), sum(v[1] for v in values) / len(values)
            )
    return out


def scored_games(
    data: HistoryData, audit: Sequence[SeasonAudit], closing: Mapping[str, Closing]
) -> list[GameRow]:
    """Games that count for the gate: scored seasons, without each season's first 60 games.

    Nothing after :data:`LAST_DAY` counts; those games are kept for validation.
    """
    return games_of(data, {a.season for a in audit if a.scored}, closing)


def games_of(
    data: HistoryData, seasons: Iterable[int], closing: Mapping[str, Closing]
) -> list[GameRow]:
    """These seasons and every DraftKings one, each without its first 60 games, up to the last day."""
    approved = set(seasons) | {s for s in {g.season for g in data.games} if s >= DRAFTKINGS_FROM}
    by_season: dict[int, list[GameRow]] = {}
    for game in data.games:
        by_season.setdefault(game.season, []).append(game)
    out = []
    for season in sorted(approved):
        games = sorted(by_season.get(season, []), key=lambda g: (g.start, g.espn_id))
        out += [
            g
            for g in games[WARMUP:]
            if g.espn_id in closing and g.day <= LAST_DAY and lineup_known(data, g)
        ]
    return out


def original_rule_seasons(data: HistoryData) -> set[int]:
    """The seasons the audit as first registered would have scored; for comparison only.

    Exactly two providers giving both numbers for 90% of games, whatever the
    numbers, within 1.0 and 1.5 points of each other over all their games.
    """

    def both(lines: Mapping[str, tuple], provider: str) -> tuple[float, float] | None:
        entry = lines.get(provider)
        if entry is None or entry[0] is None or entry[1] is None:
            return None
        return float(entry[0]), float(entry[1])

    out = set()
    for season, games in by_season(data.games).items():
        if season not in AUDITED or season < FIRST_SCORED:
            continue
        lines = [data.lines.get(g.espn_id, {}) for g in games]
        names = sorted({p for entry in lines for p in entry})
        usable = [n for n in names if sum(1 for e in lines if both(e, n)) >= COVERAGE * len(games)]
        if len(usable) != 2:
            continue
        pairs = [(both(e, usable[0]), both(e, usable[1])) for e in lines]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        if (
            rms(a[0] - b[0] for a, b in pairs) <= SPREAD_AGREEMENT
            and rms(a[1] - b[1] for a, b in pairs) <= TOTAL_AGREEMENT
        ):
            out.add(season)
    return out


# --- the first version on the same games -----------------------------------


def v1_forecasts(
    data: HistoryData, boxes: Mapping[str, Sequence[PlayerBox]]
) -> dict[str, tuple[float, float]]:
    """The first version's margin and total for every game: team model plus line-ups.

    Same as ``backtest.py``: the team ratings walk forward over all seasons, and
    each season's line-up adjustment starts afresh with what that season's
    earlier box scores showed.
    """
    games = [_espn_game(g) for g in data.games]
    forecasts = walk_forward(games)
    by_season: dict[int, list[Forecast]] = {}
    for forecast in forecasts:
        by_season.setdefault(forecast.game.season, []).append(forecast)
    out: dict[str, tuple[float, float]] = {}
    for season_forecasts in by_season.values():
        shifts = _lineups(season_forecasts, boxes, PlayerSettings())
        for f in season_forecasts:
            margin, total = f.margin, f.total
            if f.game.espn_id in shifts:
                home, away, usual = shifts[f.game.espn_id]
                margin += margin_effect(home, away)
                total += total_effect(home, away) - usual
            out[f.game.espn_id] = (margin, total + OVERTIME_POINTS)
    return out


def _espn_game(game: GameRow) -> EspnGame:
    return EspnGame(
        espn_id=game.espn_id, start=game.start, season=game.season,
        season_type=game.season_type, home=game.home, away=game.away, neutral=game.neutral,
        status="STATUS_FINAL", completed=True, home_score=game.home_score,
        away_score=game.away_score, home_regulation=game.home_regulation,
        away_regulation=game.away_regulation, periods=game.periods,
    )  # fmt: skip


def v1_boxes(path) -> dict[str, list[PlayerBox]]:
    """Player lines in the first version's shape, from the history database."""
    from .historydb import HistoryDB

    out: dict[str, list[PlayerBox]] = {}
    with HistoryDB(path) as history:
        empty = {
            row[0]
            for row in history.db.execute(
                "SELECT espn_id FROM player_box GROUP BY espn_id HAVING MAX(played) = 0"
            )
        }
        for row in history.db.execute(
            "SELECT espn_id, team, athlete_id, name, starter, played, reason, minutes, pts, fga,"
            " fta, oreb + dreb, ast, tov, plus_minus FROM player_box"
        ):
            espn_id, team, athlete, name, starter, played, reason = row[:7]
            if espn_id in empty:
                continue  # an empty box score is no box score, for v1 as for v2
            stats = row[7:]
            line = PlayerBox(team=team, athlete_id=athlete, name=name, starter=bool(starter),
                             played=bool(played), reason=reason)  # fmt: skip
            if played:
                line = replace(
                    line, minutes=float(stats[0]), points=int(stats[1]), fga=int(stats[2]),
                    fta=int(stats[3]), reb=int(stats[4]), ast=int(stats[5]), tov=int(stats[6]),
                    plus_minus=int(stats[7]),
                )  # fmt: skip
            out.setdefault(espn_id, []).append(line)
    return out


# --- scoring ----------------------------------------------------------------


@dataclass(frozen=True)
class Score:
    games: int
    margin_to_line: float
    total_to_line: float
    margin_to_result: float
    total_to_result: float
    v1_margin_to_result: float
    v1_total_to_result: float
    v1_margin_to_line: float
    v1_total_to_line: float


def score(
    games: Sequence[GameRow],
    predictions: Mapping[str, Prediction],
    closing: Mapping[str, Closing],
    v1: Mapping[str, tuple[float, float]] | None = None,
) -> Score:
    rows = [g for g in games if g.espn_id in predictions and (v1 is None or g.espn_id in v1)]
    p = [predictions[g.espn_id] for g in rows]
    c = [closing[g.espn_id] for g in rows]
    actual_m = [g.home_score - g.away_score for g in rows]
    actual_t = [g.home_score + g.away_score for g in rows]
    nan = float("nan")
    v1_rows = [v1[g.espn_id] for g in rows] if v1 is not None else None
    return Score(
        games=len(rows),
        margin_to_line=rms(x.margin - y.margin for x, y in zip(p, c)),
        total_to_line=rms(x.total - y.total for x, y in zip(p, c)),
        margin_to_result=rms(x.margin - a for x, a in zip(p, actual_m)),
        total_to_result=rms(x.total - a for x, a in zip(p, actual_t)),
        v1_margin_to_result=rms(m - a for (m, _), a in zip(v1_rows, actual_m)) if v1_rows else nan,
        v1_total_to_result=rms(t - a for (_, t), a in zip(v1_rows, actual_t)) if v1_rows else nan,
        v1_margin_to_line=rms(m - y.margin for (m, _), y in zip(v1_rows, c)) if v1_rows else nan,
        v1_total_to_line=rms(t - y.total for (_, t), y in zip(v1_rows, c)) if v1_rows else nan,
    )


# --- tuning -----------------------------------------------------------------

#: The candidates, listed before tuning began.
GRID: dict[str, tuple[float, ...]] = {
    "player_half_life": (20.0, 40.0, 80.0),
    "prior_poss": (500.0, 1500.0),
    "ridge": (10.0, 1000.0),
    "team_half_life": (10.0, 25.0),
}


@dataclass(frozen=True)
class Trial:
    settings: ModelSettings
    margin: float
    total: float

    @property
    def objective(self) -> float:
        return self.margin / MARGIN_BAR + self.total / TOTAL_BAR


def tuning_games(data: HistoryData, closing: Mapping[str, Closing]) -> list[GameRow]:
    """2016-17 without its first 60 games: the only games the settings are chosen on."""
    games = sorted(
        (g for g in data.games if g.season == TUNING_SEASON), key=lambda g: (g.start, g.espn_id)
    )
    return [g for g in games[WARMUP:] if g.espn_id in closing and lineup_known(data, g)]


def tune(
    data: HistoryData,
    closing: Mapping[str, Closing],
    base: ModelSettings = ModelSettings(),
    grid: Mapping[str, Sequence[float]] = GRID,
    *,
    progress: Callable[[Trial, int, int], None] | None = None,
) -> list[Trial]:
    """Every candidate's distance to the 2016-17 closing lines, best first.

    The model runs only up to the last day of 2016-17, so nothing later is seen.
    """
    games = tuning_games(data, closing)
    if not games:
        raise ValueError("no 2016-17 games with a closing line to tune on")
    end = max(g.day for g in games)
    names = list(grid)
    combos = list(itertools.product(*(grid[name] for name in names)))
    trials = []
    for done, values in enumerate(combos, 1):
        settings = replace(base, **dict(zip(names, values)))
        predictions = {p.game.espn_id: p for p in run(data, closing, settings, until=end)}
        result = score(games, predictions, closing)
        trials.append(Trial(settings, result.margin_to_line, result.total_to_line))
        if progress is not None:
            progress(trials[-1], done, len(combos))
    return sorted(trials, key=lambda t: t.objective)


# --- evaluation ---------------------------------------------------------------


@dataclass(frozen=True)
class Evaluation:
    settings: ModelSettings
    overall: Score
    seasons: dict[int, Score]
    #: For comparison: the score on the seasons the audit as first registered would have kept.
    original_seasons: tuple[int, ...] = ()
    original: Score | None = None

    @property
    def verdict(self) -> tuple[bool, bool]:
        return passes(self.overall)


def evaluate(
    data: HistoryData,
    closing: Mapping[str, Closing],
    audit: Sequence[SeasonAudit],
    settings: ModelSettings,
    v1: Mapping[str, tuple[float, float]],
) -> Evaluation:
    """Run the model over every season up to :data:`LAST_DAY` and score 2017-18 onward."""
    predictions = {p.game.espn_id: p for p in run(data, closing, settings, until=LAST_DAY)}
    games = [g for g in scored_games(data, audit, closing) if g.season >= FIRST_SCORED]
    original = original_rule_seasons(data)
    original_games = [g for g in games_of(data, original, closing) if g.season >= FIRST_SCORED]
    return Evaluation(
        settings=settings,
        overall=score(games, predictions, closing, v1),
        seasons={
            season: score(group, predictions, closing, v1)
            for season, group in sorted(by_season(games).items())
        },
        original_seasons=tuple(sorted({g.season for g in original_games})),
        original=score(original_games, predictions, closing, v1) if original_games else None,
    )


def by_season(games: Sequence[GameRow]) -> dict[int, list[GameRow]]:
    out: dict[int, list[GameRow]] = {}
    for game in games:
        out.setdefault(game.season, []).append(game)
    return out


def season_name(season: int) -> str:
    return f"{season - 1}-{str(season)[2:]}"


def passes(result: Score) -> tuple[bool, bool]:
    """Spread and total verdicts: near enough the line, and no worse than v1 on results."""
    margin = (
        result.margin_to_line <= MARGIN_BAR
        and result.margin_to_result <= result.v1_margin_to_result
    )
    total = (
        result.total_to_line <= TOTAL_BAR and result.total_to_result <= result.v1_total_to_result
    )
    return margin, total


# --- report -------------------------------------------------------------------

_TUNED = ("player_half_life", "prior_poss", "ridge", "team_half_life")


def audit_markdown(audit: Sequence[SeasonAudit]) -> str:
    lines = [
        "| 赛季 | 比赛 | 同时给出让分和总分、覆盖九成比赛的来源（对赛果：让分 / 总分均方根） "
        "| 来源两两之差（让分 / 总分均方根） | 相互矛盾而剔除 | 进入评分 | 说明 |",
        "| --- | ---: | --- | --- | ---: | --- | --- |",
    ]
    for a in audit:
        sources = "；".join(
            f"{p.provider} {p.games} 场（{p.margin_error:.2f} / {p.total_error:.2f}）"
            for p in a.providers
        )
        gaps = "；".join(
            f"{g.first}—{g.second} {g.games} 场（{g.spread_gap:.2f} / {g.total_gap:.2f}）"
            for g in a.pairs
        )
        lines.append(
            f"| {season_name(a.season)} | {a.games} | {sources or '无'} | {gaps or '—'} "
            f"| {a.conflicts} | {'是' if a.scored else '否'} | {a.reason} |"
        )
    return "\n".join(lines)


def trials_markdown(trials: Sequence[Trial]) -> str:
    lines = [
        "| 名次 | 球员半衰期（场） | 先验回合数 | 岭惩罚 | 球队修正半衰期（场） "
        "| 让分离收盘线 | 总分离收盘线 | 目标值 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(trials, 1):
        s = t.settings
        lines.append(
            f"| {rank} | {s.player_half_life:g} | {s.prior_poss:g} | {s.ridge:g} "
            f"| {s.team_half_life:g} | {t.margin:.3f} | {t.total:.3f} | {t.objective:.4f} |"
        )
    return "\n".join(lines)


def evaluation_markdown(result: Evaluation) -> str:
    lines = [
        "| 赛季 | 比赛 | 让分离收盘线 | 总分离收盘线 | 让分对赛果 | 第一版让分对赛果 "
        "| 总分对赛果 | 第一版总分对赛果 | 第一版让分离收盘线 | 第一版总分离收盘线 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = [(season_name(season), s) for season, s in result.seasons.items()]
    rows.append(("**合计**", result.overall))
    if result.original is not None:
        names = "、".join(season_name(season) for season in result.original_seasons)
        rows.append((f"对照：按原规则（{names}）", result.original))
    for name, s in rows:
        lines.append(
            f"| {name} | {s.games} | {s.margin_to_line:.2f} | {s.total_to_line:.2f} "
            f"| {s.margin_to_result:.2f} | {s.v1_margin_to_result:.2f} "
            f"| {s.total_to_result:.2f} | {s.v1_total_to_result:.2f} "
            f"| {s.v1_margin_to_line:.2f} | {s.v1_total_to_line:.2f} |"
        )
    return "\n".join(lines)


def verdict_markdown(result: Evaluation) -> str:
    o = result.overall
    margin, total = result.verdict
    return "\n".join(
        [
            f"- **让分{'通过' if margin else '不通过'}**：离收盘线 {o.margin_to_line:.2f} 分"
            f"（标准 ≤ {MARGIN_BAR}），对赛果 {o.margin_to_result:.2f}"
            f"（第一版 {o.v1_margin_to_result:.2f}，不能更大）。",
            f"- **总分{'通过' if total else '不通过'}**：离收盘线 {o.total_to_line:.2f} 分"
            f"（标准 ≤ {TOTAL_BAR}），对赛果 {o.total_to_result:.2f}"
            f"（第一版 {o.v1_total_to_result:.2f}，不能更大）。",
        ]
    )


def settings_text(settings: ModelSettings) -> str:
    return "，".join(f"{name} = {getattr(settings, name):g}" for name in _TUNED)
