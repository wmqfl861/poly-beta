"""The new algorithm for spreads: the home margin rated from scores cleaned of what does not last.

On 2026-12-29 Ak asked whether the new algorithm covers totals only, and for spreads to be
modelled by a new one and recommended from too ("另外新算法只包含总分么？让分盘有用新算法建模并
给推荐。"). The player model reads a player's worth off how the score moved while he was on the
floor. Part of that movement says nothing about the next game, so here it is taken out first:

* **The pull of the score.** With the same ten players, a side that leads loses ground and one
  that trails gains it: :data:`PULL` points per 100 possessions for every ten points of lead,
  less with much time left. Fitted beside the players (``controls`` of
  :func:`nbapoly.playermodel.fit_ratings`) it is no longer held against those of good teams.
* **Luck on threes.** :data:`LUCK` of the points that threes brought above what the shooters'
  own records give (:func:`three_point_luck`) comes off each stint's score.
* **With less noise to guard against** the ratings lean less on the box score
  (:data:`SETTINGS`: 2,000 possessions of zero to start from, the player model has 3,000).

The margin then is

    SCALE * (strength difference + home edge) * pace / 100 + REST * back-to-back
        + HIGHLAND at Denver or Utah + FORM * (home side's form - away side's)

where a side's **form** is how much better than the ratings expected it has been this season,
by cleaned margins, a game: the sum over its games divided by :data:`FORM_PRIOR` more games
than it has played. The ratings look back three years, and this is what they are slow to see.

Everything above was chosen on the regular seasons 2017-18 to 2024-25 and then tried once on
2025-26 and 2026-27 to 2026-12-06, 1,567 games: 13.95 points from the results (root mean
square) against the player model's 14.11, and closer to them in each of the ten seasons
(``docs/preregistration/own-spread-form.md``). It is still no better than Polymarket's own
line. So the fair value is that line moved :data:`SHARE` of the way to this margin; the rest
is as for ``own-spread``, which stays as it was registered and is recorded beside it. Paper only.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Collection, Mapping, MutableMapping, Sequence

import numpy as np

from . import ownmodel
from .historydb import PLAY_FIELDS, unpack_plays
from .liveplayers import played_days, second_night
from .ownmodel import OwnCall, OwnGame
from .playermodel import (
    BOX_STATS,
    RESULT_DELAY,
    History,
    Ratings,
    RatingSettings,
    fit_ratings,
    strength,
)
from .polymarket import Market
from .pricing import evaluate_market
from .recentform import FIT_DAYS, _fitted_at
from .recommend import Recommendation
from .recordtest import LAST_DAY, us_day
from .scan import GameScan, Scan
from .scoredist import simulate
from .snapshot import Snapshot
from .stints import period_seconds

#: The rule the calls are kept under, and the name its kept expectations go by: any change
#: to a number below, or to what the margin is made of, gets a new one of both.
RULE = "own-spread-form"
VERSION = "spread-form-1"
RULES = {"spread": RULE}

#: Points of margin per 100 possessions for every ten points the home side leads by when a
#: stint starts (at most :data:`MOST` counted), and the part of it given back with half the
#: game or more to play. As the ratings' fits put it on average.
PULL = (-9.5, 4.4)
MOST = 30.0
HALF_GAME = 24.0  # minutes
#: The share of the luck on threes that is taken out of a score.
LUCK = 0.4
#: Threes at the league's rate of the season before that every shooter's record starts with.
SHOOTER_PRIOR = 300.0
SETTINGS = RatingSettings(ridge=2000.0)

#: The margin's weights, fitted to the results of 2017-18 to 2024-25 ...
SCALE = 0.62
REST = 1.8
HIGHLAND = 1.9
FORM = 0.39
#: ... and without the form, for what a finished game was expected to be.
PLAIN_SCALE = 0.64
PLAIN_HIGHLAND = 1.8
#: Games as expected that every side's form starts with.
FORM_PRIOR = 40.0
#: Home courts a mile above the rest of the league.
HIGH_COURTS = ("den", "uta")
#: The share of the gap between this margin and Polymarket's that the fair value takes: half
#: of the slope, 0.33 +/- 0.14, of result less Polymarket on model less Polymarket when the
#: rule records (1,152 games of 2025-26 and 2026-27).
SHARE = 0.15

#: The comparison with ``own-spread`` is not worked out before its first registered check.
OPENS = LAST_DAY + timedelta(days=2)

NAME = "让分新算法"
HEADING = "## 让分新算法模拟盘（只记录，不建议下注）"
REVIEW_HEADING = "## 让分新算法模拟盘的成绩（只记录，不建议下注）"
CHECK_HEADING = "## 让分新算法和原来的比（own-spread-form.md 登记的检验看这一节）"

_PERIOD, _CLOCK, _SCORED, _SHOT, _WORTH, _WHO, _TEXT = (
    PLAY_FIELDS.index(name)
    for name in ("period", "clock", "scoring", "shooting", "attempted", "athletes", "text")
)


# --- cleaned scores ---------------------------------------------------------------------


def _shooters_rates(history: History) -> np.ndarray:
    """For each row of the box scores, how often its player should make a three that night:
    his record before the game, with :data:`SHOOTER_PRIOR` threes at the league's rate."""
    made, tried = (history.box_stats[:, BOX_STATS.index(name)] for name in ("fg3m", "fg3a"))
    season = np.array([game.season for game in history.games])[history.box_game]
    league = {}
    for s in np.unique(season):
        of_season = season == s
        league[int(s)] = float(made[of_season].sum() / max(tried[of_season].sum(), 1.0))
    start = np.array([league.get(int(s) - 1, league[int(s)]) for s in season])
    # The games are numbered in the order they were played.
    order = np.lexsort((history.box_game, history.box_player))
    player = history.box_player[order]

    def before(counts: np.ndarray) -> np.ndarray:
        out = np.empty(len(order))
        out[order] = _before(counts[order], player)
        return out

    return (before(made) + SHOOTER_PRIOR * start) / (before(tried) + SHOOTER_PRIOR)


def _before(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    """The sum of the rows before each row in its own group (rows of a group stand together)."""
    if not len(values):
        return np.zeros(0)
    first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    total = np.cumsum(values) - values
    return total - np.repeat(total[first], np.diff(np.r_[first, len(values)]))


def _is_three(play: Sequence[Any]) -> bool:
    if not play[_SHOT] or play[_WORTH] in (1, 2):
        return False
    text = str(play[_TEXT] or "").lower()
    return "free throw" not in text and (play[_WORTH] == 3 or "three point" in text)


def three_point_luck(history: History, plays: str | Path, since: datetime) -> np.ndarray:
    """For every stint, the points the home side's threes brought above what its shooters'
    records give, less the away side's; nothing for games before ``since``.

    A shot belongs to the stint its clock falls in, at a substitution to the one that ends
    there, as its points do (:mod:`nbapoly.stints`). A game with a period missing from its
    stints is left alone: there the clock does not say which stint a shot fell in.
    """
    luck = np.zeros(len(history.stint_game))
    late = [i for i, game in enumerate(history.games) if game.start >= since]
    if not late:
        return luck
    rates = _shooters_rates(history)
    rows = np.flatnonzero(history.box_game >= late[0])
    rate_of = {
        (int(history.box_game[row]), int(history.box_player[row])): float(rates[row])
        for row in rows
    }
    stints_of = _rows_by_game(history.stint_game)
    found: list[tuple[int, int, float]] = []
    with closing(sqlite3.connect(f"file:{Path(plays).resolve()}?mode=ro", uri=True)) as db:
        for index in late:
            game, stints = history.games[index], stints_of.get(index)
            if stints is None:
                continue
            ends = np.cumsum(history.stint_seconds[stints])
            if abs(ends[-1] - 60.0 * game.minutes) > 1.0:
                continue
            row = db.execute("SELECT data FROM plays WHERE espn_id = ?", (game.espn_id,)).fetchone()
            for play in unpack_plays(row[0]) if row is not None else ():
                if not _is_three(play) or not play[_WHO] or not play[_PERIOD]:
                    continue
                player = history.player_index.get(str(play[_WHO][0]), -1)
                rate = rate_of.get((index, player))
                if rate is None or play[_CLOCK] is None:
                    continue
                played = sum(period_seconds(p) for p in range(1, play[_PERIOD] + 1)) - play[_CLOCK]
                at = min(int(np.searchsorted(ends, played - 1e-6)), len(ends) - 1)
                found.append((stints.start + at, player, 3.0 * (bool(play[_SCORED]) - rate)))
    if not found:
        return luck
    at, player = (np.array([shot[i] for shot in found]) for i in (0, 1))
    home, away = (
        (five[at] == player[:, None]).any(axis=1)
        for five in (history.stint_home, history.stint_away)
    )
    points = np.array([shot[2] for shot in found]) * (home.astype(float) - away)
    return np.bincount(at, weights=points, minlength=len(luck))


def _rows_by_game(games: np.ndarray) -> dict[int, slice]:
    """Where each game's rows stand (they stand together)."""
    if not len(games):
        return {}
    first = np.flatnonzero(np.r_[True, games[1:] != games[:-1]])
    ends = np.r_[first[1:], len(games)]
    return {int(games[a]): slice(int(a), int(b)) for a, b in zip(first, ends)}


@dataclass(frozen=True)
class Cleaned:
    """Every stint's score without the luck on threes, and what pulls on it."""

    margins: np.ndarray  # home points less away points, :data:`LUCK` of the luck taken out
    controls: np.ndarray  # the home lead at the start in tens, and that times the time left
    #: By game: the points of its final margin that were the score's pull and luck.
    noise: np.ndarray


def clean(history: History, plays: str | Path, since: datetime) -> Cleaned:
    games = history.stint_game
    lead = np.clip(_before(history.stint_margin, games), -MOST, MOST) / 10.0
    left = np.maximum(48.0 - _before(history.stint_seconds, games) / 60.0, 0.0)
    controls = np.column_stack([lead, lead * np.minimum(left, HALF_GAME) / HALF_GAME])
    per_minute = np.array([(g.possessions or 0.0) / g.minutes for g in history.games])
    possessions = history.stint_seconds / 60.0 * per_minute[games]
    luck = LUCK * three_point_luck(history, plays, since)
    pulled = possessions / 100.0 * (controls @ np.array(PULL))
    noise = np.bincount(games, weights=pulled + luck, minlength=len(history.games))
    return Cleaned(history.stint_margin - luck, controls, noise)


# --- the margin -------------------------------------------------------------------------


@dataclass(frozen=True)
class Miss:
    """How far one finished game's cleaned margin was from what the ratings expected of it."""

    start: datetime
    season: int
    home: str
    away: str
    points: float  # the home side's


@dataclass(frozen=True)
class Margins:
    """The new algorithm as of a moment: :meth:`margin` gives any game's home margin."""

    ratings: Ratings
    misses: tuple[Miss, ...]  # of the season's games known by then

    def form(self, team: str) -> float:
        """Points a game ``team`` has been better than its players' ratings this season."""
        own = [
            m.points if m.home == team else -m.points
            for m in self.misses
            if team in (m.home, m.away)
        ]
        return sum(own) / (len(own) + FORM_PRIOR)

    def margin(self, view: Any) -> float:
        """The expected home margin of the game of a player model's view
        (:class:`nbapoly.liveplayers.View`), with the minutes the view expects."""
        home, away = (
            {player.athlete: player.minutes for player in side.players}
            for side in (view.home, view.away)
        )
        game = view.game
        points = _points(self.ratings, home, away, game.neutral)
        high = float(game.home in HIGH_COURTS and not game.neutral)
        form = self.form(game.home) - self.form(game.away)
        return SCALE * points + REST * view.b2b + HIGHLAND * high + FORM * form


def _points(
    ratings: Ratings, home: Mapping[str, float], away: Mapping[str, float], neutral: bool
) -> float:
    """The difference in strength and the home edge, in points of a game."""
    edge = 0.0 if neutral else ratings.home_edge
    return (strength(ratings, home) - strength(ratings, away) + edge) * ratings.pace / 100.0


def fitted(
    context: Any,
    plays: str | Path,
    moment: datetime,
    season: int,
    kept: MutableMapping[str, float],
) -> Margins:
    """The new algorithm from the games known at ``moment``, for the games of ``season``.

    ``context`` is the player model's (:class:`nbapoly.liveplayers.Context`), ``plays`` the
    game history with the play-by-play. ``kept`` holds the margins the ratings expected of the
    season's finished games, by ESPN id: those not in it are worked out, each from ratings
    fitted at most :data:`FIT_DAYS` days before the game, and put there."""
    history: History = context.history
    finished = {
        index: game
        for index, game in enumerate(history.games)
        if game.season == season and game.start < moment - RESULT_DELAY
    }
    first = min((game.start for game in finished.values()), default=moment)
    window = timedelta(days=SETTINGS.window_days + FIT_DAYS + 1)
    cleaned = clean(history, plays, first - window)

    def fit(at: datetime) -> Ratings:
        return fit_ratings(
            history, at, SETTINGS, margins=cleaned.margins, controls=cleaned.controls
        )

    due = [index for index, game in finished.items() if game.espn_id not in kept]
    played: dict[int, dict[str, dict[str, float]]] = {index: {} for index in due}
    for row in np.flatnonzero(np.isin(history.box_game, due)):
        side = played[int(history.box_game[row])].setdefault(history.box_team[row], {})
        side[history.players[int(history.box_player[row])]] = float(history.box_minutes[row])
    days = played_days(history)  # type: ignore[arg-type]  # its games are all that is read
    fits: dict[datetime, Ratings] = {}
    for index in due:
        game = finished[index]
        home, away = (played[index].get(team) for team in (game.home, game.away))
        if not home or not away:
            continue  # no box score to measure it by
        at = _fitted_at(game.start)
        if at not in fits:
            fits[at] = fit(at)
        tired = [float(second_night(days, team, game.start)) for team in (game.home, game.away)]
        kept[game.espn_id] = (
            PLAIN_SCALE * _points(fits[at], home, away, game.neutral)
            + REST * (tired[1] - tired[0])
            + PLAIN_HIGHLAND * float(game.home in HIGH_COURTS and not game.neutral)
        )
    misses = tuple(
        Miss(
            game.start, game.season, game.home, game.away,
            game.margin - float(cleaned.noise[index]) - kept[game.espn_id],
        )
        for index, game in finished.items()
        if game.espn_id in kept
    )  # fmt: skip
    return Margins(fit(moment), misses)


# --- the paper rule ---------------------------------------------------------------------


@dataclass(frozen=True)
class FormGame(OwnGame):
    """A game priced from the new margin (:func:`with_margin`)."""

    @property
    def fair_margin(self) -> float:
        """Polymarket's home margin moved :data:`SHARE` of the way to ours."""
        return self.own.margin + (1.0 - SHARE) * (self.margin_gap or 0.0)


def with_margin(priced: OwnGame, margin: float) -> FormGame:
    """``priced`` with ``margin`` for our model's; Polymarket's lines and the total stay."""
    assert priced.margin_gap is not None
    gap = priced.margin_gap + priced.own.margin - margin
    return FormGame(replace(priced.own, margin=margin), gap, priced.total_gap)


@dataclass(frozen=True)
class FormCall:
    """A game's record under the rule, and what ``own-spread`` makes of it at the same scan."""

    call: OwnCall
    plain: float  # the player model's margin
    plain_bet: Recommendation | None  # the spread own-spread's rule buys


def make_calls(
    result: Scan,
    snapshot: Snapshot,
    margins: Mapping[str, float],
    earlier: Collection[str],
    *,
    bankroll: float,
    simulations: int = 200_000,
) -> tuple[list[FormCall], int]:
    """Record every game in the window that is not in ``earlier``, as ``own-spread`` does.

    ``result`` is the own model's scan of ``snapshot`` (:func:`nbapoly.ownmodel.scan_own`),
    ``margins`` the new margin by game. Returns the calls, and how many games in the window
    wait for a later scan.
    """
    now = snapshot.taken_at
    judged = ownmodel.settings(bankroll)
    spreads: dict[str, list[Market]] = {}
    for market in snapshot.markets:
        if market.kind == "spread":
            spreads.setdefault(market.game.slug, []).append(market)
    games, beside = [], {}
    for scanned in result.games:
        slug, priced = scanned.game.slug, scanned.own
        if slug in earlier or scanned.start is None or not ownmodel.in_window(scanned.start, now):
            continue
        if priced is None or not priced.readable or slug not in margins:
            games.append(replace(scanned, own=None))  # ownmodel.make_calls counts it as waiting
            continue
        moved = with_margin(priced, margins[slug])
        model = ownmodel.fair_model(moved)
        # The draws of ownmodel.scan_own: at the same margin the prices are its prices.
        scores = simulate(model, n=simulations, seed=0)
        again = [
            rec
            for market in spreads.get(slug, ())
            for rec in evaluate_market(scores, market, snapshot.books, judged)
        ]
        games.append(
            GameScan(scanned.game, scanned.start, None, model, recommendations=again, own=moved)
        )
        beside[slug] = (priced.own.margin, ownmodel._pick(scanned.recommendations, "spread"))
    found, waiting = ownmodel.make_calls(Scan(now, games), now, {}, bankroll=bankroll, rules=RULES)
    return [FormCall(call, *beside[call.game.slug]) for call in found], waiting


def markdown(
    calls: Sequence[FormCall], earlier: int, *, waiting: int = 0, problem: str | None = None
) -> str:
    """The scan report's section: the new calls, beside what the registered rule does."""
    from .ownmodel import _signed, _zh

    out = [HEADING, ""]
    if problem is not None:
        return "\n".join([*out, f"这次没记：{problem}。"])
    if calls:
        out += [
            "| 比赛 | Polymarket | 原来的算法 | 新算法 | 公平值 | 模拟买入 | 卖价 | 公平概率 | 金额（美元） | 原来的规则 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in calls:
            call, bet = c.call, c.call.bet
            buy, ask, chance, stake = "不买", "—", "—", "—"
            if bet is not None:
                buy, stake = bet.quote.label, f"{bet.stake:.2f}"
                ask = "—" if bet.quote.book.best_ask is None else f"{bet.quote.book.best_ask:.2f}"
                chance = "—" if bet.final_prob is None else f"{bet.final_prob:.3f}"
            out.append(
                f"| {_zh(call.game.away)} @ {_zh(call.game.home)} | {_signed(call.polymarket)} "
                f"| {_signed(c.plain)} | {_signed(call.model)} | {_signed(call.fair)} | {buy} "
                f"| {ask} | {chance} | {stake} "
                f"| {'不买' if c.plain_bet is None else c.plain_bet.quote.label} |"
            )
        out += ["", "各栏的线都是主队净胜分（正数是主队赢）。"]
    else:
        out.append("这次没有新记录的比赛。")
    if waiting:
        out += ["", f"还有 {waiting} 场在窗口里没记录：Polymarket 的主盘这次读不出，或模型算不出。"]
    if earlier:
        out += ["", f"之前已记录 {earlier} 场（每场只记一次）。"]
    out += [
        "",
        "和自建模型的让分规则只差两处：模型的净胜分用新算法算（先从每段比分里扣掉“领先会松、落后会追”"
        f"和 {LUCK:.0%} 的三分运气再给球员评分，另加球队本季状态和丹佛、犹他的高原主场）；公平值往它挪 {SHARE:.0%}"
        f"（原来 {ownmodel.W_MARGIN:.0%}）。原来那条规则照登记的继续记，两条一起比，"
        "见 docs/preregistration/own-spread-form.md。",
    ]
    return "\n".join(out)


def results_markdown(store: Any, tz: tzinfo) -> str | None:
    """The review's section on the rule: each bet with its closing price and result."""
    from .recentform import results_markdown as results

    return results(store, tz, rule=RULE, kind="spread", heading=REVIEW_HEADING)


def check_markdown(store: Any, now: datetime, *, simulations: int = 100_000) -> str | None:
    """The registered comparison with ``own-spread``; None while the rule has no record.

    Before :data:`OPENS` it says only that it is too early: it holds the numbers of
    ``own-spread``'s own check."""
    from .recentform import comparison_markdown

    if not store.totals_b_calls(RULE):
        return None
    if us_day(now) < OPENS:
        why = "自建模型让分的第一次登记检验那天才判，这里要用同样的数字，提前算等于偷看它。"
        return "\n".join([CHECK_HEADING, "", f"{OPENS} 之前不算：{why}"])
    return comparison_markdown(
        store,
        simulations=simulations,
        rule=RULE,
        kind="spread",
        heading=CHECK_HEADING,
        name="新算法",
        until=ownmodel.SEASON_END,
    )
