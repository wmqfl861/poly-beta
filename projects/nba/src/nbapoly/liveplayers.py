"""The player model at a scan: each game's handicap and chance of winning, and what each absence is worth.

Record only: nothing here is advice, and nothing here changes what the other
rules record. On 2026-12-07 Ak asked for a player model, with the effect of a
player's absence on his team's chance of winning worked out from data. At each
scan, for each game in the calling window (36 hours to 1 hour before tip-off):

* **Who plays.** Everyone who could play for a side (:meth:`Knowledge.candidates`:
  the team's last 15 games and the newest official injury report made 15
  minutes or more before the scan) gets a chance of playing (:data:`PLAY`): what
  the report says of him for the game, each status with its own weight for the
  games he has missed in a row and his usual minutes (:class:`StatusPlay`,
  since 2026-12-07; before, layer 1 of the second version, :data:`FIRST_PLAY`).
  When there is news on whether he plays, the news goes first
  (:mod:`nbapoly.newsplay`: an AI reads it into a chance, and any minutes limit).
* **For how long.** His usual minutes (:func:`nbapoly.rotation.usual`, half-life
  3 games), times his chance of playing; the minutes of those who may sit are
  handed to the rest as the rotation usually runs
  (:func:`nbapoly.rotation.share_out`). Up to two regulars a side whose chance
  is between 0.15 and 0.85 are played and benched in turn, as in gate 2.
* **How good.** Every player's rating, net points per 100 possessions on the
  floor (:func:`nbapoly.playermodel.fit_ratings`), from games known three
  hours before the scan.
* **The game.** Each side's strength is its ratings weighted by minutes; the
  home margin is the difference plus the home edge, at the league's pace,
  times :data:`CALIBRATION`'s scale, plus its rest effect. The chance of
  winning reads that margin on a normal curve of :data:`MARGIN_SD` (widened by
  the spread of the benched-or-played cases).
* **What an absence is worth.** For every candidate: his side's margin with
  him playing his usual minutes, less with him sitting, everyone else as
  expected; in points and in chance of winning.

A game is recorded once (:func:`calls_due`), at the first scan in the window at
which the model can be worked out and Polymarket's main spread can be read
from books quoted within 4 cents; ``docs/preregistration/players.md`` says
how the records are tested. Calibration and the spread were set on games
before 2026-12-07 (``docs/results/players.md``) and are not refitted during
the test. The paper rule here bets spreads; the model's expected total
(:func:`points`) has a rule of its own on game totals since 2026-12-22
(:mod:`nbapoly.playertotals`).
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import rotation
from .gamemodel import GameRow, HistoryData
from .minutes import (
    RESULT_DELAY,
    SCENARIO_CHANCES,
    SCENARIO_MINUTES,
    SCENARIO_PLAYERS,
    STATES,
    Candidate,
    Knowledge,
    PlayModel,
)
from .playermodel import (
    Calibration,
    History,
    Ratings,
    RatingSettings,
    ScoringRatings,
    expected_points,
    fit_ratings,
    fit_scoring_ratings,
    strength,
)
from .teams import BY_CODE

#: Layer 1's weights (``nbapoly.minutes.FEATURES`` order), as
#: ``nbapoly.gate2.frozen_play_model`` fits them on 2023-24 and 2024-25
#: (1,423,988 rows; refitted 2026-12-07 with the same result as gate 2's). The
#: model's chance of playing until 2026-12-07: one weight for games missed for
#: every status, it put a regular listed questionable after a long absence at a
#: few per cent, where such players played about six times in ten
#: (``docs/results/players.md``).
PLAY_WEIGHTS = (
    -0.702719, -4.642217, -3.919193, -0.425313, 1.938758, 1.518187, 0.447350, 0.400483,
    -0.251299, 0.734170, 0.292921, -0.878856, -0.214803, -0.043013, 3.536377, 0.620942,
    -1.339467, 0.288476, -1.539494, -0.946059, 1.808877,
)  # fmt: skip
FIRST_PLAY = PlayModel(np.array(PLAY_WEIGHTS))

_PARTS = ("", "×missed_last", "×streak", "×usual", "×missed_last×usual", "×streak×usual")
#: The columns of :class:`StatusPlay`: for each of the report's states, its own
#: intercept and weights for having missed the team's last game, log(1 + games
#: missed in a row), usual minutes / 36 and their products; then questionable
#: times hours to tip-off / 24, listed for rest, on G League assignment, and the
#: second game of a back-to-back (alone and times usual minutes / 36).
STATUS_FEATURES = (
    "intercept",
    *(state + part for state in STATES for part in _PARTS),
    "questionable×hours",
    "rest",
    "g_league",
    "b2b",
    "b2b×usual",
)
#: Fitted (``nbapoly.minutes.fit_play_model``) on every candidate at gate 2's
#: training moments (every scan from 48 to 1 hours before tip-off) of 2023-24 to
#: 2026-27, to 2026-12-06: 2,331,444 rows. Fitted on 2023-24 and 2024-25 alone, the
#: same columns scored 0.353 on 2025-26 and 2026-27 against layer 1's 0.363 (log
#: loss; 0.162 against 0.228 for players on the report). Frozen.
STATUS_WEIGHTS = (
    -1.316546, -2.002779, 0.941223, -0.716199, -3.576072, -1.460362, 0.639404, -2.827118,
    0.180979, 0.003004, 0.751687, 0.347103, -0.024443, 0.481814, 0.277459, -0.638093,
    1.266237, -0.151960, 1.068416, 1.640402, -0.626298, -0.599031, 3.063548, 1.164090,
    0.731121, 0.431859, -1.041562, 0.208443, 6.606205, 0.665723, -1.441223, 0.257548,
    0.812458, -0.731104, 6.744489, -3.148543, -2.029093, 0.997983, 0.340160, -1.060417,
    3.703745, -2.066828, -0.772969, 1.020290, 0.421976, -1.168955, 3.502592, -2.150706,
    -0.601649, -0.060059, 0.213291, -0.221297, 0.736029, -1.568571,
)  # fmt: skip


def status_features(candidate: Candidate) -> np.ndarray:
    """The candidate's row in :data:`STATUS_FEATURES` order."""
    x = np.zeros(len(STATUS_FEATURES))
    x[0] = 1.0
    usual = candidate.usual / 36.0
    missed_last = 0.0 if candidate.played_last else 1.0
    streak = math.log1p(candidate.missed)
    if candidate.state in STATES:
        at = 1 + STATES.index(candidate.state) * len(_PARTS)
        x[at : at + len(_PARTS)] = (
            1.0,
            missed_last,
            streak,
            usual,
            missed_last * usual,
            streak * usual,
        )
    if candidate.state == "questionable":
        x[STATUS_FEATURES.index("questionable×hours")] = candidate.hours / 24.0
    if candidate.reason == "rest":
        x[STATUS_FEATURES.index("rest")] = 1.0
    if candidate.reason == "g_league":
        x[STATUS_FEATURES.index("g_league")] = 1.0
    if candidate.b2b:
        x[STATUS_FEATURES.index("b2b")] = 1.0
        x[STATUS_FEATURES.index("b2b×usual")] = usual
    return x


@dataclass(frozen=True)
class StatusPlay:
    """The chance of playing: a logistic regression on :data:`STATUS_FEATURES`."""

    weights: np.ndarray
    #: What the records name it by (``player_calls.play``, ``player_points.model``).
    version: str = ""

    def chance(self, candidate: Candidate) -> float:
        z = float(self.weights @ status_features(candidate))
        return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


PLAY = StatusPlay(np.array(STATUS_WEIGHTS), "status-1")
#: What the player model's records name its chance of playing by (``player_calls.play``),
#: and its expected points of past games are kept under (``player_points.model``):
#: a new chance of playing works them out afresh.
PLAY_VERSION = PLAY.version


@dataclass(frozen=True)
class Override:
    """What the news says of a player for a game (:mod:`nbapoly.newsplay`)."""

    chance: float | None  # of playing, in place of the report's; None: the report's stands
    minutes: float | None = None  # a cap on his minutes if he plays
    verdict: str = ""


#: Ratings as fitted in development (``docs/results/players.md``).
SETTINGS = RatingSettings()
#: Points of margin per point of strength, and the rest effect: fitted on the
#: 8,745 games of 2017-18 to 2026-27 (to 2026-12-06) with a closing line, the
#: minutes handed out from who played. Frozen.
CALIBRATION = Calibration(scale=0.78, rest=1.6)
#: Standard deviation of the result around the model's margin, 2025-26 and 2026-27.
MARGIN_SD = 14.4
#: The calling window, as the other paper rules have it.
EARLIEST = timedelta(hours=36)
LATEST = timedelta(hours=1)
#: The scan report's heading.
HEADING = "## 球员模型（只记录，不建议下注）"
#: The hour (UTC) the offence and defence ratings are fitted at, once a day.
SCORING_HOUR = 12

_DAY_SHIFT = timedelta(hours=8)
_LISTED = ("out", "doubtful", "questionable", "probable", "available")
_STATE_ZH = {
    "out": "缺阵",
    "doubtful": "大概率缺阵",
    "questionable": "出战成疑",
    "probable": "大概率出战",
    "available": "可以出战",
    "unlisted": "未上报",
    "unsubmitted": "球队未交名单",
    "absent": "报告还没有这场",
}


def us_day(start: datetime) -> date:
    return (start - _DAY_SHIFT).date()


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _zh(code: str) -> str:
    return BY_CODE[code].zh if code in BY_CODE else code.upper()


#: A player who left a team is named in the report when he usually plays this long.
MOVE_MINUTES = 10.0
#: The report names this many of the games the history database lacks, and counts the rest.
UNLOADED_NAMED = 6


#: A report older than this at the scan means the official site gave no newer one: at the
#: scheduled scans' hours it publishes one every quarter hour or so.
STALE_REPORT = timedelta(hours=3)


@dataclass(frozen=True)
class ReportUsed:
    """The official injury report the model went by at a scan: when it was made, if any."""

    made: datetime | None


def report_sentence(used: ReportUsed, now: datetime) -> str:
    """Which official injury report the scan went by, and whether it is an old one."""
    if used.made is None:
        return "这次没有可用的官方伤病报告。"
    from .injuryreport import EASTERN

    stale = "（官网这次没读到更新的）" if used.made < now - STALE_REPORT else ""
    return f"官方伤病报告用的是美东 {used.made.astimezone(EASTERN):%m-%d %H:%M} 那一份{stale}。"


@dataclass(frozen=True)
class Rosters:
    """The rosters read at a scan (``minutes.Knowledge.use_rosters``), and what they changed."""

    #: Teams whose roster was read and used.
    read: tuple[str, ...] = ()
    #: Teams whose roster could not be read, or named too few players: they go by their
    #: box scores.
    unread: tuple[str, ...] = ()
    #: Of ``unread``, those whose roster came back too short: team -> players it named.
    short: Mapping[str, int] = field(default_factory=dict)
    #: team -> (who joined, who left), each (athlete id, name, usual minutes).
    moves: Mapping[str, tuple[tuple[tuple[str, str, float], ...], ...]] = field(
        default_factory=dict
    )


def rosters_markdown(rosters: Rosters, teams: Sequence[str]) -> list[str]:
    """Lines saying who the rosters moved, and whose could not be read, of these teams."""
    told = []
    for team in teams:
        joined, left = rosters.moves.get(team, ((), ()))
        left = tuple(m for m in left if m[2] >= MOVE_MINUTES)
        parts = []
        if joined:
            parts.append("来了 " + "、".join(name for _, name, _ in joined))
        if left:
            parts.append("走了 " + "、".join(name for _, name, _ in left))
        if parts:
            told.append(_zh(team) + "，".join(parts))
    out = []
    if told:
        out.append(
            "阵容按 ESPN 现在的名单算：" + "；".join(told) + "。交易、签约当天就算在新球队，"
            "不等他在新球队打一场（走了的只列平时上场 10 分钟以上的）。"
        )
    unread = [team for team in teams if team in rosters.unread]
    if unread:

        def named(team: str) -> str:
            if team in rosters.short:
                return f"{_zh(team)}（名单只有 {rosters.short[team]} 人）"
            return _zh(team)

        out.append(
            "这几队的名单这次没读到，谁在队里按最近 15 场的技术统计算："
            + "、".join(named(team) for team in unread)
            + "。"
        )
    return out + [""] if out else []


# --- what the model reads ---------------------------------------------------------------


class Context:
    """Box scores, stints, injury reports and ratings, to be asked about a moment."""

    def __init__(
        self,
        data: HistoryData,
        knowledge: Knowledge,
        history: History,
        settings: RatingSettings = SETTINGS,
    ) -> None:
        self.data = data
        self.knowledge = knowledge
        self.history = history
        self.settings = settings
        self.names = history.names
        latest: dict[str, tuple[float, str]] = {}
        for g, p, position in zip(history.box_game, history.box_player, history.box_position):
            if not position:
                continue
            athlete = history.players[int(p)]
            at = float(history.starts[int(g)])
            if athlete not in latest or at >= latest[athlete][0]:
                latest[athlete] = (at, position)
        #: athlete -> his position in his latest game with one.
        self.positions = {a: position for a, (_, position) in latest.items()}
        self._ratings: dict[int, Ratings] = {}
        self._scoring: dict[datetime, ScoringRatings] = {}

    def ratings(self, moment: datetime) -> Ratings:
        """Ratings from every game whose result was known at ``moment``."""
        known = bisect_left(self.history.starts, (moment - RESULT_DELAY).timestamp())
        if known not in self._ratings:
            self._ratings[known] = fit_ratings(self.history, moment, self.settings)
        return self._ratings[known]

    def scoring(self, moment: datetime) -> ScoringRatings:
        """Offence and defence ratings as of the day's :data:`SCORING_HOUR` (UTC) at or before ``moment``.

        Fitted once a day, from the games that started three hours before that
        hour: a moment later in the day misses only the results of that day's
        early games (a weekend afternoon's), which the next day's fit takes in.
        """
        fitted = moment.astimezone(timezone.utc).replace(
            hour=SCORING_HOUR, minute=0, second=0, microsecond=0
        )
        if fitted > moment:
            fitted -= timedelta(days=1)
        if fitted not in self._scoring:
            self._scoring[fitted] = fit_scoring_ratings(self.history, fitted)
        return self._scoring[fitted]

    def usual(self, athlete: str, moment: datetime) -> float:
        record = self.knowledge.played.get(athlete)
        if record is None:
            return rotation.UNKNOWN_MINUTES
        starts, minutes = record
        end = bisect_right(starts, moment - RESULT_DELAY)
        found = rotation.usual(minutes[:end])
        return rotation.UNKNOWN_MINUTES if found is None else found

    def through(self, moment: datetime) -> date | None:
        """The last game day whose games had all started three hours before ``moment``."""
        known = bisect_left(self.history.starts, (moment - RESULT_DELAY).timestamp())
        if known == 0:
            return None
        return us_day(self.history.games[known - 1].start)


def played_days(
    data: HistoryData, schedule: Iterable[tuple[str, datetime]] = ()
) -> dict[str, set[date]]:
    """Team -> the US days it plays: games on record, and ``schedule`` (team, tip-off)."""
    days: dict[str, set[date]] = {}
    for game in data.games:
        for team in (game.home, game.away):
            days.setdefault(team, set()).add(us_day(game.start))
    for team, start in schedule:
        days.setdefault(team, set()).add(us_day(start))
    return days


def second_night(days: Mapping[str, set[date]], team: str, start: datetime) -> bool:
    return us_day(start) - timedelta(days=1) in days.get(team, set())


# --- a game -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Player:
    athlete: str
    name: str
    state: str  # what the report says (minutes.STATES)
    chance: float  # of playing
    usual: float  # his usual minutes when he plays
    minutes: float  # expected tonight, chance and others' absences counted
    rating: float  # net points per 100 possessions on the floor
    worth: float  # points of his side's margin, playing his usual minutes rather than sitting
    worth_win: float  # the same, in his side's chance of winning
    #: With news on him (:class:`Override`): his chance by the report alone, and the verdict.
    report_chance: float | None = None
    news: str | None = None

    @property
    def listed(self) -> bool:
        return self.state in _LISTED


@dataclass(frozen=True)
class Side:
    team: str
    word: str  # "listed", "unsubmitted" or "absent": what the report has for the side
    players: tuple[Player, ...]
    strength: float  # expected net points per 100 possessions, five players' worth
    variance: float  # of the strength, over the played-or-benched cases
    cases: int


@dataclass(frozen=True)
class View:
    game: GameRow
    moment: datetime
    home: Side
    away: Side
    b2b: float  # 1 if only the away side is on a back-to-back, -1 if only the home side
    margin: float  # expected home margin
    sd: float
    home_win: float
    ratings_through: date | None
    home_edge: float
    pace: float
    #: The chance of playing it was worked out with (:attr:`StatusPlay.version`);
    #: None for the first layer's (``FIRST_PLAY``), which has no name.
    play: str | None = None

    @property
    def sides(self) -> tuple[Side, Side]:
        return self.away, self.home


def _side(
    context: Context,
    ratings: Ratings,
    game: GameRow,
    team: str,
    moment: datetime,
    tired: bool,
    play: Any,
    news: Mapping[str, Override],
) -> tuple[Side, dict[str, tuple[float, float]]]:
    """A side's expected strength; and each candidate's (strength playing, strength sitting)."""
    candidates = context.knowledge.candidates(game, team, moment, b2b=tired)
    word = context.knowledge.listing(game, team, moment)[0]
    chance = {c.athlete: play.chance(c) for c in candidates}
    state = {c.athlete: c.state for c in candidates}
    usual = {c.athlete: context.usual(c.athlete, moment) for c in candidates}
    by_report = dict(chance)
    for athlete, said in news.items():
        if athlete in chance:
            if said.chance is not None:
                chance[athlete] = said.chance
            if said.minutes is not None:
                usual[athlete] = min(usual[athlete], said.minutes)
    positions = {a: context.positions.get(a, "") for a in usual}
    low, high = SCENARIO_CHANCES
    undecided = sorted(
        (a for a in usual if low <= chance[a] <= high and usual[a] >= SCENARIO_MINUTES),
        key=lambda a: (-usual[a], a),
    )[:SCENARIO_PLAYERS]

    def minutes_with(fixed: Mapping[str, bool]) -> dict[str, float]:
        base: dict[str, float] = {}
        missing: dict[str, float] = {}
        for a, m in usual.items():
            p = (1.0 if fixed[a] else 0.0) if a in fixed else chance[a]
            if p > 0:
                base[a] = p * m
            if p < 1:
                missing[a] = (1.0 - p) * m
        return rotation.share_out(base, positions, missing)

    cases = []
    for mask in range(2 ** len(undecided)):
        fixed = {a: bool(mask >> i & 1) for i, a in enumerate(undecided)}
        probability = 1.0
        for a, plays in fixed.items():
            probability *= chance[a] if plays else 1.0 - chance[a]
        minutes = minutes_with(fixed)
        cases.append((probability, strength(ratings, minutes), minutes))
    mean = sum(p * s for p, s, _ in cases)
    variance = sum(p * (s - mean) ** 2 for p, s, _ in cases)
    expected: dict[str, float] = {}
    for p, _, minutes in cases:
        for a, m in minutes.items():
            expected[a] = expected.get(a, 0.0) + p * m
    either = {
        a: (strength(ratings, minutes_with({a: True})), strength(ratings, minutes_with({a: False})))
        for a in usual
    }
    players = tuple(
        Player(
            athlete=a,
            name=context.names.get(a, a),
            state=state[a],
            chance=chance[a],
            usual=usual[a],
            minutes=expected.get(a, 0.0),
            rating=ratings.of(a),
            worth=0.0,
            worth_win=0.0,
            report_chance=by_report[a] if a in news else None,
            news=news[a].verdict if a in news else None,
        )
        for a in sorted(usual, key=lambda a: (-expected.get(a, 0.0), a))
    )
    return Side(team, word, players, mean, variance, len(cases)), either


def view(
    context: Context,
    game: GameRow,
    moment: datetime,
    days: Mapping[str, set[date]],
    *,
    play: Any = PLAY,
    calibration: Calibration = CALIBRATION,
    margin_sd: float = MARGIN_SD,
    news: Mapping[str, Override] | None = None,
) -> View:
    """The model's view of ``game`` as it stood at ``moment``.

    ``news`` (athlete id -> :class:`Override`) sets the chance of playing, and caps
    the minutes, of the players it names, in place of the report's.
    """
    ratings = context.ratings(moment)
    said = news or {}
    home_tired = second_night(days, game.home, game.start)
    away_tired = second_night(days, game.away, game.start)
    home, home_either = _side(context, ratings, game, game.home, moment, home_tired, play, said)
    away, away_either = _side(context, ratings, game, game.away, moment, away_tired, play, said)
    b2b = float(away_tired) - float(home_tired)
    per = calibration.scale * ratings.pace / 100.0
    edge = 0.0 if game.neutral else ratings.home_edge
    margin = per * (home.strength - away.strength + edge) + calibration.rest * b2b
    sd = math.sqrt(margin_sd**2 + per**2 * (home.variance + away.variance))

    def priced(side: Side, either: Mapping[str, tuple[float, float]], sign: float) -> Side:
        players = []
        for p in side.players:
            plays, sits = either[p.athlete]
            with_him = margin + sign * per * (plays - side.strength)
            without = margin + sign * per * (sits - side.strength)
            win = _phi(sign * with_him / sd) - _phi(sign * without / sd)
            players.append(
                Player(**{**p.__dict__, "worth": per * (plays - sits), "worth_win": win})
            )
        return Side(side.team, side.word, tuple(players), side.strength, side.variance, side.cases)

    return View(
        game=game,
        moment=moment,
        home=priced(home, home_either, 1.0),
        away=priced(away, away_either, -1.0),
        b2b=b2b,
        margin=margin,
        sd=sd,
        home_win=_phi(margin / sd),
        ratings_through=context.through(moment),
        home_edge=ratings.home_edge,
        pace=ratings.pace,
        play=getattr(play, "version", None) or None,
    )


def points(context: Context, view_: View) -> tuple[float, float, float]:
    """The view's expected points: home and away in regulation, and the game's total with overtime.

    Each side's points per 48 minutes come from its players' offence and the
    other side's defence (:func:`nbapoly.playermodel.fit_scoring_ratings`),
    weighted by the minutes the view expects of them; the total adds the
    league's recent points after regulation per game. Not calibrated to the
    market: the versions with the player model use only how far it is from a
    line (``docs/results/players.md``).
    """
    ratings = context.scoring(view_.moment)
    home = {p.athlete: p.minutes for p in view_.home.players}
    away = {p.athlete: p.minutes for p in view_.away.players}
    home_points, away_points = expected_points(ratings, home, away, neutral=view_.game.neutral)
    return home_points, away_points, home_points + away_points + ratings.overtime


# --- the paper rule ---------------------------------------------------------------------

#: A paper bet when the model's home margin is this many points from Polymarket's.
THRESHOLD = 3.0
#: Edge, in probability, every share bought must leave after the fee.
MIN_EDGE = 0.01
#: Paper stakes: this share of the Kelly stake ...
KELLY = 0.125
#: ... and at most this share of the bankroll.
MAX_BET = 0.01
#: The rule a call is made under, kept with it in the scan database's ``totals_b_calls``.
RULE = "players-3pt"
#: The part of the report's section on this rule; game totals have one of their own
#: (:mod:`nbapoly.playertotals`).
SPREADS_HEADING = "### 让分"
#: The review's heading.
REVIEW_HEADING = "## 球员模型让分模拟盘的成绩（只记录，不建议下注）"


def in_window(start: datetime, now: datetime) -> bool:
    return now + LATEST <= start <= now + EARLIEST


@dataclass(frozen=True)
class PlayersCall:
    """What the rule said of one game, at the scan that recorded it."""

    game: Any  # nbapoly.polymarket.Game
    start: datetime
    taken_at: datetime
    polymarket: (
        float  # Polymarket's home margin: DraftKings' moved by the gap its central lines show
    )
    model: float  # the player model's home margin
    draftkings: float | None
    bet: Any  # nbapoly.recommend.Recommendation, or None when there is no bet
    note: str
    view: View
    b2b: float = 0.0

    @property
    def move(self) -> float:
        """Points from Polymarket's home margin to the model's."""
        return self.model - self.polymarket

    @property
    def side(self) -> str | None:
        if self.move >= THRESHOLD:
            return "home"
        if self.move <= -THRESHOLD:
            return "away"
        return None


def score_model(view_: View, total: float) -> Any:
    """Regulation scores with the model's margin and the sportsbook's total, at the model's spread."""
    from .scoredist import RHO, ScoreModel

    sd = view_.sd / math.sqrt(2.0 * (1.0 - RHO))
    total = max(total, 150.0)
    return ScoreModel(
        mu_home=(total + view_.margin) / 2.0,
        mu_away=(total - view_.margin) / 2.0,
        sd_home=sd,
        sd_away=sd,
    )


def make_calls(
    games: Iterable[Any],
    markets: Sequence[Any],
    books: Mapping[str, Any],
    views: Mapping[str, View],
    now: datetime,
    called: Iterable[str] = (),
    settings: Any = None,
    *,
    simulations: int = 200_000,
) -> tuple[list[PlayersCall], int]:
    """Record every game in the window, not recorded before, that the model and Polymarket price.

    ``games`` are the scan's :class:`nbapoly.scan.GameScan`; ``views`` the
    model's views by Polymarket game slug. Returns the calls, and how many
    games in the window wait for a later scan (no view, or Polymarket's main
    spread not readable).
    """
    from dataclasses import replace

    from .livespreads import best_line
    from .recommend import Settings

    done = set(called)
    spreads = {m.game.slug for m in markets if m.kind == "spread"}
    by_slug: dict[str, list[Any]] = {}
    for market in markets:
        if market.kind == "spread":
            by_slug.setdefault(market.game.slug, []).append(market)
    sized = replace(
        settings if settings is not None else Settings(),
        model_weight=1.0,
        min_edge=MIN_EDGE,
        kelly_multiplier=KELLY,
        max_bet_fraction=MAX_BET,
    )
    calls: list[PlayersCall] = []
    waiting = 0
    for scanned in sorted(games, key=lambda g: (g.start or now, g.game.slug)):
        slug = scanned.game.slug
        if slug in done or scanned.start is None or not in_window(scanned.start, now):
            continue
        found = views.get(slug)
        if (
            found is None
            or scanned.model is None
            or scanned.margin_gap is None
            or slug not in spreads
        ):
            waiting += 1
            continue
        if scanned.line is not None and scanned.line.home_spread is not None:
            book = -scanned.line.home_spread
        else:
            book = scanned.model.mu_home - scanned.model.mu_away
        call = PlayersCall(
            scanned.game,
            scanned.start,
            now,
            polymarket=book + scanned.margin_gap,
            model=found.margin,
            draftkings=book if scanned.line is not None else None,
            bet=None,
            note="",
            view=found,
            b2b=found.b2b,
        )
        if call.side is None:
            calls.append(
                replace(
                    call, note=f"模型和 Polymarket 差 {call.move:+.1f} 分，不到 {THRESHOLD:.0f} 分"
                )
            )
            continue
        total = scanned.model.mu_home + scanned.model.mu_away
        priced = replace(scanned, model=score_model(found, total))
        bet, why = best_line(by_slug[slug], books, priced, call.side, sized, simulations)
        calls.append(replace(call, bet=bet, note=bet.quote.label if bet is not None else why))
    return calls, waiting


def players_json(view_: View) -> str:
    """The view's players, as the record keeps them."""

    def side(s: Side) -> dict[str, Any]:
        return {
            "team": s.team,
            "word": s.word,
            "strength": round(s.strength, 3),
            "variance": round(s.variance, 4),
            "players": [
                {
                    "id": p.athlete,
                    "name": p.name,
                    "state": p.state,
                    "chance": round(p.chance, 4),
                    "usual": round(p.usual, 2),
                    "minutes": round(p.minutes, 2),
                    "rating": round(p.rating, 3),
                    "worth": round(p.worth, 3),
                    "worth_win": round(p.worth_win, 4),
                    **(
                        {"report_chance": round(p.report_chance, 4), "news": p.news}
                        if p.report_chance is not None
                        else {}
                    ),
                }
                for p in s.players
            ],
        }

    return json.dumps(
        {
            "home": side(view_.home),
            "away": side(view_.away),
            "home_edge": round(view_.home_edge, 3),
            "pace": round(view_.pace, 2),
            "scale": CALIBRATION.scale,
            "rest": CALIBRATION.rest,
        },
        ensure_ascii=False,
    )


# --- the report -------------------------------------------------------------------------

#: Players shown under a game: on the report, or with a real chance of sitting,
#: and worth at least this much.
SHOWN_WORTH = 1.0


def _signed(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:+.{digits}f}"


def notable(side: Side) -> list[Player]:
    """The side's players worth showing: listed or likely to sit, and worth a point or more."""
    out = [
        p
        for p in side.players
        if (p.listed or p.chance < 0.85) and p.worth >= SHOWN_WORTH and p.usual >= 10.0
    ]
    return sorted(out, key=lambda p: -p.worth)


def _absences(view_: View) -> str:
    from .newsplay import VERDICT_ZH

    parts = []
    for side in (view_.away, view_.home):
        for p in notable(side):
            state = _STATE_ZH.get(p.state, p.state)
            if p.news is not None and p.report_chance is not None:
                state += f"；新闻：{VERDICT_ZH.get(p.news, p.news)}"
                chance = f"上场概率 {p.chance:.0%}（只看报告 {p.report_chance:.0%}）"
            else:
                chance = f"上场概率 {p.chance:.0%}"
            parts.append(
                f"{_zh(side.team)} {p.name}（{state}，{chance}；"
                f"缺阵 −{p.worth:.1f} 分、胜率 −{abs(p.worth_win):.0%}）"
            )
    return "；".join(parts) if parts else "—"


def news_markdown(views: Mapping[str, tuple[Any, View]], readings: Any, tz: tzinfo) -> list[str]:
    """Lines on the news read at the scan (``readings``: :class:`nbapoly.newsplay.Readings`)."""
    from .newsplay import VERDICT_ZH

    out = ["**伤病新闻（AI 读；有这场打不打的新消息时，上场概率先按新闻）**", ""]
    decisions = [
        (slug, d) for slug, by in readings.decisions.items() for d in by.values() if slug in views
    ]
    if not decisions and readings.problem is None:
        return out + ["这次窗口里的主力没有要读的伤病新闻。", ""]
    shown = ("news", "agrees", "date_alone", "report_newer")
    said = [(slug, d) for slug, d in decisions if d.why in shown]
    quiet = sum(1 for _, d in decisions if d.why == "no_word")
    unread = sum(1 for _, d in decisions if d.why in ("unread", "error"))
    counted = sum(1 for _, d in decisions if d.why == "news")
    same = sum(1 for _, d in decisions if d.why == "agrees")
    dated = sum(1 for _, d in decisions if d.why == "date_alone")
    counts = f"这次看了 {len(decisions)} 名球员的新闻（新读 {readings.read} 人"
    if readings.kept:
        counts += f"，{readings.kept} 人的新闻和上次一样、沿用上次读的"
    counts += f"）；{counted} 人按新闻定上场概率"
    if same:
        counts += f"；{same} 人新闻和伤病报告同一档，按报告算"
    if dated:
        counts += f"；{dated} 人只有 ESPN 的预计复出日期，不算新消息，按伤病报告算"
    if quiet:
        counts += f"；{quiet} 人没有这场打不打的新消息，按伤病报告算"
    if unread:
        counts += f"；{unread} 人这次没读到，先按伤病报告算，下次扫描再读"
    out += [counts + "。", ""]
    if said:
        out.append(
            "| 比赛 | 球员 | 伤病报告 | AI 读新闻 | 上场概率：用的 / 只看报告 | 分钟上限 | AI 的依据 |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for slug, d in sorted(said, key=lambda x: (views[x[0]][1].game.start, x[0], x[1].name)):
            game, v = views[slug]
            player = next(
                (p for side in v.sides for p in side.players if p.athlete == d.athlete), None
            )
            if player is None:
                continue
            by_report = player.report_chance if player.report_chance is not None else player.chance
            verdict = VERDICT_ZH.get(d.verdict or "", d.verdict or "")
            if d.why == "report_newer":
                verdict += "（伤病报告更新、说法不同，按报告）"
            elif d.why == "agrees":
                verdict += "（和伤病报告同一档，按报告算）"
            elif d.why == "date_alone":
                verdict += "（只凭 ESPN 的预计复出日期，不算新消息，按报告算）"
            cap = f"{d.minutes:.0f}" if d.applied and d.minutes is not None else "—"
            reason = d.reason.replace("|", "/").replace("\n", " ")
            out.append(
                f"| {_zh(game.away)} @ {_zh(game.home)} | {_zh(d.team)} {d.name} "
                f"| {_STATE_ZH.get(d.state, d.state)} | {verdict} "
                f"| {player.chance:.0%} / {by_report:.0%} | {cap} | {reason} |"
            )
        out.append("")
    if readings.problem is not None:
        out += [f"新闻这次没读完：{readings.problem}", ""]
    elif readings.failed:
        out += [
            f"有 {readings.failed} 人的新闻这次没读成（{readings.failure}），下次扫描再读。",
            "",
        ]
    return out


def markdown(
    views: Mapping[str, tuple[Any, View]],
    calls: Sequence[PlayersCall],
    earlier: Mapping[str, Mapping[str, Any]],
    polymarket: Mapping[str, float],
    draftkings: Mapping[str, float],
    now: datetime,
    tz: tzinfo,
    *,
    waiting: int = 0,
    problem: str | None = None,
    news: Any = None,
    rosters: Rosters | None = None,
    unloaded: Sequence[tuple[str, str]] = (),
    schedule_problem: str | None = None,
    report_used: ReportUsed | None = None,
) -> str:
    """The scan report's section: every game in the window as the model sees it, and the spreads'
    calls (the totals' follow it: :func:`nbapoly.playertotals.markdown`).

    ``news`` (:class:`nbapoly.newsplay.Readings`) adds what the AI read of the injury news,
    ``rosters`` (:class:`Rosters`) who the rosters read at the scan moved. ``unloaded``
    (away, home) are games that started three hours before the scan and are not in the
    history database yet; ``schedule_problem`` why the day before could not be read for
    the back-to-backs; ``report_used`` which official injury report the model went by.
    """
    out = [HEADING, ""]
    out.append(
        "**只记录，不是下注建议。** 球员模型给每名球员一个评分（他在场时球队每 100 回合多赢几分），"
        "按今晚谁能打、各打多久加起来，算出主队净胜分、胜率和两队总分；"
        "让分和大小球各记一条模拟盘，见下面。“缺阵”是这名球员按平时分钟上场、"
        "比他不上场，球队少赢几分、胜率低几个百分点。上场概率先看伤病新闻（AI 读，见下面），"
        "没有新消息时按官方伤病报告和最近的比赛。"
    )
    out.append("")
    if problem is not None:
        out += [f"这次没算成：{problem}", ""]
        return "\n".join(out)
    if not views:
        out += ["开赛前 36 小时内没有比赛。", ""]
    else:
        through = next(iter(views.values()))[1].ratings_through
        line = (
            f"评分用到 {through:%Y-%m-%d} 为止的比赛（美国日期）。"
            if through
            else "评分没有用到任何比赛。"
        )
        if unloaded:
            named = "、".join(
                f"{_zh(away)} @ {_zh(home)}" for away, home in unloaded[:UNLOADED_NAMED]
            )
            more = "等" if len(unloaded) > UNLOADED_NAMED else ""
            line += (
                f"资料库里还缺 {len(unloaded)} 场已经打完的比赛（{named}{more}），"
                "这次的评分没用上它们。"
            )
        if schedule_problem:
            line += (
                f"前一天的赛程这次没读到（{schedule_problem}），背靠背按资料库和这次扫描的赛程算，"
                "前一晚的比赛可能漏掉。"
            )
        if report_used is not None:
            line += report_sentence(report_used, now)
        out.append(line)
        out.append("")
        if rosters is not None:
            playing = sorted(
                {team for _, v in views.values() for team in (v.game.away, v.game.home)},
            )
            out += rosters_markdown(rosters, playing)
        # Scans priced from our own model (``scan --own``) read no sportsbook: no column for it.
        with_book = any(draftkings.get(slug) is not None for slug in views)
        book = " DraftKings |" if with_book else ""
        out.append(
            f"| 比赛 | 开赛 | 模型：主队净胜分 | Polymarket |{book} 模型 − Polymarket "
            "| 模型：主队胜率 | 可能缺阵的球员 |"
        )
        out.append("|---|---|---|---|" + ("---|" if with_book else "") + "---|---|---|")
        for slug, (game, v) in sorted(views.items(), key=lambda kv: (kv[1][1].game.start, kv[0])):
            pm = polymarket.get(slug)
            dk = f" {_signed(draftkings.get(slug))} |" if with_book else ""
            gap = None if pm is None else v.margin - pm
            out.append(
                f"| {_zh(game.away)} @ {_zh(game.home)} | {v.game.start.astimezone(tz):%m-%d %H:%M} "
                f"| {_signed(v.margin)} | {_signed(pm)} |{dk} {_signed(gap)} "
                f"| {v.home_win:.0%} | {_absences(v)} |"
            )
        out.append("")
        if news is not None:
            out += news_markdown(views, news, tz)
    out += [SPREADS_HEADING, ""]
    new_bets = [c for c in calls if c.bet is not None]
    if calls:
        out.append(f"这次新记录 {len(calls)} 场，其中 {len(new_bets)} 场记了模拟下注：")
        out.append("")
        out.append(
            "| 比赛 | 模型 − Polymarket | 模拟买入 | 卖价 | 公平概率 | 金额（美元） | 说明 |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for c in calls:
            bet = c.bet
            out.append(
                f"| {_zh(c.game.away)} @ {_zh(c.game.home)} | {c.move:+.1f} "
                f"| {bet.quote.label if bet else '—'} "
                f"| {bet.quote.book.best_ask if bet and bet.quote.book.best_ask is not None else '—'} "
                f"| {f'{bet.final_prob:.3f}' if bet and bet.final_prob is not None else '—'} "
                f"| {f'{bet.stake:.2f}' if bet else '—'} | {c.note} |"
            )
        out.append("")
    elif views:
        out += ["这次没有新记录的比赛。", ""]
    if waiting:
        out += [
            f"还有 {waiting} 场在窗口里没记录：Polymarket 的让分主盘这次读不出，或模型算不出。",
            "",
        ]
    if earlier:
        out += [f"之前已记录 {len(earlier)} 场（每场只记一次）。", ""]
    out.append(
        "规则：每场比赛只记一次：开赛前 36 到 1 小时之间，第一次能读出 Polymarket 的让分主盘"
        "（只认买卖价差 4 美分以内的报价）、模型也算得出的那次扫描。模型的主队净胜分和 Polymarket 差"
        f" {THRESHOLD:.0f} 分以上，就站到模型那边：在价格 0.30 到 0.70 的让分线里，按模型挑优势最大的一条，"
        "按订单簿上的卖价记成交，扣掉手续费后还要留 1 个百分点的优势，金额是八分之一凯利、"
        f"最多本金的 {MAX_BET:.0%}。开发数据里，模型和 Polymarket 早盘的差距到开赛时平均只被市场"
        "补上约 13%，赛果没有比收盘线更准，所以预计不赚钱；事先登记的检验见 docs/preregistration/players.md。"
    )
    return "\n".join(out)


def add_to_report(text: str, section: str, new_bets: int) -> str:
    """The scan report with the section after the other paper rules', and its count."""
    from .report import add_paper_section

    return add_paper_section(text, section, "球员模型", new_bets)


def results_markdown(store: Any, calls: Mapping[str, Mapping[str, Any]], tz: tzinfo) -> str:
    """The review's section on the spreads rule: each bet with its closing price and result."""
    from .livespreads import logged_bets
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    out = [REVIEW_HEADING, ""]
    logged = logged_bets(calls)
    called = f"记录了 {len(calls)} 场比赛"
    if not logged:
        out.append(f"{called}，还没有模拟下注。")
        return "\n".join(out)
    settled = _settle(store, logged, _finals(store), _Closing(store))
    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    out += _table(header, _bet_rows(settled, tz, held=False))
    out += [
        "",
        f"{called}，其中 {len(logged)} 场模型和 Polymarket 差 {THRESHOLD:.0f} 分以上、记了模拟下注。"
        + _bets_summary(settled),
    ]
    return "\n".join(out)
