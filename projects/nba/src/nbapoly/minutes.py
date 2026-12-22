"""Second version, layer 1: who plays tonight, and for how long.

At a moment before a game (a scan), every player who could play for a side gets
a chance of playing and the minutes he plays if he does. Only what was known at
that moment is used: the newest official injury report made at least 15 minutes
earlier (:mod:`nbapoly.injuryreport`), and box scores of games that started at
least 3 hours earlier.

* **Candidates**: everyone who played for the team in its last 15 known games,
  and everyone the report lists for the team who played for it this season or
  last. When the team's roster as it is now has been read (a scan,
  :meth:`Knowledge.use_rosters`), it decides who belongs to the team: a player
  traded or signed since his last game, one of his old team's last 15, counts
  for his new team from the day it is done, and no longer for his old one.
* **Chance of playing**: a logistic regression (:data:`FEATURES`). What the
  report says of him for this game: a status and a reason, or nothing (not
  listed), or that his team has not sent its list yet, or that the game is not
  on the report at all yet. What the box scores say: whether he played the
  team's last game, how many in a row he has missed, his usual minutes. And
  whether the game is the second of a back-to-back.
* **Minutes if he plays**: his usual minutes, the average of his last games
  played for any team, recent ones counting more.

``docs/preregistration/gate2.md`` registers how it is fitted: once, on the
2023-24 and 2024-25 seasons, and then frozen.
"""

from __future__ import annotations

import math
import sqlite3
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .gamemodel import GameRow, HistoryData
from .historydb import PLAYER_STATS
from .injuryreport import (
    EASTERN,
    KNOWN_AFTER,
    InjuryArchive,
    Known,
    match_names,
    reason_kind,
)

_MINUTES = PLAYER_STATS.index("minutes")
#: A game's result (and box score) counts as known this long after it starts.
RESULT_DELAY = timedelta(hours=3)
#: Team games looked back on for candidates and missed games.
LOOK_BACK = 15
#: Half-life, in games he played, of a player's usual minutes.
MINUTES_HALF_LIFE = 5.0
#: Games played looked back on for usual minutes.
MINUTES_GAMES = 20
#: Usual minutes of a player with no game on record.
UNKNOWN_MINUTES = 10.0
#: Players a roster must name to be believed: fewer means ESPN sent part of one.
ROSTER_MINIMUM = 10

STATES = ("out", "doubtful", "questionable", "probable", "available", "unlisted", "unsubmitted",
          "absent")  # fmt: skip
#: Columns of the logistic regression, in order.
FEATURES = (
    "intercept",
    "out",
    "doubtful",
    "questionable",
    "probable",
    "available",
    "unsubmitted",  # his team has not sent its list for this game yet
    "absent",  # the game is not on the report yet
    "rest",  # listed, for rest or injury management
    "g_league",  # listed, on assignment or two-way
    "missed_last",  # did not play the team's last known game
    "missed_streak",  # log(1 + games missed in a row)
    "missed_last_no_word",  # missed_last, and no list for this game yet
    "missed_streak_no_word",
    "usual",  # usual minutes / 36
    "b2b",  # second game of a back-to-back
    "b2b_usual",
    "questionable_hours",  # questionable, times hours to tip / 24
    "missed_last_usual",  # missed_last times usual: a regular who sat is hurt, a reserve is not
    "missed_streak_usual",
    "unlisted_usual",  # not listed, times usual: reserves often sit unlisted
)


@dataclass(frozen=True)
class Candidate:
    athlete: str
    team: str
    state: str  # one of STATES
    reason: str | None  # reason kind, when listed
    played_last: bool
    missed: int  # team games in a row he has not played, counting back from the last known
    usual: float  # usual minutes when he plays
    b2b: bool
    hours: float  # from the moment to tip-off

    def features(self) -> np.ndarray:
        x = np.zeros(len(FEATURES))
        x[0] = 1.0
        if self.state in FEATURES:
            x[FEATURES.index(self.state)] = 1.0
        if self.reason == "rest":
            x[FEATURES.index("rest")] = 1.0
        if self.reason == "g_league":
            x[FEATURES.index("g_league")] = 1.0
        missed_last = 0.0 if self.played_last else 1.0
        streak = math.log1p(self.missed)
        no_word = 1.0 if self.state in ("unsubmitted", "absent") else 0.0
        x[FEATURES.index("missed_last")] = missed_last
        x[FEATURES.index("missed_streak")] = streak
        x[FEATURES.index("missed_last_no_word")] = missed_last * no_word
        x[FEATURES.index("missed_streak_no_word")] = streak * no_word
        usual = self.usual / 36.0
        x[FEATURES.index("usual")] = usual
        x[FEATURES.index("b2b")] = 1.0 if self.b2b else 0.0
        x[FEATURES.index("b2b_usual")] = usual if self.b2b else 0.0
        if self.state == "questionable":
            x[FEATURES.index("questionable_hours")] = self.hours / 24.0
        x[FEATURES.index("missed_last_usual")] = missed_last * usual
        x[FEATURES.index("missed_streak_usual")] = streak * usual
        x[FEATURES.index("unlisted_usual")] = usual if self.state == "unlisted" else 0.0
        return x


@dataclass(frozen=True)
class Outlook:
    """A player's prospects for one game: the chance he plays, and his minutes if he does."""

    athlete: str
    chance: float
    minutes: float


# --- what was known when ----------------------------------------------------------


@dataclass
class _TeamGames:
    starts: list[datetime] = field(default_factory=list)
    games: list[GameRow] = field(default_factory=list)


class Knowledge:
    """Box scores, rosters and injury reports, to be asked what was known at a moment."""

    def __init__(
        self,
        data: HistoryData,
        names: Mapping[tuple[int, str], Mapping[str, str]],
        reports: Sequence[Known],
    ) -> None:
        self.data = data
        #: (season, team) -> athlete id -> name, of everyone who played for the team.
        self.names = names
        self.teams: dict[str, _TeamGames] = {}
        self._position: dict[tuple[str, str], int] = {}
        for game in data.games:
            for team in (game.home, game.away):
                log = self.teams.setdefault(team, _TeamGames())
                self._position[(team, game.espn_id)] = len(log.games)
                log.starts.append(game.start)
                log.games.append(game)
        #: athlete -> (starts, minutes) of the games he played, in order.
        self.played: dict[str, tuple[list[datetime], list[float]]] = {}
        #: athlete -> the team he played each of those games for.
        self._played_for: dict[str, list[str]] = {}
        for game in data.games:
            for team, athlete, stats in data.players.get(game.espn_id, []):
                if stats[_MINUTES] > 0:
                    starts, minutes = self.played.setdefault(athlete, ([], []))
                    starts.append(game.start)
                    minutes.append(float(stats[_MINUTES]))
                    self._played_for.setdefault(athlete, []).append(team)
        self.reports = sorted(reports, key=lambda r: r.made)
        self._made = [r.made for r in self.reports]
        self._entries: dict[int, dict[tuple, list]] = {}
        self._matched: dict[tuple, dict[str, str]] = {}
        #: team -> athlete id -> name: the rosters read at ``rosters_at`` (:meth:`use_rosters`).
        self.rosters: dict[str, dict[str, str]] = {}
        self.rosters_at: datetime | None = None
        #: team -> (who joined, who left): what its roster changed in the candidates last
        #: worked out by it, each as (athlete id, name, usual minutes) in order of minutes.
        self.moves: dict[str, tuple[tuple[tuple[str, str, float], ...], ...]] = {}

    # Rosters ----------------------------------------------------------------

    def use_rosters(self, rosters: Mapping[str, Mapping[str, str]], at: datetime) -> None:
        """Go by these rosters (team -> athlete id -> name) at ``at`` and after.

        Box scores keep a traded player on his old team until he plays for
        the new one; a roster read at the scan has him where he is. Earlier
        moments, and teams whose roster is missing or names fewer than
        :data:`ROSTER_MINIMUM` players, go by the box scores alone, as before.
        """
        self.rosters = {
            team: dict(players)
            for team, players in rosters.items()
            if len(players) >= ROSTER_MINIMUM
        }
        self.rosters_at = at
        self.moves = {}

    def roster_at(self, team: str, moment: datetime) -> dict[str, str] | None:
        """The team's roster as read for ``moment``: None before it was read, or when unread."""
        if self.rosters_at is None or moment < self.rosters_at:
            return None
        return self.rosters.get(team)

    def last_team(self, athlete: str, moment: datetime) -> tuple[str, datetime] | None:
        """The team of the last game he played whose box score was known at ``moment``, and its start."""
        record = self.played.get(athlete)
        if record is None:
            return None
        starts = record[0]
        end = bisect_right(starts, moment - RESULT_DELAY)
        if not end:
            return None
        return self._played_for[athlete][end - 1], starts[end - 1]

    def joined(self, athlete: str, team: str, moment: datetime, before: datetime) -> int | None:
        """Games in a row he has missed, if he joined ``team`` since his last game.

        He did when the last game he played (as known at ``moment``) was for
        another team and one of its last :data:`LOOK_BACK` games known before
        ``before``: its box scores would still count him as one of theirs. The
        games missed are counted there, but not a game whose report lists that
        team without him: he had left by then (traded players are off their old
        team's box score, but so is anyone injured, so only the report can
        tell). A game with no report on record counts. None otherwise, so a
        player back from a long absence is a candidate for his new team as for
        his old one: only when the report lists him.
        """
        last = self.last_team(athlete, moment)
        if last is None or last[0] == team:
            return None
        old, when = last
        window = self.known_games(old, moment, before)[-LOOK_BACK:]
        if not window or when < window[0].start:
            return None
        missed = 0
        for past in window:
            if past.start > when:
                word, listed = self.listing(past, old, past.start)
                if word != "listed" or athlete in listed:
                    missed += 1
        return missed

    # The report -------------------------------------------------------------

    def report_at(self, moment: datetime) -> Known | None:
        index = bisect_right(self._made, moment - KNOWN_AFTER)
        return self.reports[index - 1] if index else None

    def _by_game(self, report: Known) -> dict[tuple, list]:
        key = id(report)
        if key not in self._entries:
            table: dict[tuple, list] = {}
            for entry in report.entries:
                table.setdefault((entry.game_date, entry.away, entry.home), []).append(entry)
            self._entries[key] = table
        return self._entries[key]

    def _roster(self, season: int, team: str) -> dict[str, str]:
        roster = dict(self.names.get((season - 1, team), {}))
        roster.update(self.names.get((season, team), {}))
        return roster

    def listing(self, game: GameRow, team: str, moment: datetime) -> tuple[str, dict[str, tuple]]:
        """What the report known at ``moment`` says of ``team`` for ``game``.

        The first value is "listed" (with athlete id -> (status, reason kind)
        of the players it names), "unsubmitted" or "absent".
        """
        report = self.report_at(moment)
        if report is None:
            return "absent", {}
        day = game.start.astimezone(EASTERN).date()
        entries = self._by_game(report).get((day, game.away, game.home), [])
        if not entries:
            return "absent", {}
        own = [e for e in entries if e.team == team]
        if any(not e.submitted for e in own):
            return "unsubmitted", {}
        current = self.roster_at(team, moment)
        key = (report.made, game.espn_id, team, self.rosters_at if current is not None else None)
        if key not in self._matched:
            names = [e.player for e in own if e.player]
            roster = self._roster(game.season, team)
            if current is not None:
                # A player who joined since his last game is listed under his new team.
                roster.update(current)
            self._matched[key] = match_names(names, roster)
        matched = self._matched[key]
        listed = {}
        for e in own:
            athlete = matched.get(e.player or "")
            if athlete is not None and e.status is not None:
                listed[athlete] = (e.status.lower(), reason_kind(e.reason))
        return "listed", listed

    # Box scores -------------------------------------------------------------

    def known_games(self, team: str, moment: datetime, before: datetime) -> list[GameRow]:
        """The team's games whose results were known at ``moment``, before ``before``, newest last."""
        log = self.teams.get(team)
        if log is None:
            return []
        limit = min(moment - RESULT_DELAY, before - timedelta(seconds=1))
        return log.games[: bisect_right(log.starts, limit)]

    def previous_game(self, game: GameRow, team: str) -> GameRow | None:
        """The team's game before ``game`` on the schedule, played or not."""
        index = self._position[(team, game.espn_id)]
        return self.teams[team].games[index - 1] if index else None

    def usual_minutes(self, athlete: str, moment: datetime) -> float | None:
        record = self.played.get(athlete)
        if record is None:
            return None
        starts, minutes = record
        end = bisect_right(starts, moment - RESULT_DELAY)
        recent = minutes[max(0, end - MINUTES_GAMES) : end]
        if not recent:
            return None
        weights = [0.5 ** ((len(recent) - 1 - i) / MINUTES_HALF_LIFE) for i in range(len(recent))]
        return sum(w * m for w, m in zip(weights, recent)) / sum(weights)

    def minutes_in(self, game: GameRow) -> dict[str, float]:
        return {
            athlete: float(stats[_MINUTES])
            for _team, athlete, stats in self.data.players.get(game.espn_id, [])
            if stats[_MINUTES] > 0
        }

    def team_of(self, game: GameRow, athlete: str) -> str | None:
        for team, who, stats in self.data.players.get(game.espn_id, []):
            if who == athlete and stats[_MINUTES] > 0:
                return team
        return None

    def candidates(
        self, game: GameRow, team: str, moment: datetime, *, b2b: bool | None = None
    ) -> list[Candidate]:
        """Everyone who could play for ``team`` in ``game``, as known at ``moment``.

        ``b2b`` says whether the game is the second of a back-to-back for the
        team; left out, it is read from the schedule of games on record, which
        a game not yet played is not on.
        """
        known = self.known_games(team, moment, game.start)[-LOOK_BACK:]
        played_in = []
        for past in known:
            lines = self.data.players.get(past.espn_id, [])
            played_in.append({a for t, a, s in lines if t == team and s[_MINUTES] > 0})
        word, listed = self.listing(game, team, moment)
        pool: list[str] = []
        for group in reversed(played_in):
            pool += sorted(group - set(pool))
        pool += sorted(set(listed) - set(pool))
        #: Joined since his last game (traded or signed): athlete -> games in a row he has
        #: missed, counted on the team he played for last.
        arrived: dict[str, int] = {}
        current = self.roster_at(team, moment)
        if current is not None:
            left = [a for a in pool if a not in current and a not in listed]
            pool = [a for a in pool if a in current or a in listed]
            ours = set().union(*played_in)
            for athlete in sorted(set(current) | set(pool)):
                if athlete not in ours:
                    count = self.joined(athlete, team, moment, game.start)
                    if count is not None:
                        arrived[athlete] = count
            pool += [a for a in sorted(arrived) if a not in pool]
            names = {**self._roster(game.season, team), **current}

            def described(group: Iterable[str]) -> tuple[tuple[str, str, float], ...]:
                rows = [(a, names.get(a, a), self.usual_minutes(a, moment) or 0.0) for a in group]
                return tuple(sorted(rows, key=lambda row: (-row[2], row[1])))

            self.moves[team] = (described(arrived), described(left))
        if b2b is None:
            previous = self.previous_game(game, team)
            b2b = previous is not None and (game.day - previous.day).days == 1
        hours = (game.start - moment).total_seconds() / 3600.0
        out = []
        for athlete in pool:
            missed = 0
            for group in reversed(played_in):
                if athlete in group:
                    break
                missed += 1
            played_last = bool(played_in) and athlete in played_in[-1]
            if athlete in arrived:
                missed = arrived[athlete]
                played_last = missed == 0
            usual = self.usual_minutes(athlete, moment)
            if word == "listed":
                status, reason = listed.get(athlete, ("unlisted", None))
            else:
                status, reason = word, None
            out.append(
                Candidate(
                    athlete=athlete,
                    team=team,
                    state=status if status in STATES else "out",
                    reason=reason,
                    played_last=played_last,
                    missed=missed,
                    usual=usual if usual is not None else UNKNOWN_MINUTES,
                    b2b=b2b,
                    hours=hours,
                )
            )
        return out


def load_names(path: str | Path) -> dict[tuple[int, str], dict[str, str]]:
    """(season, team) -> athlete id -> name, of every player in a box score."""
    names: dict[tuple[int, str], dict[str, str]] = {}
    db = sqlite3.connect(str(path))
    try:
        for season, team, athlete, name in db.execute(
            "SELECT g.season, p.team, p.athlete_id, p.name FROM player_box p"
            " JOIN games g USING (espn_id) ORDER BY g.start"
        ):
            names.setdefault((season, team), {})[athlete] = name
    finally:
        db.close()
    return names


def load_reports(paths: Iterable[str | Path]) -> list[Known]:
    """Every published report in the archives at ``paths``."""
    out: dict[datetime, Known] = {}
    for path in paths:
        with InjuryArchive(path) as archive:
            for _made, slot in archive.made_times():
                known = archive.report(slot)
                if known is not None:
                    out[known.slot] = known
    return sorted(out.values(), key=lambda k: k.made)


# --- the regression -----------------------------------------------------------------


@dataclass(frozen=True)
class PlayModel:
    weights: np.ndarray

    def chance(self, candidate: Candidate) -> float:
        z = float(self.weights @ candidate.features())
        return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))

    def outlook(self, candidate: Candidate) -> Outlook:
        return Outlook(candidate.athlete, self.chance(candidate), candidate.usual)


def fit_play_model(
    x: np.ndarray, y: np.ndarray, *, penalty: float = 1.0, iterations: int = 50
) -> PlayModel:
    """Logistic regression by Newton's method, every weight but the intercept lightly penalised."""
    w = np.zeros(x.shape[1])
    ridge = np.full(x.shape[1], penalty)
    ridge[0] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
        gradient = x.T @ (p - y) + ridge * w
        hessian = (x * (p * (1 - p))[:, None]).T @ x + np.diag(ridge)
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return PlayModel(w)


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# --- training rows ------------------------------------------------------------------


def training_rows(
    knowledge: Knowledge,
    games: Iterable[GameRow],
    moments: Callable[[GameRow], Iterable[datetime]],
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str, datetime]]]:
    """Features and outcomes (played or not) of every candidate at every moment.

    The third value says which (game, athlete, moment) each row is.
    """
    rows: list[np.ndarray] = []
    played: list[float] = []
    keys: list[tuple[str, str, datetime]] = []
    for game in games:
        minutes = knowledge.minutes_in(game)
        if not minutes:
            continue  # no box score: nobody known to have played
        for moment in moments(game):
            for team in (game.home, game.away):
                for candidate in knowledge.candidates(game, team, moment):
                    rows.append(candidate.features())
                    played.append(1.0 if minutes.get(candidate.athlete, 0.0) > 0 else 0.0)
                    keys.append((game.espn_id, candidate.athlete, moment))
    if not rows:
        return np.zeros((0, len(FEATURES))), np.zeros(0), keys
    return np.vstack(rows), np.asarray(played), keys


# --- into the game model ------------------------------------------------------------

#: A player whose chance is between these, and whose minutes are at least
#: SCENARIO_MINUTES, is played and benched in turn rather than averaged.
SCENARIO_CHANCES = (0.15, 0.85)
SCENARIO_MINUTES = 20.0
#: Most such players per side.
SCENARIO_PLAYERS = 2


def expected_minutes(outlooks: Sequence[Outlook]) -> dict[str, float]:
    return {o.athlete: o.chance * o.minutes for o in outlooks if o.chance * o.minutes > 0}


def scenarios(
    home: Sequence[Outlook], away: Sequence[Outlook]
) -> list[tuple[float, dict[str, float], dict[str, float]]]:
    """(probability, home minutes, away minutes) of each way the doubtful regulars can go.

    Up to :data:`SCENARIO_PLAYERS` regulars a side whose chance is in
    :data:`SCENARIO_CHANCES` either play their minutes or sit; everyone else
    counts with chance times minutes. The probabilities add up to 1.
    """
    low, high = SCENARIO_CHANCES

    def split(side: Sequence[Outlook]) -> tuple[list[Outlook], dict[str, float]]:
        open_ = sorted(
            (o for o in side if low <= o.chance <= high and o.minutes >= SCENARIO_MINUTES),
            key=lambda o: (-o.minutes, o.athlete),
        )[:SCENARIO_PLAYERS]
        chosen = {o.athlete for o in open_}
        rest = expected_minutes([o for o in side if o.athlete not in chosen])
        return open_, rest

    home_open, home_rest = split(home)
    away_open, away_rest = split(away)
    undecided = [(o, "home") for o in home_open] + [(o, "away") for o in away_open]
    out = []
    for mask in range(2 ** len(undecided)):
        probability = 1.0
        h, a = dict(home_rest), dict(away_rest)
        for bit, (o, side) in enumerate(undecided):
            plays = bool(mask >> bit & 1)
            probability *= o.chance if plays else 1.0 - o.chance
            if plays:
                (h if side == "home" else a)[o.athlete] = o.minutes
        out.append((probability, h, a))
    return out
