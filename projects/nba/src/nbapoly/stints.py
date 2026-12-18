"""Who was on the floor: a game's play-by-play cut into stints of ten players.

A stint is a stretch of a game in which the same five players of each side
were on the floor. The player model (:mod:`nbapoly.playermodel`) rates every
player by how the score moved while he was out there, so it needs every
stint's ten players, its length and the points each side scored in it.

ESPN's play-by-play (kept in ``data/history.sqlite``, see
:func:`nbapoly.historydb.compact_plays`) records substitutions as plays of
type 584 whose participants are the player coming in and the player going out,
in that order ("Tari Eason enters the game for Jabari Smith Jr."). It does not
say who starts a period. The first period starts with the box score's
starters. For a later period, a player was on the floor at its start if his
first appearance in it is anything but coming in: a shot, a foul, a rebound,
or going out. Technical fouls and ejections do not count, since a player on
the bench can draw one. A player who stood on the floor for a whole period
without a single recorded play is not seen that way; when a side comes out one
short, the player is taken from the side's five at the end of the period before
who did not appear in this one, if there is exactly one such player. A side
that comes out six or more strong had someone come on without a substitution
on record: the five seen first are kept. From 2017-18 to 2019-20 ESPN often
wrote a substitution as two half plays (:func:`pair_half_substitutions`).

A period whose fives cannot be made out, or in which a substitution takes off
a player who is not on the floor, gives no stints from that point on; it is
counted among the problems instead. Checked on 2026-12-07 against the box
scores of every game since 2015-16 (:func:`check`): see ``docs/results/players.md``.

Points come from the running score ESPN carries on every play. Points scored at
the moment of a substitution (free throws around it) go to the stint that
ends there, as the score on the substitution's own play already holds them.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .historydb import PLAY_FIELDS, unpack_plays

#: ESPN's play type for a substitution.
SUBSTITUTION = 584
#: Plays that a player on the bench can be named in.
_BENCH_WORDS = ("technical", "ejected", "ejection", "delay of game")

_PERIOD = PLAY_FIELDS.index("period")
_CLOCK = PLAY_FIELDS.index("clock")
_TYPE = PLAY_FIELDS.index("type")
_HOME_SCORE = PLAY_FIELDS.index("home_score")
_AWAY_SCORE = PLAY_FIELDS.index("away_score")
_ATHLETES = PLAY_FIELDS.index("athletes")
_TEXT = PLAY_FIELDS.index("text")

REGULATION_PERIOD = 720.0
OVERTIME_PERIOD = 300.0


def period_seconds(period: int) -> float:
    return REGULATION_PERIOD if period <= 4 else OVERTIME_PERIOD


@dataclass(frozen=True)
class Stint:
    """Ten players on the floor, for ``seconds``, and what each side scored meanwhile."""

    home: tuple[str, ...]
    away: tuple[str, ...]
    seconds: float
    home_points: int
    away_points: int


@dataclass(frozen=True)
class GameStints:
    espn_id: str
    stints: tuple[Stint, ...]
    #: Periods that gave no stints (or none after some point), with why.
    problems: tuple[str, ...]


def _athletes(play: Sequence[Any]) -> list[str]:
    return [str(a) for a in (play[_ATHLETES] or []) if a]


def pair_half_substitutions(
    plays: Sequence[Sequence[Any]], team_of: Mapping[str, str]
) -> list[Sequence[Any]]:
    """Substitutions written in two halves, put back together.

    From 2017-18 to 2019-20 ESPN often wrote a substitution as two plays at the
    same moment, one naming only the player coming in ("Josh Richardson enters
    the game for ") and one only the player going out ("enters the game for
    Rodney McGruder"). Halves of the same side at the same clock are paired in
    the order they come; the pair takes the place of its second half. A half
    left without a partner stays as it is, and is then a substitution that
    cannot be followed.
    """
    out: list[Sequence[Any]] = []
    waiting: dict[tuple[str, Any, str], list[str]] = {}
    for play in plays:
        athletes = _athletes(play)
        if play[_TYPE] != SUBSTITUTION or len(athletes) != 1:
            out.append(play)
            continue
        text = str(play[_TEXT] or "").strip()
        if text.startswith("enters the game for"):
            half, other = "out", "in"
        elif text.endswith("enters the game for"):
            half, other = "in", "out"
        else:
            out.append(play)
            continue
        team = team_of.get(athletes[0], "")
        partners = waiting.get((team, play[_CLOCK], other))
        if partners:
            partner = partners.pop(0)
            merged = list(play)
            pair = [athletes[0], partner] if half == "in" else [partner, athletes[0]]
            merged[_ATHLETES] = [int(a) if a.isdigit() else a for a in pair]
            out = [p for p in out if not (p is not None and _is_half(p, partner, play[_CLOCK]))]
            out.append(merged)
        else:
            waiting.setdefault((team, play[_CLOCK], half), []).append(athletes[0])
            out.append(play)
    return out


def _is_half(play: Sequence[Any], athlete: str, clock: Any) -> bool:
    return play[_TYPE] == SUBSTITUTION and play[_CLOCK] == clock and _athletes(play) == [athlete]


def _on_bench_play(play: Sequence[Any]) -> bool:
    text = str(play[_TEXT] or "").lower()
    return any(word in text for word in _BENCH_WORDS)


def period_starters(
    plays: Sequence[Sequence[Any]], team_of: Mapping[str, str], team: str
) -> list[str]:
    """Who of ``team`` was on the floor when the period of ``plays`` began, as far as plays say.

    More than five means someone came on without a substitution on record;
    the five whose first appearance came earliest are kept, since the one
    who came on unseen is first seen later.
    """
    first: dict[str, tuple[str, int]] = {}
    for index, play in enumerate(plays):
        athletes = _athletes(play)
        if play[_TYPE] == SUBSTITUTION and len(athletes) >= 2:
            first.setdefault(athletes[0], ("in", index))
            first.setdefault(athletes[1], ("out", index))
        elif not _on_bench_play(play):
            for athlete in athletes:
                first.setdefault(athlete, ("play", index))
    seen = sorted(
        (index, a) for a, (how, index) in first.items() if how != "in" and team_of.get(a) == team
    )
    return sorted(a for _, a in seen[:5])


def game_stints(
    espn_id: str,
    plays: Sequence[Sequence[Any]],
    team_of: Mapping[str, str],
    starters: Mapping[str, Iterable[str]],
    home: str,
    away: str,
) -> GameStints:
    """The stints of one game.

    ``team_of`` gives each player's side (team code) from the box score, and
    ``starters`` each side's five starters.
    """
    by_period: dict[int, list[Sequence[Any]]] = {}
    for play in pair_half_substitutions(plays, team_of):
        period = play[_PERIOD]
        if isinstance(period, int) and period > 0:
            by_period.setdefault(period, []).append(play)
    stints: list[Stint] = []
    problems: list[str] = []
    previous: dict[str, list[str]] = {}
    home_score = away_score = 0
    for period in sorted(by_period):
        group = by_period[period]
        five: dict[str, list[str]] = {}
        for team in (home, away):
            seen = period_starters(group, team_of, team)
            if period == 1 and len(set(starters.get(team, ()))) == 5:
                five[team] = sorted(set(starters[team]))
                continue
            if len(seen) == 4 and previous.get(team):
                silent = [a for a in previous[team] if a not in _named(group)]
                if len(silent) == 1:
                    seen = sorted(seen + silent)
            five[team] = seen
        bad = [f"{team} {len(five[team])}" for team in (home, away) if len(five[team]) != 5]
        if bad:
            problems.append(f"第 {period} 节开局阵容认不出（{'，'.join(bad)} 人）")
            previous = {}
            home_score, away_score = _last_score(group, home_score, away_score)
            continue
        clock = period_seconds(period)
        start_home, start_away = home_score, away_score
        broken = False
        for play in group:
            score_home = play[_HOME_SCORE] if play[_HOME_SCORE] is not None else home_score
            score_away = play[_AWAY_SCORE] if play[_AWAY_SCORE] is not None else away_score
            if play[_TYPE] == SUBSTITUTION:
                athletes = _athletes(play)
                if len(athletes) < 2:
                    continue
                coming, going = athletes[0], athletes[1]
                team = team_of.get(going) or team_of.get(coming)
                at = play[_CLOCK] if play[_CLOCK] is not None else clock
                if at < clock:
                    stints.append(
                        Stint(
                            tuple(five[home]),
                            tuple(five[away]),
                            clock - at,
                            score_home - start_home,
                            score_away - start_away,
                        )
                    )
                    clock = at
                    start_home, start_away = score_home, score_away
                if team not in five or going not in five[team] or coming in five[team]:
                    problems.append(f"第 {period} 节有一次换人对不上场上的人")
                    broken = True
                    break
                five[team] = sorted([a for a in five[team] if a != going] + [coming])
            home_score, away_score = score_home, score_away
        if not broken and clock > 0:
            stints.append(
                Stint(
                    tuple(five[home]),
                    tuple(five[away]),
                    clock,
                    home_score - start_home,
                    away_score - start_away,
                )
            )
        home_score, away_score = _last_score(group, home_score, away_score)
        previous = {} if broken else {team: list(five[team]) for team in (home, away)}
    return GameStints(espn_id, tuple(stints), tuple(problems))


def _named(plays: Sequence[Sequence[Any]]) -> set[str]:
    out: set[str] = set()
    for play in plays:
        out.update(_athletes(play))
    return out


def _last_score(plays: Sequence[Sequence[Any]], home: int, away: int) -> tuple[int, int]:
    for play in reversed(plays):
        if play[_HOME_SCORE] is not None and play[_AWAY_SCORE] is not None:
            return play[_HOME_SCORE], play[_AWAY_SCORE]
    return home, away


# --- the whole history -----------------------------------------------------------------


def load_game(db: sqlite3.Connection, espn_id: str) -> GameStints | None:
    """One game's stints from the history database; None without play-by-play."""
    row = db.execute("SELECT home, away FROM games WHERE espn_id = ?", (espn_id,)).fetchone()
    blob = db.execute("SELECT data FROM plays WHERE espn_id = ?", (espn_id,)).fetchone()
    if row is None or blob is None:
        return None
    home, away = row
    team_of: dict[str, str] = {}
    starters: dict[str, list[str]] = {home: [], away: []}
    for team, athlete, starter in db.execute(
        "SELECT team, athlete_id, starter FROM player_box WHERE espn_id = ?", (espn_id,)
    ):
        team_of[athlete] = team
        if starter and team in starters:
            starters[team].append(athlete)
    return game_stints(espn_id, unpack_plays(blob[0]), team_of, starters, home, away)


STINTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS stints (
    espn_id     TEXT NOT NULL,
    position    INTEGER NOT NULL,
    home        TEXT NOT NULL,   -- five athlete ids, comma-separated
    away        TEXT NOT NULL,
    seconds     REAL NOT NULL,
    home_points INTEGER NOT NULL,
    away_points INTEGER NOT NULL,
    PRIMARY KEY (espn_id, position)
);
CREATE TABLE IF NOT EXISTS stint_games (
    espn_id  TEXT PRIMARY KEY,
    problems TEXT NOT NULL,       -- '' when every period was read
    version  INTEGER NOT NULL
);
"""

#: Raised whenever the way stints are cut changes, so that old ones are cut again.
VERSION = 3


def build(history: str | Path, out: str | Path, *, rebuild: bool = False) -> tuple[int, int]:
    """Cut every game of the history database not yet cut into ``out``.

    Returns (games cut now, games with a period that could not be read).
    """
    source = sqlite3.connect(str(history))
    target = sqlite3.connect(str(out))
    try:
        target.executescript(STINTS_SCHEMA)
        done = {
            espn_id
            for espn_id, version in target.execute("SELECT espn_id, version FROM stint_games")
            if version == VERSION and not rebuild
        }
        ids = [
            espn_id
            for (espn_id,) in source.execute("SELECT espn_id FROM plays ORDER BY espn_id")
            if espn_id not in done
        ]
        cut = troubled = 0
        for espn_id in ids:
            game = load_game(source, espn_id)
            if game is None:
                continue
            target.execute("DELETE FROM stints WHERE espn_id = ?", (espn_id,))
            target.executemany(
                "INSERT INTO stints VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        espn_id,
                        i,
                        ",".join(s.home),
                        ",".join(s.away),
                        s.seconds,
                        s.home_points,
                        s.away_points,
                    )
                    for i, s in enumerate(game.stints)
                ],
            )
            target.execute(
                "INSERT OR REPLACE INTO stint_games VALUES (?, ?, ?)",
                (espn_id, "；".join(game.problems), VERSION),
            )
            cut += 1
            troubled += bool(game.problems)
            if cut % 500 == 0:
                target.commit()
        target.commit()
        return cut, troubled
    finally:
        source.close()
        target.close()


def load(path: str | Path) -> dict[str, list[Stint]]:
    """Every game's stints from a file made by :func:`build`."""
    db = sqlite3.connect(str(path))
    try:
        out: dict[str, list[Stint]] = {}
        for espn_id, home, away, seconds, hp, ap in db.execute(
            "SELECT espn_id, home, away, seconds, home_points, away_points FROM stints"
            " ORDER BY espn_id, position"
        ):
            out.setdefault(espn_id, []).append(
                Stint(tuple(home.split(",")), tuple(away.split(",")), seconds, hp, ap)
            )
        return out
    finally:
        db.close()


@dataclass(frozen=True)
class Check:
    games: int
    games_with_problems: int
    #: Share of the box scores' minutes the stints account for.
    minutes_covered: float
    #: Players whose stint minutes are more than a minute off their box score's, in clean games.
    players_off: int
    players: int
    #: Games whose stints' points add up to the final score, of clean games.
    scores_match: int
    clean_games: int


def check(history: str | Path, stints_path: str | Path) -> Check:
    """Stints against the box scores: minutes per player and the final score."""
    source = sqlite3.connect(str(history))
    all_stints = load(stints_path)
    try:
        problems = dict(
            sqlite3.connect(str(stints_path)).execute("SELECT espn_id, problems FROM stint_games")
        )
        box_minutes: dict[str, dict[str, float]] = {}
        for espn_id, athlete, minutes in source.execute(
            "SELECT espn_id, athlete_id, minutes FROM player_box WHERE played = 1"
        ):
            box_minutes.setdefault(espn_id, {})[athlete] = float(minutes or 0.0)
        finals = {
            espn_id: (hs, as_)
            for espn_id, hs, as_ in source.execute(
                "SELECT espn_id, home_score, away_score FROM games"
            )
        }
    finally:
        source.close()
    covered = total = 0.0
    off = players = matched = clean = troubled = 0
    for espn_id, stints in all_stints.items():
        box = box_minutes.get(espn_id, {})
        on: dict[str, float] = {}
        for s in stints:
            for athlete in s.home + s.away:
                on[athlete] = on.get(athlete, 0.0) + s.seconds / 60.0
        total += sum(box.values())
        covered += sum(min(on.get(a, 0.0), m) for a, m in box.items())
        if problems.get(espn_id):
            troubled += 1
            continue
        clean += 1
        for athlete, minutes in box.items():
            players += 1
            off += abs(on.get(athlete, 0.0) - minutes) > 1.0
        final = finals.get(espn_id)
        points = (sum(s.home_points for s in stints), sum(s.away_points for s in stints))
        matched += final is not None and points == tuple(final)
    return Check(
        games=len(all_stints),
        games_with_problems=troubled,
        minutes_covered=covered / total if total else 0.0,
        players_off=off,
        players=players,
        scores_match=matched,
        clean_games=clean,
    )
