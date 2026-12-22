"""A small made-up league in the shape the second version's game model reads."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from nbapoly.gamemodel import Closing, GameRow, HistoryData
from nbapoly.historydb import PLAYER_STATS

#: Offence and defence of each team, in points above an average side.
TEAMS = {"aaa": (6.0, 3.0), "bbb": (2.0, 1.0), "ccc": (-2.0, -1.0), "ddd": (-6.0, -3.0)}
PAIRS = [("aaa", "bbb", "ccc", "ddd"), ("aaa", "ccc", "bbb", "ddd"), ("aaa", "ddd", "bbb", "ccc")]
HOME_EDGE = 2.0
AVERAGE = 110.0
POSSESSIONS = 100.0
ROSTER = 6  # players a side, 40 minutes each


def expected_points(home: str, away: str) -> tuple[float, float]:
    """What the made-up sportsbook expects each side to score."""
    home_points = AVERAGE + TEAMS[home][0] - TEAMS[away][1] + HOME_EDGE / 2
    away_points = AVERAGE + TEAMS[away][0] - TEAMS[home][1] - HOME_EDGE / 2
    return home_points, away_points


def player_line(minutes: float, points: float, margin: float) -> np.ndarray:
    row = dict.fromkeys(PLAYER_STATS, 0.0)
    row.update(
        minutes=minutes,
        pts=points,
        fgm=points * 0.37,
        fga=points * 0.8,
        fg3m=points * 0.1,
        fg3a=points * 0.3,
        ftm=points * 0.15,
        fta=points * 0.2,
        oreb=1.5,
        dreb=5.0,
        ast=4.0,
        stl=1.2,
        blk=0.8,
        tov=2.0,
        pf=3.0,
        plus_minus=margin * minutes / 48.0,
    )
    return np.array([row[name] for name in PLAYER_STATS], dtype=float)


def league(
    days: int = 90,
    *,
    season: int = 2017,
    first: datetime = datetime(2016, 10, 26, 0, 30, tzinfo=timezone.utc),
    provider: str = "numberfire",
    first_id: int = 1000,
    noise: float = 0.0,
    seed: int = 7,
) -> HistoryData:
    """Two games a night; every side scores what the line expects, give or take ``noise``."""
    rng = np.random.default_rng(seed)
    games: list[GameRow] = []
    players: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    possessions: dict[str, float] = {}
    lines: dict[str, dict] = {}
    number = first_id
    for day in range(days):
        a, b, c, d = PAIRS[day % len(PAIRS)]
        matchups = [(a, b), (c, d)] if day % 2 == 0 else [(b, a), (d, c)]
        for slot, (home, away) in enumerate(matchups):
            number += 1
            espn_id = str(number)
            home_exp, away_exp = expected_points(home, away)
            home_score = round(home_exp + noise * rng.standard_normal())
            away_score = round(away_exp + noise * rng.standard_normal())
            if home_score == away_score:
                home_score += 1
            games.append(
                GameRow(
                    espn_id=espn_id,
                    season=season,
                    season_type=2,
                    start=first + timedelta(days=day, hours=2 * slot),
                    home=home,
                    away=away,
                    neutral=False,
                    home_score=home_score,
                    away_score=away_score,
                    home_regulation=home_score,
                    away_regulation=away_score,
                    periods=4,
                )
            )
            margin = home_score - away_score
            players[espn_id] = [
                (team, f"{team}{k}", player_line(40.0, score / ROSTER, sign * margin))
                for team, score, sign in ((home, home_score, 1), (away, away_score, -1))
                for k in range(ROSTER)
            ]
            possessions[espn_id] = POSSESSIONS
            lines[espn_id] = {provider: (-(home_exp - away_exp), home_exp + away_exp, None, None)}
    return HistoryData(games=games, players=players, possessions=possessions, lines=lines)


def closing_of(data: HistoryData, provider: str = "numberfire") -> dict[str, Closing]:
    return {
        gid: Closing(entry[provider][0], entry[provider][1])
        for gid, entry in data.lines.items()
        if provider in entry
    }


def merge(*parts: HistoryData) -> HistoryData:
    """Several made-up seasons as one history."""
    out = HistoryData(games=[], players={}, possessions={}, lines={})
    for part in parts:
        out.games += part.games
        out.players.update(part.players)
        out.possessions.update(part.possessions)
        for gid, entry in part.lines.items():
            out.lines.setdefault(gid, {}).update(entry)
    out.games.sort(key=lambda g: (g.start, g.espn_id))
    return out


def add_provider(
    data: HistoryData,
    name: str,
    *,
    spread_offset: float = 0.0,
    total_offset: float = 0.0,
    every: int = 1,
    season: int | None = None,
) -> None:
    """A second sportsbook: the first one's numbers moved by the offsets, on every ``every``-th game."""
    for k, game in enumerate(data.games):
        if season is not None and game.season != season or k % every:
            continue
        entry = data.lines.get(game.espn_id)
        if not entry:
            continue
        spread, total, _, _ = next(iter(entry.values()))
        entry[name] = (spread + spread_offset, total + total_offset, None, None)
