"""The player model: what each player is worth on the floor, and what a game is worth without him.

On 2026-12-07 Ak asked for a player model next to the AI reading of the news:
every player rated by how many more points his team wins by per 100
possessions while he is on the floor, the minutes of anyone missing handed to
the rest of the rotation as it usually runs, and the team's strength turned
into a handicap and a chance of winning. The previous study
(``analysis-v4/player-modeling`` in the project files) found that the market
already prices line-ups in full, so this model is recorded at every scan and
tested on new games before it is used for anything
(``docs/preregistration/players.md``).

**Ratings** (:func:`fit_ratings`). Regularised adjusted plus-minus with a
box-score prior, fitted on the stints of :mod:`nbapoly.stints`:

* every stint is a row: the home side's points minus the away side's, per 100
  possessions, weighted by the stint's possessions (its seconds at the game's
  pace) and by its age (half-life :attr:`RatingSettings.half_life_days`);
* a player on the floor for the home side counts +1, for the away side -1, and
  a home edge is fitted for games not at a neutral site;
* each player's rating is his box-score part, ``z . b``, plus his own part
  ``u``. ``z`` is his box-score line per 100 possessions on the floor, less the
  league's, pulled toward the league as if he had
  :attr:`RatingSettings.prior_poss` possessions of average play, and his
  minutes a game; ``b`` is fitted with the rest. ``u`` is penalised as if every
  player had :attr:`RatingSettings.ridge` possessions of zero on record, so a
  player little seen is rated from his box score, and one seen a lot from how
  the score went with him on the floor.

Everything a fit uses comes from games that started before the moment it is
made for, and only from the last :attr:`RatingSettings.window_days`.

**A game** (:func:`margin`). Each side's strength is the sum of its players'
ratings weighted by their share of the side's minutes (five players' worth);
the home margin is the difference, plus the home edge, times the possessions a
team has in a game (the league's recent pace), times a scale fitted to results
(:attr:`Calibration.scale`), plus a fitted rest effect. Who plays and for how
long comes from :mod:`nbapoly.rotation`.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from . import stints as stints_module

#: A game's result (and box score) counts as known this long after it starts.
RESULT_DELAY = timedelta(hours=3)
#: The box-score stats in a player's prior, per 100 possessions on the floor.
BOX_STATS = ("pts", "fga", "fta", "fg3a", "fg3m", "oreb", "dreb", "ast", "stl", "blk", "tov",
             "pf")  # fmt: skip
#: Prior features: the box-score stats, then minutes a game.
FEATURES = BOX_STATS + ("minutes",)
REGULATION_MINUTES = 48.0


@dataclass(frozen=True)
class RatingSettings:
    window_days: int = 1095
    half_life_days: float = 365.0
    #: Possessions of zero own part every player starts with.
    ridge: float = 3000.0
    #: Penalty on the box-score weights (features standardised), relative to the rows' weight.
    box_ridge: float = 1.0
    #: Possessions of league-average box score every player starts with.
    prior_poss: float = 500.0


@dataclass(frozen=True)
class GameInfo:
    espn_id: str
    start: datetime
    season: int
    season_type: int
    home: str
    away: str
    neutral: bool
    home_score: int
    away_score: int
    periods: int
    #: Possessions per side, from the team box score; None when it is missing.
    possessions: float | None

    @property
    def minutes(self) -> float:
        return REGULATION_MINUTES + 5.0 * max(self.periods - 4, 0)

    @property
    def margin(self) -> int:
        return self.home_score - self.away_score


@dataclass
class History:
    """Games, box scores and stints, as arrays for fitting."""

    games: list[GameInfo]
    by_id: dict[str, int]
    starts: np.ndarray  # seconds since the epoch, per game
    players: list[str]  # athlete ids, by global index
    player_index: dict[str, int]
    # box rows: game index, player index, team code, minutes, stats (len BOX_STATS)
    box_game: np.ndarray
    box_player: np.ndarray
    box_team: list[str]
    box_minutes: np.ndarray
    box_stats: np.ndarray
    box_position: list[str]
    # stints: game index, home five, away five (player indices), seconds, points
    stint_game: np.ndarray
    stint_home: np.ndarray
    stint_away: np.ndarray
    stint_seconds: np.ndarray
    stint_margin: np.ndarray
    names: dict[str, str] = field(default_factory=dict)
    #: Each side's points in each stint (the offence and defence ratings need them apart).
    stint_home_points: np.ndarray | None = None
    stint_away_points: np.ndarray | None = None

    @classmethod
    def load(cls, history: str | Path, stints_path: str | Path) -> "History":
        db = sqlite3.connect(str(history))
        try:
            possessions: dict[str, list[float]] = {}
            for espn_id, fga, oreb, tov, fta in db.execute(
                "SELECT espn_id, fga, oreb, tov, fta FROM team_box"
            ):
                if None not in (fga, oreb, tov, fta):
                    possessions.setdefault(espn_id, []).append(fga - oreb + tov + 0.44 * fta)
            games = []
            for row in db.execute(
                "SELECT espn_id, start, season, season_type, home, away, neutral, home_score,"
                " away_score, periods FROM games ORDER BY start, espn_id"
            ):
                sides = possessions.get(row[0], [])
                games.append(
                    GameInfo(
                        espn_id=row[0],
                        start=datetime.fromisoformat(row[1]),
                        season=row[2],
                        season_type=row[3],
                        home=row[4],
                        away=row[5],
                        neutral=bool(row[6]),
                        home_score=row[7],
                        away_score=row[8],
                        periods=row[9],
                        possessions=sum(sides) / 2.0 if len(sides) == 2 else None,
                    )
                )
            by_id = {g.espn_id: i for i, g in enumerate(games)}
            players: list[str] = []
            index: dict[str, int] = {}
            names: dict[str, str] = {}

            def player(athlete: str) -> int:
                if athlete not in index:
                    index[athlete] = len(players)
                    players.append(athlete)
                return index[athlete]

            columns = ", ".join(BOX_STATS)
            b_game, b_player, b_team, b_minutes, b_stats, b_position = [], [], [], [], [], []
            for row in db.execute(
                f"SELECT espn_id, team, athlete_id, name, position, minutes, {columns}"
                " FROM player_box WHERE played = 1 AND minutes > 0"
            ):
                g = by_id.get(row[0])
                if g is None or any(v is None for v in row[6:]):
                    continue
                b_game.append(g)
                b_player.append(player(row[2]))
                b_team.append(row[1])
                names[row[2]] = row[3]
                b_position.append(row[4] or "")
                b_minutes.append(float(row[5]))
                b_stats.append([float(v) for v in row[6:]])
        finally:
            db.close()
        s_game, s_home, s_away, s_seconds, s_margin = [], [], [], [], []
        s_home_points, s_away_points = [], []
        for espn_id, game_stints in stints_module.load(stints_path).items():
            g = by_id.get(espn_id)
            if g is None:
                continue
            for s in game_stints:
                if len(s.home) != 5 or len(s.away) != 5 or s.seconds <= 0:
                    continue
                s_game.append(g)
                s_home.append([player(a) for a in s.home])
                s_away.append([player(a) for a in s.away])
                s_seconds.append(s.seconds)
                s_margin.append(s.home_points - s.away_points)
                s_home_points.append(s.home_points)
                s_away_points.append(s.away_points)
        return cls(
            games=games,
            by_id=by_id,
            starts=np.array([g.start.timestamp() for g in games]),
            players=players,
            player_index=index,
            box_game=np.array(b_game, dtype=np.int64),
            box_player=np.array(b_player, dtype=np.int64),
            box_team=b_team,
            box_minutes=np.array(b_minutes),
            box_stats=np.array(b_stats).reshape(-1, len(BOX_STATS)),
            box_position=b_position,
            stint_game=np.array(s_game, dtype=np.int64),
            stint_home=np.array(s_home, dtype=np.int64).reshape(-1, 5),
            stint_away=np.array(s_away, dtype=np.int64).reshape(-1, 5),
            stint_seconds=np.array(s_seconds),
            stint_margin=np.array(s_margin, dtype=float),
            names=names,
            stint_home_points=np.array(s_home_points, dtype=float),
            stint_away_points=np.array(s_away_points, dtype=float),
        )


@dataclass(frozen=True)
class Ratings:
    """Every player's net points per 100 possessions on the floor, as of a moment."""

    as_of: datetime
    #: athlete id -> rating (box-score part plus own part).
    rating: dict[str, float]
    #: athlete id -> the box-score part alone.
    box_part: dict[str, float]
    #: athlete id -> possessions on the floor in the window (age-weighted).
    possessions: dict[str, float]
    #: The home edge, in points per 100 possessions.
    home_edge: float
    #: Possessions per side in a 48-minute game, the league's recent average.
    pace: float
    #: The rating of a player the window has never seen.
    unknown: float
    weights: tuple[float, ...] = ()

    def of(self, athlete: str) -> float:
        return self.rating.get(athlete, self.unknown)


def _decay(ages_days: np.ndarray, half_life: float) -> np.ndarray:
    return np.power(0.5, ages_days / half_life)


def fit_ratings(
    history: History,
    as_of: datetime,
    settings: RatingSettings = RatingSettings(),
    *,
    margins: np.ndarray | None = None,
    controls: np.ndarray | None = None,
) -> Ratings:
    """Ratings from every game that started :data:`RESULT_DELAY` or more before ``as_of``.

    For a rating of another kind (:mod:`nbapoly.spreadform`): ``margins`` are scores to rate
    by in place of the stints' own, and ``controls`` (a row a stint) are fitted beside the
    home edge, without a penalty, so that what they explain is not put on the players.
    """
    s = settings
    known_until = (as_of - RESULT_DELAY).timestamp()
    window_start = known_until - s.window_days * 86400.0
    in_window = (history.starts < known_until) & (history.starts >= window_start)
    game_age = (known_until - history.starts) / 86400.0
    game_weight = np.where(in_window, _decay(game_age, s.half_life_days), 0.0)
    pace_per_minute = np.array(
        [(g.possessions / g.minutes) if g.possessions else np.nan for g in history.games]
    )

    # --- box-score prior features ---------------------------------------------------
    rows = game_weight[history.box_game] > 0
    bg, bp = history.box_game[rows], history.box_player[rows]
    bw = game_weight[bg]
    on_floor = history.box_minutes[rows] * np.nan_to_num(pace_per_minute[bg], nan=2.05)
    stats = history.box_stats[rows]
    n_all = len(history.players)
    poss = np.bincount(bp, weights=bw * on_floor, minlength=n_all)
    sums = np.stack(
        [np.bincount(bp, weights=bw * stats[:, j], minlength=n_all) for j in range(stats.shape[1])],
        axis=1,
    )
    games_played = np.bincount(bp, weights=bw, minlength=n_all)
    minutes_played = np.bincount(bp, weights=bw * history.box_minutes[rows], minlength=n_all)
    league_rate = sums.sum(axis=0) / max(poss.sum(), 1e-9)
    rate = (sums + s.prior_poss * league_rate) / (poss + s.prior_poss)[:, None]
    box = (rate - league_rate) * 100.0
    mpg = np.where(games_played > 0, minutes_played / np.maximum(games_played, 1e-9), 0.0)

    # --- the stints in the window ---------------------------------------------------
    take = game_weight[history.stint_game] > 0
    sg = history.stint_game[take]
    stint_poss = history.stint_seconds[take] / 60.0 * pace_per_minute[sg]
    ok = np.isfinite(stint_poss) & (stint_poss > 0)
    sg, stint_poss = sg[ok], stint_poss[ok]
    home5 = history.stint_home[take][ok]
    away5 = history.stint_away[take][ok]
    margin = (history.stint_margin if margins is None else margins)[take][ok]
    w = stint_poss * game_weight[sg]
    y = 100.0 * margin / stint_poss
    h = np.array([0.0 if history.games[g].neutral else 1.0 for g in sg])

    seen = np.unique(np.concatenate([home5.ravel(), away5.ravel()]))
    local = np.full(n_all, -1, dtype=np.int64)
    local[seen] = np.arange(len(seen))
    p = len(seen)
    idx = np.concatenate([local[home5], local[away5]], axis=1)  # (n, 10)
    sign = np.concatenate([np.ones((len(w), 5)), -np.ones((len(w), 5))], axis=1)
    gram = np.zeros((p, p))
    chunk = 20000
    for start in range(0, len(w), chunk):
        i = idx[start : start + chunk]
        sv = sign[start : start + chunk] * np.sqrt(w[start : start + chunk])[:, None]
        flat = (i[:, :, None] * p + i[:, None, :]).ravel()
        vals = (sv[:, :, None] * sv[:, None, :]).ravel()
        gram += np.bincount(flat, weights=vals, minlength=p * p).reshape(p, p)
    xwy = np.bincount(idx.ravel(), weights=(sign * (w * y)[:, None]).ravel(), minlength=p)
    xwh = np.bincount(idx.ravel(), weights=(sign * (w * h)[:, None]).ravel(), minlength=p)

    z = np.column_stack([box[seen], mpg[seen] / REGULATION_MINUTES])
    centre = np.average(z, axis=0, weights=np.maximum(poss[seen], 1e-9))
    z = z - centre
    spread = np.sqrt(np.average(z**2, axis=0, weights=np.maximum(poss[seen], 1e-9)))
    spread[spread < 1e-9] = 1.0
    zs = z / spread
    k = zs.shape[1]

    size = 1 + k + p
    a = np.zeros((size, size))
    rhs = np.zeros(size)
    a[0, 0] = float(w @ (h * h))
    rhs[0] = float(w @ (h * y))
    zg = zs.T @ gram
    a[0, 1 : 1 + k] = a[1 : 1 + k, 0] = zs.T @ xwh
    a[0, 1 + k :] = a[1 + k :, 0] = xwh
    a[1 : 1 + k, 1 : 1 + k] = zg @ zs
    a[1 : 1 + k, 1 + k :] = zg
    a[1 + k :, 1 : 1 + k] = zg.T
    a[1 + k :, 1 + k :] = gram
    a[1 + k :, 1 + k :] += np.eye(p) * s.ridge
    a[1 : 1 + k, 1 : 1 + k] += np.eye(k) * s.box_ridge * float(w.sum()) / max(len(w), 1)
    rhs[1 : 1 + k] = zs.T @ xwy
    rhs[1 + k :] = xwy
    if controls is not None:
        beside = controls[take][ok]
        weighted = beside * w[:, None]
        on_players = np.column_stack(
            [
                np.bincount(idx.ravel(), weights=(sign * column[:, None]).ravel(), minlength=p)
                for column in weighted.T
            ]
        )
        across = np.vstack([h @ weighted, zs.T @ on_players, on_players])
        a = np.block([[a, across], [across.T, beside.T @ weighted]])
        rhs = np.concatenate([rhs, weighted.T @ y])
    theta = np.linalg.solve(a, rhs)
    edge, b, u = theta[0], theta[1 : 1 + k], theta[1 + k : size]
    box_part = zs @ b
    total = box_part + u

    rating = {history.players[g]: float(total[j]) for j, g in enumerate(seen)}
    box_only = {history.players[g]: float(box_part[j]) for j, g in enumerate(seen)}
    possessions = {history.players[g]: float(poss[g]) for g in seen}
    # A player never seen: as the players with little time in the window are rated.
    little = np.array([poss[g] for g in seen]) < 300.0
    unknown = float(np.median(total[little])) if little.any() else -2.0
    recent = (history.starts < known_until) & (history.starts >= known_until - 60 * 86400.0)
    paces = pace_per_minute[recent]
    paces = paces[np.isfinite(paces)]
    pace = float(np.mean(paces) * REGULATION_MINUTES) if len(paces) else 99.0
    return Ratings(
        as_of=as_of,
        rating=rating,
        box_part=box_only,
        possessions=possessions,
        home_edge=float(edge),
        pace=pace,
        unknown=unknown,
        weights=tuple(float(v) for v in b / spread),
    )


# --- offence and defence -----------------------------------------------------------------


@dataclass(frozen=True)
class ScoringSettings:
    """The offence and defence ratings' settings (:func:`fit_scoring_ratings`)."""

    window_days: int = 1095
    half_life_days: float = 365.0
    #: Minutes of zero own part every player starts with, offence and defence alike.
    ridge: float = 1500.0
    #: Penalty on the box-score weights (features standardised), relative to the rows' weight.
    box_ridge: float = 1.0
    #: Possessions of league-average box score every player starts with.
    prior_poss: float = 500.0
    #: Days of games the league's scoring now is read from.
    recent_days: float = 60.0


@dataclass(frozen=True)
class ScoringRatings:
    """Every player's offence and defence, in points per 48 minutes, as of a moment.

    A side's points per 48 minutes are :attr:`level`, plus its edge for playing
    at home or away, plus its five players' offence, less the other five's
    defence (each weighted by minutes, five players' worth: :func:`side_rating`).
    """

    as_of: datetime
    offence: dict[str, float]
    defence: dict[str, float]
    #: Points per 48 minutes a side scores, the league's of the last ``recent_days``,
    #: less what its players' ratings add on average.
    level: float
    #: Points per 48 minutes the home side scores above the level, and the away side.
    home_edge: float
    away_edge: float
    #: The ratings of a player the window has never seen.
    unknown_offence: float
    unknown_defence: float
    #: Points scored after regulation, per game, the league's of the last ``recent_days``.
    overtime: float = 0.0

    def offence_of(self, athlete: str) -> float:
        return self.offence.get(athlete, self.unknown_offence)

    def defence_of(self, athlete: str) -> float:
        return self.defence.get(athlete, self.unknown_defence)


def _box_prior(
    history: History, game_weight: np.ndarray, prior_poss: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each player's box-score line per 100 possessions less the league's, minutes a game, possessions."""
    pace_per_minute = np.array(
        [(g.possessions / g.minutes) if g.possessions else np.nan for g in history.games]
    )
    rows = game_weight[history.box_game] > 0
    bg, bp = history.box_game[rows], history.box_player[rows]
    bw = game_weight[bg]
    on_floor = history.box_minutes[rows] * np.nan_to_num(pace_per_minute[bg], nan=2.05)
    stats = history.box_stats[rows]
    n_all = len(history.players)
    poss = np.bincount(bp, weights=bw * on_floor, minlength=n_all)
    sums = np.stack(
        [np.bincount(bp, weights=bw * stats[:, j], minlength=n_all) for j in range(stats.shape[1])],
        axis=1,
    )
    games_played = np.bincount(bp, weights=bw, minlength=n_all)
    minutes_played = np.bincount(bp, weights=bw * history.box_minutes[rows], minlength=n_all)
    league_rate = sums.sum(axis=0) / max(poss.sum(), 1e-9)
    rate = (sums + prior_poss * league_rate) / (poss + prior_poss)[:, None]
    box = (rate - league_rate) * 100.0
    mpg = np.where(games_played > 0, minutes_played / np.maximum(games_played, 1e-9), 0.0)
    return box, mpg, poss


def fit_scoring_ratings(
    history: History, as_of: datetime, settings: ScoringSettings = ScoringSettings()
) -> ScoringRatings:
    """Offence and defence ratings from every game that started :data:`RESULT_DELAY` before ``as_of``.

    As :func:`fit_ratings`, but every stint is two rows, one for each side's
    points per 48 minutes: the side's five players count +1 on their offence,
    the other five -1 on their defence. Each player's offence and defence are
    a box-score part (weights of their own) and an own part penalised as if
    he had :attr:`ScoringSettings.ridge` minutes of zero on record. Rows are
    weighted by the stint's minutes and its age.
    """
    s = settings
    if history.stint_home_points is None or history.stint_away_points is None:
        raise ValueError("the history keeps no points by side")
    known_until = (as_of - RESULT_DELAY).timestamp()
    window_start = known_until - s.window_days * 86400.0
    in_window = (history.starts < known_until) & (history.starts >= window_start)
    game_age = (known_until - history.starts) / 86400.0
    game_weight = np.where(in_window, _decay(game_age, s.half_life_days), 0.0)
    box, mpg, poss = _box_prior(history, game_weight, s.prior_poss)

    take = (game_weight[history.stint_game] > 0) & (history.stint_seconds > 0)
    sg = history.stint_game[take]
    minutes = history.stint_seconds[take] / 60.0
    home5 = history.stint_home[take]
    away5 = history.stint_away[take]
    n = len(sg)
    h = np.array([0.0 if history.games[g].neutral else 1.0 for g in sg])
    stint_w = minutes * game_weight[sg]

    seen = np.unique(np.concatenate([home5.ravel(), away5.ravel()]))
    local = np.full(len(history.players), -1, dtype=np.int64)
    local[seen] = np.arange(len(seen))
    p = len(seen)
    q = 2 * p
    # Rows: the home side's points, then the away side's. Columns: offence 0..p-1, defence p..2p-1.
    idx = np.concatenate(
        [
            np.concatenate([local[home5], p + local[away5]], axis=1),
            np.concatenate([local[away5], p + local[home5]], axis=1),
        ]
    )
    sign = np.concatenate([np.ones((2 * n, 5)), -np.ones((2 * n, 5))], axis=1)
    w = np.concatenate([stint_w, stint_w])
    y = 48.0 * np.concatenate([history.stint_home_points[take], history.stint_away_points[take]])
    y = y / np.concatenate([minutes, minutes])
    at_home = np.concatenate([h, np.zeros(n)])
    away = np.concatenate([np.zeros(n), h])

    gram = np.zeros((q, q))
    chunk = 20000
    for start in range(0, 2 * n, chunk):
        i = idx[start : start + chunk]
        sv = sign[start : start + chunk] * np.sqrt(w[start : start + chunk])[:, None]
        flat = (i[:, :, None] * q + i[:, None, :]).ravel()
        vals = (sv[:, :, None] * sv[:, None, :]).ravel()
        gram += np.bincount(flat, weights=vals, minlength=q * q).reshape(q, q)

    def towards(values: np.ndarray) -> np.ndarray:
        return np.bincount(idx.ravel(), weights=(sign * values[:, None]).ravel(), minlength=q)

    level_columns = np.column_stack([np.ones(2 * n), at_home, away])  # (2n, 3)
    f = np.column_stack([towards(w * level_columns[:, j]) for j in range(3)])  # (q, 3)
    xwy = towards(w * y)

    z = np.column_stack([box[seen], mpg[seen] / REGULATION_MINUTES])
    weight = np.maximum(poss[seen], 1e-9)
    z = z - np.average(z, axis=0, weights=weight)
    spread = np.sqrt(np.average(z**2, axis=0, weights=weight))
    spread[spread < 1e-9] = 1.0
    zs = z / spread
    k = zs.shape[1]
    z2 = np.zeros((q, 2 * k))
    z2[:p, :k] = zs
    z2[p:, k:] = zs

    size = 3 + 2 * k + q
    a = np.zeros((size, size))
    a[:3, :3] = (level_columns * w[:, None]).T @ level_columns
    a[:3, 3 : 3 + 2 * k] = (z2.T @ f).T
    a[3 : 3 + 2 * k, :3] = z2.T @ f
    a[:3, 3 + 2 * k :] = f.T
    a[3 + 2 * k :, :3] = f
    zg = z2.T @ gram
    a[3 : 3 + 2 * k, 3 : 3 + 2 * k] = zg @ z2
    a[3 : 3 + 2 * k, 3 + 2 * k :] = zg
    a[3 + 2 * k :, 3 : 3 + 2 * k] = zg.T
    a[3 + 2 * k :, 3 + 2 * k :] = gram + np.eye(q) * s.ridge
    a[3 : 3 + 2 * k, 3 : 3 + 2 * k] += np.eye(2 * k) * s.box_ridge * float(w.sum()) / max(len(w), 1)
    rhs = np.concatenate([(level_columns * (w * y)[:, None]).sum(axis=0), z2.T @ xwy, xwy])
    theta = np.linalg.solve(a, rhs)
    home_edge, away_edge = float(theta[1]), float(theta[2])
    rating = z2 @ theta[3 : 3 + 2 * k] + theta[3 + 2 * k :]
    offence, defence = rating[:p], rating[p:]

    little = poss[seen] < 300.0
    unknown_offence = float(np.median(offence[little])) if little.any() else 0.0
    unknown_defence = float(np.median(defence[little])) if little.any() else 0.0

    # The level: the league's points per 48 minutes lately, less what the players on the
    # floor then added by their ratings, so that a side of those players scores the league's.
    recent_since = known_until - s.recent_days * 86400.0
    recent = (history.starts < known_until) & (history.starts >= recent_since)
    scored = [history.games[g] for g in np.flatnonzero(recent)]
    per48 = [24.0 * (g.home_score + g.away_score) / g.minutes for g in scored if g.minutes > 0]
    league = float(np.mean(per48)) if per48 else 110.0
    lately = history.starts[sg] >= recent_since
    added = 0.0
    if lately.any():
        on = np.concatenate([lately, lately])
        contribution = (sign * np.where(idx < p, offence[idx % p], defence[idx % p])).sum(axis=1)
        added = float(np.average(contribution[on], weights=w[on]))
        added += float(np.average(level_columns[on][:, 1:] @ theta[1:3], weights=w[on]))
    overtime = [
        g.home_score + g.away_score - (g.home_score + g.away_score) * REGULATION_MINUTES / g.minutes
        for g in scored
        if g.minutes > REGULATION_MINUTES
    ]
    return ScoringRatings(
        as_of=as_of,
        offence={history.players[g]: float(offence[j]) for j, g in enumerate(seen)},
        defence={history.players[g]: float(defence[j]) for j, g in enumerate(seen)},
        level=league - added,
        home_edge=home_edge,
        away_edge=away_edge,
        unknown_offence=unknown_offence,
        unknown_defence=unknown_defence,
        overtime=float(sum(overtime) / len(scored)) if scored else 0.0,
    )


def side_rating(minutes: Mapping[str, float], value: Callable[[str], float]) -> float:
    """Five players' worth of ``value``, each weighted by his share of the side's minutes."""
    total = sum(m for m in minutes.values() if m > 0)
    if total <= 0:
        return 0.0
    return sum(5.0 * m / total * value(a) for a, m in minutes.items() if m > 0)


def expected_points(
    ratings: ScoringRatings,
    home_minutes: Mapping[str, float],
    away_minutes: Mapping[str, float],
    *,
    neutral: bool = False,
) -> tuple[float, float]:
    """Each side's expected points in regulation: (home, away)."""
    home_edge = 0.0 if neutral else ratings.home_edge
    away_edge = 0.0 if neutral else ratings.away_edge
    home = (
        ratings.level
        + home_edge
        + side_rating(home_minutes, ratings.offence_of)
        - side_rating(away_minutes, ratings.defence_of)
    )
    away = (
        ratings.level
        + away_edge
        + side_rating(away_minutes, ratings.offence_of)
        - side_rating(home_minutes, ratings.defence_of)
    )
    return home, away


# --- a game ---------------------------------------------------------------------------


def strength(ratings: Ratings, minutes: Mapping[str, float]) -> float:
    """A side's net points per 100 possessions: ratings weighted by minutes, five players' worth."""
    total = sum(m for m in minutes.values() if m > 0)
    if total <= 0:
        return 5.0 * ratings.unknown
    return sum(5.0 * m / total * ratings.of(a) for a, m in minutes.items() if m > 0)


@dataclass(frozen=True)
class Calibration:
    """How a difference in strength turns into points: fitted to results, then fixed."""

    #: Points of home margin per point of (strength difference + home edge) per game.
    scale: float = 1.0
    #: Points of home margin when only the away side is on the second night of a
    #: back-to-back (and minus that when only the home side is).
    rest: float = 0.0


def raw_margin(
    ratings: Ratings,
    home_minutes: Mapping[str, float],
    away_minutes: Mapping[str, float],
    neutral: bool = False,
) -> float:
    """Home margin before calibration: strength difference and home edge, per game."""
    edge = 0.0 if neutral else ratings.home_edge
    per100 = strength(ratings, home_minutes) - strength(ratings, away_minutes) + edge
    return per100 * ratings.pace / 100.0


def margin(
    ratings: Ratings,
    calibration: Calibration,
    home_minutes: Mapping[str, float],
    away_minutes: Mapping[str, float],
    *,
    neutral: bool = False,
    b2b: float = 0.0,
) -> float:
    """Expected home margin. ``b2b``: 1 if only the away side is on a back-to-back, -1 if only the home side."""
    return calibration.scale * raw_margin(ratings, home_minutes, away_minutes, neutral) + (
        calibration.rest * b2b
    )


def win_chance(margin_points: float, sd: float = 13.7) -> float:
    """Chance the home side wins, the margin taken as normal around ``margin_points``.

    A tie after regulation goes to overtime, which either side wins about
    half the time, so the normal is read at zero without a continuity
    correction.
    """
    return 0.5 * (1.0 + math.erf(margin_points / (sd * math.sqrt(2.0))))


def actual_minutes(history: History) -> dict[str, dict[str, dict[str, float]]]:
    """espn_id -> team -> athlete -> minutes played."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for g, pl, team, m in zip(
        history.box_game, history.box_player, history.box_team, history.box_minutes
    ):
        game = history.games[int(g)]
        out.setdefault(game.espn_id, {}).setdefault(team, {})[history.players[int(pl)]] = float(m)
    return out


def month_starts(first: datetime, last: datetime) -> Iterable[datetime]:
    at = datetime(first.year, first.month, 1, tzinfo=timezone.utc)
    while at <= last:
        yield at
        at = datetime(at.year + (at.month == 12), at.month % 12 + 1, 1, tzinfo=timezone.utc)


def back_to_back(history: History) -> dict[str, float]:
    """espn_id -> 1 if only the away side played the day before, -1 if only the home side, else 0."""
    last: dict[str, datetime] = {}
    out: dict[str, float] = {}
    shift = timedelta(hours=8)
    for game in history.games:
        day = (game.start - shift).date()
        tired = {
            team: team in last and (day - (last[team] - shift).date()).days == 1
            for team in (game.home, game.away)
        }
        out[game.espn_id] = float(tired[game.away]) - float(tired[game.home])
        last[game.home] = last[game.away] = game.start
    return out


def stint_counts(history: History, games: Sequence[int]) -> int:
    chosen = np.isin(history.stint_game, np.asarray(games))
    return int(chosen.sum())
