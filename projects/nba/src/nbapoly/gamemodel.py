"""Second version, layer 2: the game model.

Each side's points = possessions x points per 100 possessions / 100, as
``docs/preregistration/gate1.md`` registers it:

* **Players.** Twelve box-score stats per player (points, shots, free throws,
  threes, offensive rebounds, assists, turnovers, defensive rebounds, steals,
  blocks, fouls, plus-minus), as rates per possession he was on the floor,
  from earlier games only, each game counting a little less than the next
  (``player_half_life`` games), and pulled toward the league average as if
  every player had ``prior_poss`` possessions of average play on record.
* **Teams.** The players' rates minus the league's, weighted by tonight's
  minutes (scaled to five players' worth), give twelve numbers per side, plus
  how much of tonight's minutes rest on the prior (new or little-seen players).
  One set of weights turns them into the side's offence, another into its
  defence.
* **Points per 100 possessions** = recent league average + intercept +/- half
  the home edge + own offence - opponent's defence.
* **Possessions** = recent league average + each side's pace, from earlier
  games, pulled toward zero.
* **Weights** (offence, defence, intercept, home edge) are fitted by ridge
  regression to the points each side was expected to score by the closing line
  of every earlier game with one, recent games weighing more. They are fitted
  again at the start of every month from the games known by then.
* **Team correction.** Each team's recent misses (closing line minus model; the
  result where there was no line, counting for less) are averaged, and a fitted
  share of them is added to the margin and the total.
* **Overtime** adds the recent average of points scored after regulation.

Everything is walk-forward: a game is forecast from games of earlier days only.
Line-ups come from outside: :func:`run` takes each side's minutes for the game,
which for gate 1 are the minutes actually played (the line-up known in full).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .historydb import PLAYER_STATS, HistoryDB

#: The stats a player is rated on, in the order of the feature columns.
STATS = ("pts", "fga", "fta", "fg3a", "oreb", "ast", "tov", "dreb", "stl", "blk", "pf",
         "plus_minus")  # fmt: skip
_STAT_INDEX = [PLAYER_STATS.index(name) for name in STATS]
_MINUTES = PLAYER_STATS.index("minutes")
#: The day a game belongs to, as the United States counts it: UTC minus 8 hours.
_DAY_SHIFT = timedelta(hours=8)
REGULATION_MINUTES = 48.0


@dataclass(frozen=True)
class GameRow:
    espn_id: str
    season: int
    season_type: int
    start: datetime
    home: str
    away: str
    neutral: bool
    home_score: int
    away_score: int
    home_regulation: int
    away_regulation: int
    periods: int

    @property
    def day(self) -> date:
        return (self.start - _DAY_SHIFT).date()

    @property
    def minutes(self) -> float:
        """Game length in minutes: 48, plus 5 for each overtime."""
        return REGULATION_MINUTES + 5.0 * max(self.periods - 4, 0)


@dataclass(frozen=True)
class Closing:
    """A closing line: the home side's handicap and the total."""

    home_spread: float
    total: float

    @property
    def margin(self) -> float:
        """Expected home margin: minus the home handicap."""
        return -self.home_spread

    @property
    def home_points(self) -> float:
        return (self.total + self.margin) / 2.0

    @property
    def away_points(self) -> float:
        return (self.total - self.margin) / 2.0


@dataclass
class HistoryData:
    """Everything the model reads, in memory."""

    games: list[GameRow]
    #: Per game: athlete id -> (team, stats in PLAYER_STATS order) of players who played.
    players: dict[str, list[tuple[str, str, np.ndarray]]]
    #: Per game: possessions per side, from the box score.
    possessions: dict[str, float]
    #: Per game: provider -> (home spread, total, opening home spread, opening total).
    lines: dict[str, dict[str, tuple[float | None, float | None, float | None, float | None]]]

    @classmethod
    def load(cls, path: str | Path) -> "HistoryData":
        with HistoryDB(path) as history:
            db = history.db
            rows = db.execute(
                "SELECT espn_id, season, season_type, start, home, away, neutral, home_score,"
                " away_score, home_regulation, away_regulation, periods, venue_id FROM games"
                " ORDER BY start, espn_id"
            ).fetchall()
            usual = _usual_venues((row[1], row[4], row[12]) for row in rows)
            games = [
                GameRow(
                    espn_id=row[0],
                    season=row[1],
                    season_type=row[2],
                    start=datetime.fromisoformat(row[3]),
                    home=row[4],
                    away=row[5],
                    neutral=bool(row[6]) or _away_from_home(usual, row[1], row[4], row[12]),
                    home_score=row[7],
                    away_score=row[8],
                    home_regulation=row[9],
                    away_regulation=row[10],
                    periods=row[11],
                )  # fmt: skip
                for row in rows
            ]
            players: dict[str, list[tuple[str, str, np.ndarray]]] = {}
            columns = ", ".join(PLAYER_STATS)
            for row in db.execute(
                f"SELECT espn_id, team, athlete_id, {columns} FROM player_box WHERE played = 1"
            ):
                players.setdefault(row[0], []).append(
                    (row[1], row[2], np.asarray(row[3:], dtype=float))
                )
            sides: dict[str, list[float]] = {}
            for espn_id, fga, oreb, tov, fta in db.execute(
                "SELECT espn_id, fga, oreb, tov, fta FROM team_box"
            ):
                if None not in (fga, oreb, tov, fta):
                    sides.setdefault(espn_id, []).append(fga - oreb + tov + 0.44 * fta)
            possessions = {gid: sum(v) / len(v) for gid, v in sides.items() if len(v) == 2}
            lines: dict[str, dict] = {}
            for espn_id, provider, spread, total, spread_open, total_open in db.execute(
                "SELECT espn_id, provider, home_spread, total, home_spread_open, total_open FROM lines"
            ):
                lines.setdefault(espn_id, {})[provider] = (spread, total, spread_open, total_open)
        return cls(games=games, players=players, possessions=possessions, lines=lines)


def _usual_venues(rows: Iterable[tuple[int, str, str | None]]) -> dict[tuple[int, str], str]:
    """Each team's home venue in each season: where it played most of its home games."""
    counts: dict[tuple[int, str], dict[str, int]] = {}
    for season, home, venue in rows:
        if venue is not None:
            seen = counts.setdefault((season, home), {})
            seen[venue] = seen.get(venue, 0) + 1
    return {key: max(seen, key=lambda v: (seen[v], v)) for key, seen in counts.items()}


def _away_from_home(
    usual: Mapping[tuple[int, str], str], season: int, home: str, venue: str | None
) -> bool:
    """A "home" game somewhere else: the 2020 bubble, games abroad. ESPN does not always say."""
    return venue is not None and usual.get((season, home), venue) != venue


@dataclass(frozen=True)
class ModelSettings:
    player_half_life: float = 40.0  # games of the player's own
    prior_poss: float = 1500.0  # possessions of league-average play every player starts with
    season_carry: float = 0.6  # share of a player's record kept over the summer
    pace_half_life: float = 30.0  # team games
    pace_prior: float = 10.0  # team games of average pace
    league_half_life: float = 400.0  # league games
    ridge: float = 10.0
    weight_half_life_days: float = 730.0
    team_half_life: float = 20.0  # team games
    team_prior: float = 4.0  # team games of zero miss
    result_weight: float = 0.15  # a result counts this much of a closing line
    team_season_carry: float = 0.3
    #: Fewest earlier games with a closing line before weights are fitted at all.
    min_fit_games: int = 150


@dataclass(frozen=True)
class Prediction:
    game: GameRow
    home_points: float
    away_points: float
    #: Before the team correction.
    base_margin: float
    base_total: float
    #: False when either side's line-up was unknown (no minutes for anyone):
    #: then the forecast rests on the league average alone.
    lineup_known: bool = True

    @property
    def margin(self) -> float:
        return self.home_points - self.away_points

    @property
    def total(self) -> float:
        return self.home_points + self.away_points


Minutes = Callable[[GameRow, str], Mapping[str, float]]


def lineup_known(data: HistoryData, game: GameRow) -> bool:
    """Whether the game's own box score gives both sides' minutes.

    For about one game in eight from 2015-16 to 2017-18, ESPN's summary has an
    empty box score: every player listed as not having played. Those games have
    no line-up to forecast from.
    """
    teams = {team for team, _, stats in data.players.get(game.espn_id, []) if stats[_MINUTES] > 0}
    return game.home in teams and game.away in teams


def actual_minutes(data: HistoryData) -> Minutes:
    """The minutes each player actually played: the line-up known in full (gate 1)."""

    def minutes(game: GameRow, team: str) -> Mapping[str, float]:
        return {
            athlete: float(stats[_MINUTES])
            for side, athlete, stats in data.players.get(game.espn_id, [])
            if side == team and stats[_MINUTES] > 0
        }

    return minutes


class _Decayed:
    """A sum and a weight that shrink by a factor at each new observation."""

    __slots__ = ("total", "weight")

    def __init__(self, total=0.0, weight: float = 0.0) -> None:
        self.total = total
        self.weight = weight

    def add(self, value, weight: float, factor: float) -> None:
        self.total = self.total * factor + value * weight
        self.weight = self.weight * factor + weight

    def scale(self, factor: float) -> None:
        self.total = self.total * factor
        self.weight *= factor


def _factor(half_life: float) -> float:
    return 0.5 ** (1.0 / half_life) if half_life > 0 else 0.0


class GameModel:
    """The walk-forward state: players, teams, league; and the fitted weights."""

    def __init__(self, settings: ModelSettings = ModelSettings()) -> None:
        self.s = settings
        k = len(STATS)
        self.players: dict[str, list] = {}  # athlete -> [sums (k,), possessions, season]
        self.league_stats = np.zeros(k)
        self.league_poss = 0.0
        self.league_pace = _Decayed()
        self.league_ppp = _Decayed()
        self.overtime = _Decayed()
        self.pace: dict[str, _Decayed] = {}
        self.miss_margin: dict[str, _Decayed] = {}
        self.miss_total: dict[str, _Decayed] = {}
        self.team_season: dict[str, int] = {}
        # theta: offence weights (k+1), defence weights (k+1), intercept, home edge
        self.theta = np.zeros(2 * (k + 1) + 2)
        self.theta[-1] = 2.5
        self.share_margin = 0.0
        self.share_total = 0.0

    # --- features -------------------------------------------------------------

    def prior(self) -> np.ndarray:
        """League-average rate of each stat per player-possession."""
        if self.league_poss <= 0:
            return np.zeros(len(STATS))
        return self.league_stats / self.league_poss

    def side_features(self, minutes: Mapping[str, float], season: int) -> np.ndarray:
        """The k stat deviations (per 100 team possessions) and the prior share of one side."""
        k = len(STATS)
        prior = self.prior()
        total = sum(minutes.values())
        out = np.zeros(k + 1)
        if total <= 0:
            out[k] = 5.0
            return out
        n0 = self.s.prior_poss
        for athlete, played in minutes.items():
            share = 5.0 * played / total
            state = self.players.get(athlete)
            if state is None:
                sums, poss = np.zeros(k), 0.0
            else:
                sums, poss, last = state
                if last != season:
                    sums, poss = sums * self.s.season_carry, poss * self.s.season_carry
            rate = (sums + n0 * prior) / (poss + n0)
            out[:k] += share * (rate - prior) * 100.0
            out[k] += share * n0 / (poss + n0)
        return out

    def expected_pace(self, game: GameRow) -> float:
        league = (
            self.league_pace.total / self.league_pace.weight if self.league_pace.weight else 98.0
        )
        return league + sum(self._pace_of(team) for team in (game.home, game.away))

    def _pace_of(self, team: str) -> float:
        state = self.pace.get(team)
        if state is None:
            return 0.0
        return state.total / (state.weight + self.s.pace_prior)

    def league_rating(self) -> float:
        return self.league_ppp.total / self.league_ppp.weight if self.league_ppp.weight else 108.0

    def overtime_points(self) -> float:
        return self.overtime.total / self.overtime.weight if self.overtime.weight else 1.1

    def _miss(self, table: dict[str, _Decayed], team: str, season: int) -> float:
        state = table.get(team)
        if state is None:
            return 0.0
        carry = self.s.team_season_carry if self.team_season.get(team) != season else 1.0
        return state.total * carry / (state.weight * carry + self.s.team_prior)

    # --- forecast -------------------------------------------------------------

    def features(self, game: GameRow, minutes: Minutes) -> "_Features":
        home = self.side_features(minutes(game, game.home), game.season)
        away = self.side_features(minutes(game, game.away), game.season)
        return _Features(
            home=home,
            away=away,
            pace=self.expected_pace(game),
            league=self.league_rating(),
            overtime=self.overtime_points(),
            home_edge=0.0 if game.neutral else 1.0,
            miss_margin=self._miss(self.miss_margin, game.home, game.season)
            - self._miss(self.miss_margin, game.away, game.season),
            miss_total=self._miss(self.miss_total, game.home, game.season)
            + self._miss(self.miss_total, game.away, game.season),
        )

    def forecast(self, game: GameRow, f: "_Features", *, lineup_known: bool = True) -> Prediction:
        home_rate, away_rate = _rates(self.theta, f)
        scale = f.pace / 100.0
        home = scale * home_rate + f.overtime / 2.0
        away = scale * away_rate + f.overtime / 2.0
        base_margin, base_total = home - away, home + away
        margin = base_margin + self.share_margin * f.miss_margin
        total = base_total + self.share_total * f.miss_total
        return Prediction(
            game,
            (total + margin) / 2.0,
            (total - margin) / 2.0,
            base_margin,
            base_total,
            lineup_known,
        )

    # --- learning from a finished day ----------------------------------------

    def learn(
        self,
        game: GameRow,
        prediction: Prediction,
        closing: Closing | None,
        lines: Sequence[tuple[str, str, np.ndarray]],
        possessions: float | None,
    ) -> None:
        s = self.s
        # Team misses first, before anything else moves; a forecast made
        # without the line-up says nothing about the teams.
        if prediction.lineup_known:
            self._learn_misses(game, prediction, closing)

        league_factor = _factor(s.league_half_life)
        regulation_total = game.home_regulation + game.away_regulation
        self.overtime.add(game.home_score + game.away_score - regulation_total, 1.0, league_factor)
        if possessions is None or possessions <= 0:
            return
        per48 = possessions * REGULATION_MINUTES / game.minutes
        self.league_pace.add(per48, 1.0, league_factor)
        # Points per 100 possessions of one side, overtime and all.
        points = (game.home_score + game.away_score) / 2.0
        self.league_ppp.add(100.0 * points / possessions, 1.0, league_factor)
        league = self.league_pace.total / self.league_pace.weight
        pace_factor = _factor(s.pace_half_life)
        for team in (game.home, game.away):
            self.pace.setdefault(team, _Decayed()).add(per48 - league, 1.0, pace_factor)

        player_factor = _factor(s.player_half_life)
        stats_total = np.zeros(len(STATS))
        poss_total = 0.0
        for _team, athlete, stats in lines:
            played = stats[_MINUTES]
            values = stats[_STAT_INDEX]
            if not played > 0 or np.isnan(values).any():
                continue  # no minutes, or a stat missing from the box score
            on_floor = possessions * played / game.minutes
            state = self.players.get(athlete)
            if state is None:
                state = [np.zeros(len(STATS)), 0.0, game.season]
                self.players[athlete] = state
            elif state[2] != game.season:
                state[0] = state[0] * s.season_carry
                state[1] *= s.season_carry
                state[2] = game.season
            state[0] = state[0] * player_factor + values
            state[1] = state[1] * player_factor + on_floor
            stats_total += values
            poss_total += on_floor
        self.league_stats = self.league_stats * league_factor + stats_total
        self.league_poss = self.league_poss * league_factor + poss_total

    def _learn_misses(self, game: GameRow, prediction: Prediction, closing: Closing | None) -> None:
        """How far the line (the result, counting for less, without one) was from the forecast."""
        s = self.s
        if closing is not None:
            miss_m = closing.margin - prediction.base_margin
            miss_t = closing.total - prediction.base_total
            weight = 1.0
        else:
            miss_m = game.home_score - game.away_score - prediction.base_margin
            miss_t = game.home_score + game.away_score - prediction.base_total
            weight = s.result_weight
        factor = _factor(s.team_half_life)
        for team, sign in ((game.home, 1.0), (game.away, -1.0)):
            if self.team_season.get(team) not in (None, game.season):
                for table in (self.miss_margin, self.miss_total):
                    if team in table:
                        table[team].scale(s.team_season_carry)
            self.team_season[team] = game.season
            self.miss_margin.setdefault(team, _Decayed()).add(sign * miss_m, weight, factor)
            self.miss_total.setdefault(team, _Decayed()).add(miss_t, weight, factor)


@dataclass(frozen=True)
class _Features:
    home: np.ndarray  # k stats + prior share
    away: np.ndarray
    pace: float
    league: float
    overtime: float
    home_edge: float  # 1, or 0 at a neutral site
    miss_margin: float
    miss_total: float


def _rates(theta: np.ndarray, f: _Features) -> tuple[float, float]:
    n = len(f.home)
    attack, defence, intercept, edge = theta[:n], theta[n : 2 * n], theta[-2], theta[-1]
    home = f.league + intercept + edge * f.home_edge / 2 + attack @ f.home - defence @ f.away
    away = f.league + intercept - edge * f.home_edge / 2 + attack @ f.away - defence @ f.home
    return float(home), float(away)


def _design(f: _Features) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the regression for the home and the away side's points per 100 possessions."""
    home = np.concatenate([f.home, -f.away, [1.0, f.home_edge / 2]])
    away = np.concatenate([f.away, -f.home, [1.0, -f.home_edge / 2]])
    return home, away


@dataclass
class _Example:
    day: date
    features: _Features
    closing: Closing
    prediction: Prediction


def _fit(examples: Sequence[_Example], today: date, s: ModelSettings) -> np.ndarray:
    rows, targets, weights = [], [], []
    for ex in examples:
        age = (today - ex.day).days
        weight = 0.5 ** (age / s.weight_half_life_days)
        f = ex.features
        scale = f.pace / 100.0
        home_row, away_row = _design(f)
        rows += [home_row, away_row]
        targets += [
            (ex.closing.home_points - f.overtime / 2.0) / scale - f.league,
            (ex.closing.away_points - f.overtime / 2.0) / scale - f.league,
        ]
        weights += [weight, weight]
    x = np.asarray(rows)
    y = np.asarray(targets)
    w = np.asarray(weights)
    penalised = np.ones(x.shape[1], dtype=bool)
    penalised[-2:] = False  # intercept and home edge
    mean = np.average(x, axis=0, weights=w)
    spread = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    spread[~penalised] = 1.0
    spread[spread < 1e-9] = 1.0
    z = x / spread
    gram = (z * w[:, None]).T @ z
    penalty = np.zeros(x.shape[1])
    penalty[penalised] = s.ridge * w.sum() / len(w)
    theta = np.linalg.solve(gram + np.diag(penalty), (z * w[:, None]).T @ y)
    return theta / spread


def _fit_shares(examples: Sequence[_Example]) -> tuple[float, float]:
    """How much of each team's recent misses to add, fitted through the origin."""
    xm = np.array([ex.features.miss_margin for ex in examples])
    ym = np.array([ex.closing.margin - ex.prediction.base_margin for ex in examples])
    xt = np.array([ex.features.miss_total for ex in examples])
    yt = np.array([ex.closing.total - ex.prediction.base_total for ex in examples])
    share_m = float(xm @ ym / (xm @ xm)) if xm @ xm > 0 else 0.0
    share_t = float(xt @ yt / (xt @ xt)) if xt @ xt > 0 else 0.0
    return max(0.0, min(share_m, 1.5)), max(0.0, min(share_t, 1.5))


def run(
    data: HistoryData,
    closing: Mapping[str, Closing],
    settings: ModelSettings = ModelSettings(),
    *,
    minutes: Minutes | None = None,
    until: date | None = None,
    observe: Callable[[date, "GameModel"], None] | None = None,
) -> list[Prediction]:
    """Forecast every game in order, each from the days before it only.

    ``closing`` holds the closing lines the weights are fitted to (and the
    team corrections learn from); games without one still teach the player,
    pace and league numbers, and their results feed the team correction.
    ``observe`` is shown the model at the start of every game day, when it
    knows the days before and nothing of that day: for forecasts made earlier
    than the day's own (gate 2).
    """
    model = GameModel(settings)
    minutes = minutes if minutes is not None else actual_minutes(data)
    examples: list[_Example] = []
    out: list[Prediction] = []
    by_day: dict[date, list[GameRow]] = {}
    for game in data.games:
        if until is not None and game.day > until:
            break
        by_day.setdefault(game.day, []).append(game)

    fitted_month: tuple[int, int] | None = None
    for day in sorted(by_day):
        month = (day.year, day.month)
        if month != fitted_month and len(examples) >= settings.min_fit_games:
            model.theta = _fit(examples, day, settings)
            model.share_margin, model.share_total = _fit_shares(examples[-3000:])
            fitted_month = month
        if observe is not None:
            observe(day, model)
        today = []
        for game in by_day[day]:
            known = bool(minutes(game, game.home)) and bool(minutes(game, game.away))
            f = model.features(game, minutes)
            prediction = model.forecast(game, f, lineup_known=known)
            out.append(prediction)
            today.append((game, f, prediction))
        for game, f, prediction in today:
            line = closing.get(game.espn_id)
            if line is not None and prediction.lineup_known:
                examples.append(_Example(day, f, line, prediction))
            model.learn(
                game,
                prediction,
                line,
                data.players.get(game.espn_id, []),
                data.possessions.get(game.espn_id),
            )
    return out


def rms(values: Iterable[float]) -> float:
    items = list(values)
    return math.sqrt(sum(v * v for v in items) / len(items)) if items else float("nan")
