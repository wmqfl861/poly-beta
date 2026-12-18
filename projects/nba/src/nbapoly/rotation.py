"""Tonight's minutes: each player's usual role, and the minutes of anyone missing handed out.

The player model (:mod:`nbapoly.playermodel`) weighs each player's rating by
the minutes he will play. Two things go into them:

* **His usual minutes**: the minutes of his last :data:`GAMES` games played,
  for any team, each game counting half as much as the one after it every
  :data:`HALF_LIFE` games. The previous study found a role worth following
  over the last 3 to 7 games (``analysis-v4/player-modeling``): a coach's
  rotation does change, but a single game says little. Of half-lives 3, 5
  and 7, 3 predicted the minutes played best (``docs/results/players.md``).
* **Handing out the minutes of players who are out** (:func:`share_out`). The
  side has 240 minutes to fill (five players for 48). Each player's minutes
  start at his usual minutes and rise in proportion to them until the 240 are
  filled, but nobody goes past :data:`CEILING` minutes or :data:`MAX_RISE`
  times his usual minutes; what is left over goes to the others in the same
  way. Players of the missing players' position (guard, forward, centre) take
  their share first (:data:`SAME_POSITION`): a centre's minutes go mostly to
  the other centres. Checked against the minutes really played in every game
  since 2017-18 (``docs/results/players.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

#: Games played looked back on, and the half-life of their weight, in games.
GAMES = 20
HALF_LIFE = 3.0
#: Usual minutes of a player with no game on record.
UNKNOWN_MINUTES = 10.0
#: A side's minutes in a regulation game.
SIDE_MINUTES = 240.0
#: Nobody is given more than this, or more than MAX_RISE times his usual minutes.
CEILING = 38.0
MAX_RISE = 2.0
#: Share of a missing player's minutes that goes to players of his position first.
SAME_POSITION = 0.6

POSITION_GROUPS = {"PG": "G", "SG": "G", "G": "G", "SF": "F", "PF": "F", "F": "F", "C": "C"}


def group(position: str | None) -> str:
    return POSITION_GROUPS.get((position or "").upper(), "F")


def usual(
    minutes: Sequence[float], half_life: float = HALF_LIFE, games: int = GAMES
) -> float | None:
    """Usual minutes from the minutes of the games played, oldest first."""
    recent = list(minutes)[-games:]
    if not recent:
        return None
    weights = [0.5 ** ((len(recent) - 1 - i) / half_life) for i in range(len(recent))]
    return sum(w * m for w, m in zip(weights, recent)) / sum(weights)


def _fill(
    base: dict[str, float], cap: dict[str, float], extra: float, among: Sequence[str]
) -> float:
    """Raise the players ``among`` in proportion to their minutes, each up to his cap.

    Returns what could not be placed.
    """
    open_ = [a for a in among if base[a] < cap[a] - 1e-9]
    while extra > 1e-6 and open_:
        weight = sum(max(base[a], 1.0) for a in open_)
        placed = 0.0
        still = []
        for a in open_:
            want = extra * max(base[a], 1.0) / weight
            room = cap[a] - base[a]
            give = min(want, room)
            base[a] += give
            placed += give
            if room - give > 1e-9:
                still.append(a)
        extra -= placed
        if placed <= 1e-9:
            break
        open_ = still
    return extra


def share_out(
    usual_minutes: Mapping[str, float],
    positions: Mapping[str, str] | None = None,
    missing: Mapping[str, float] | None = None,
    *,
    total: float = SIDE_MINUTES,
    same_position: float = SAME_POSITION,
) -> dict[str, float]:
    """Minutes for each player who plays, adding up to ``total``.

    ``usual_minutes`` are those of the players who play; ``missing`` the usual
    minutes of those who do not, by athlete, to know whose position the
    minutes come from. Without positions every player counts alike.
    """
    base = {a: max(0.0, float(m)) for a, m in usual_minutes.items()}
    if not base:
        return {}
    cap = {a: max(min(CEILING, MAX_RISE * m), m) for a, m in base.items()}
    have = sum(base.values())
    if have >= total:
        scale = total / have
        return {a: m * scale for a, m in base.items()}
    extra = total - have
    positions = positions or {}
    if missing and positions:
        lost = {g: 0.0 for g in ("G", "F", "C")}
        for athlete, minutes in missing.items():
            lost[group(positions.get(athlete))] += max(0.0, float(minutes))
        lost_total = sum(lost.values())
        if lost_total > 0:
            left = 0.0
            for g, minutes in lost.items():
                share = extra * minutes / lost_total * same_position
                if share <= 0:
                    continue
                among = [a for a in base if group(positions.get(a)) == g]
                left += _fill(base, cap, share, among)
            extra = extra * (1.0 - same_position) + left
    extra = _fill(base, cap, extra, list(base))
    if extra > 1e-6:  # everyone at his cap: the rest in proportion, past the caps
        have = sum(base.values())
        return {a: m * total / have for a, m in base.items()}
    return base


@dataclass(frozen=True)
class MinutesCheck:
    games: int
    players: int
    rmse_share_out: float
    rmse_proportional: float
    rmse_usual: float


def proportional(
    usual_minutes: Mapping[str, float], total: float = SIDE_MINUTES
) -> dict[str, float]:
    have = sum(usual_minutes.values())
    if have <= 0:
        return {}
    return {a: m * total / have for a, m in usual_minutes.items()}


def rmse(pairs: Sequence[tuple[float, float]]) -> float:
    if not pairs:
        return float("nan")
    a = np.array(pairs)
    return float(np.sqrt(np.mean((a[:, 0] - a[:, 1]) ** 2)))
