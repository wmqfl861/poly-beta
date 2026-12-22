"""Run a scan again on what an earlier scan saw.

A scan made with a database leaves behind what it was made from: the markets
and the order books it read, the sportsbook line each game was anchored on,
and the injury list of the moment. So it can be made again. That is how what
the tool said about every outcome, bet or not, can be set against where the
price closed and how the game ended, long after the scan; and how a change
to the model can be tried on the books of past days before it is trusted
with the next.

Checked on the scan of 2026-12-06 11:19 UTC: its replay priced the same 902
outcomes and ranked the same five as cheapest, each to the fourth decimal.

A replay answers with the model as it is now. What the model of the day
advised is in the bet log (``Store.record_bets``), which a replay does not
touch.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from .espn import REGULAR_SEASON, EspnGame
from .players import Rotations
from .recommend import Settings
from .scan import Scan, scan
from .snapshot import Snapshot
from .store import Store

#: How long after tip-off a game's box score can be taken as read: the game
#: itself, and the wait for the next ``ingest``.
KNOWN_AFTER = timedelta(hours=6)


def replay(
    store: Store,
    taken_at: datetime,
    settings: Settings = Settings(),
    *,
    simulations: int = 200_000,
    rotations: Rotations | None = None,
) -> Scan:
    """The scan of ``taken_at`` (one of ``store.scan_times()``), made again from the archive.

    A game is anchored on the sportsbook line archived for it at that moment;
    one with none on record comes back unpriced, as it was. With ``rotations``
    (``rotations_before``) and an injury list on record, a game that was
    waiting on a player is held, as the scan held it.
    """
    markets = store.markets_at(taken_at)
    snapshot = Snapshot(taken_at=taken_at, markets=markets, books=store.books_at(taken_at))
    lines = []
    for slug in snapshot.games:
        anchor = next((a for a in store.anchors(slug) if a.taken_at == taken_at), None)
        if anchor is None:
            continue
        market = next(market for market in markets if market.game.slug == slug)
        lines.append(
            # Only the teams, the tip-off and the line are read from it.
            EspnGame(
                espn_id=slug,
                start=market.start or taken_at,
                season=0,
                season_type=REGULAR_SEASON,
                home=market.game.home,
                away=market.game.away,
                neutral=False,
                status="",
                completed=False,
                line=anchor.line,
            )
        )
    listed = store.latest_injury_report(taken_at) if rotations is not None else None
    return scan(
        snapshot,
        lines,
        settings,
        simulations=simulations,
        rotations=rotations,
        injuries=listed[1] if listed is not None else None,
    )


def rotations_before(store: Store, moment: datetime) -> Rotations | None:
    """Rotations as a scan at ``moment`` could have known them: no later game is learned from.

    The season is that of the latest game on record to have tipped off by
    then; None when no box score of it had been played.
    """
    cutoff = moment - KNOWN_AFTER
    played = [game for game in store.games(completed=True) if game.start <= cutoff]
    if not played:
        return None
    season = played[-1].season
    boxes = store.player_boxes(season)
    games = [game for game in played if game.season == season and game.espn_id in boxes]
    if not games:
        return None
    before = store.player_boxes(season - 1)
    earlier = (
        Rotations.fit(store.games(season=season - 1, completed=True), before) if before else None
    )
    return Rotations.fit(games, boxes, earlier=earlier)
