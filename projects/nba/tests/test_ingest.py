import threading
from datetime import datetime, timedelta, timezone

import pytest
from fakes import FakeEspn, FakePrices
from ladder import ladder
from samples import (
    CELTICS_PISTONS_FINAL,
    CELTICS_PISTONS_SUMMARY,
    SUNS_ROCKETS_UPCOMING,
    espn_event,
)

from nbapoly import HttpError, Store, parse_market
from nbapoly.http import BlockedHost
from nbapoly.ingest import (
    CLOSE_FINAL,
    CLOSE_SETTLED,
    CLOSE_FROM,
    CLOSE_UNTIL,
    CLOSE_WORKERS,
    ingest_closes,
    ingest_scoreboards,
    ingest_summaries,
    season_months,
)

T0 = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)

PRESEASON = espn_event(
    "401800001", "2026-10-06T23:00Z", away_id=13, home_id=25,
    away_periods=[20, 25, 28, 27], home_periods=[27, 28, 30, 25], status="STATUS_FINAL",
    season_type=1,
)  # fmt: skip
PLAYOFF = espn_event(
    "401900777", "2027-04-20T23:00Z", away_id=13, home_id=25,
    away_periods=[20, 25, 28, 27], home_periods=[27, 28, 30, 25], status="STATUS_FINAL",
    season_type=3,
)  # fmt: skip


@pytest.fixture
def store():
    with Store(":memory:") as opened:
        yield opened


def test_a_season_runs_from_october_to_june():
    assert season_months(2027) == [
        "202610", "202611", "202612", "202701", "202702", "202703", "202704", "202705", "202706",
    ]  # fmt: skip


def test_scoreboards_are_recorded_without_the_preseason(store):
    unusable = espn_event("401900999", "2026-12-06T01:00Z", away_id=13, home_id=99)
    espn = FakeEspn(
        {
            "202612": [CELTICS_PISTONS_FINAL, SUNS_ROCKETS_UPCOMING, unusable],
            "202610": [PRESEASON],
            "202704": [PLAYOFF],
        }
    )
    pauses: list[float] = []
    recorded, skipped = ingest_scoreboards(
        espn, store, ["202610", "202612", "202704"], now=T0, sleep=pauses.append
    )
    assert recorded == 3
    assert espn.asked == ["202610", "202612", "202704"]
    assert pauses == [0.5, 0.5]  # between requests, not before the first
    assert [g.espn_id for g in store.games()] == ["401909452", "401909460", "401900777"]
    assert len(skipped) == 1 and "401900999" in skipped[0]
    # The upcoming game came with the sportsbook line.
    upcoming = store.games(completed=False)[0]
    assert (upcoming.line.provider, upcoming.line.home_spread, upcoming.line.total) == (
        "DraftKings", -9.5, 221.5,
    )  # fmt: skip


def test_summaries_fill_in_the_box_score_and_the_closing_line(store):
    ingest_scoreboards(FakeEspn({"20261205": [CELTICS_PISTONS_FINAL]}), store, ["20261205"], now=T0)
    assert store.games()[0].line is None and store.games_without_box(2027) == ["401909452"]

    pauses: list[float] = []
    espn = FakeEspn(summaries={"401909452": CELTICS_PISTONS_SUMMARY})
    recorded, problems = ingest_summaries(espn, store, ["401909452"], sleep=pauses.append)
    assert (recorded, problems, pauses) == (1, [], [])
    assert store.games_without_box(2027) == []
    assert store.team_boxes("401909452")["bos"].fga == 84
    line = store.games()[0].line
    assert (line.home_spread, line.total, line.home_spread_open, line.total_open) == (
        5.5, 205.5, 1.5, 212.5,
    )  # fmt: skip
    usage = store.player_usage(2027)
    assert usage["4065648"].minutes == 37.0 and "3195" not in usage  # Conley did not play


def test_one_unreadable_summary_does_not_stop_the_rest(store):
    ingest_scoreboards(FakeEspn({"20261205": [CELTICS_PISTONS_FINAL]}), store, ["20261205"], now=T0)
    espn = FakeEspn(summaries={"1": {"boxscore": {}}, "401909452": CELTICS_PISTONS_SUMMARY})
    pauses: list[float] = []
    recorded, problems = ingest_summaries(espn, store, ["1", "401909452"], sleep=pauses.append)
    assert recorded == 1
    assert len(problems) == 1 and problems[0].startswith("1: ")
    assert pauses == [0.3]
    assert store.team_boxes("401909452") and not store.team_boxes("1")


def test_a_summary_that_cannot_be_fetched_is_skipped_and_the_rest_go_on(store):
    class Flaky(FakeEspn):
        def summary(self, espn_id):
            if espn_id == "1":
                raise HttpError("site.api.espn.com answered HTTP 404", status=404)
            return super().summary(espn_id)

    espn = Flaky(summaries={"401909460": CELTICS_PISTONS_SUMMARY})
    recorded, problems = ingest_summaries(espn, store, ["1", "401909460"], sleep=lambda s: None)
    assert recorded == 1
    assert len(problems) == 1 and problems[0].startswith("1: ")


def test_a_host_the_network_blocks_still_stops_the_summaries(store):
    class Blocked(FakeEspn):
        def summary(self, espn_id):
            raise BlockedHost("site.api.espn.com")

    with pytest.raises(BlockedHost):
        ingest_summaries(Blocked(), store, ["1"], sleep=lambda s: None)


def test_summary_without_a_line_keeps_the_line_on_record(store):
    ingest_scoreboards(FakeEspn({"20261206": [SUNS_ROCKETS_UPCOMING]}), store, ["20261206"], now=T0)
    summary = {**CELTICS_PISTONS_SUMMARY, "pickcenter": []}
    ingest_summaries(FakeEspn(summaries={"401909460": summary}), store, ["401909460"])
    assert store.games()[0].line.home_spread == -9.5


# --- closing prices -----------------------------------------------------------------

TIP = T0 + timedelta(hours=12, minutes=30)
LATE_TIP = TIP + timedelta(hours=3, minutes=30)


def archive_ladders(store, *, totals=(219.5, 221.5)) -> tuple[list[str], list[str]]:
    """Archive two games' markets as a scan at ``T0`` would; returns each game's market slugs."""
    early, _ = ladder(
        "phx", "hou", "2026-12-06", TIP, mu_home=115.0, mu_away=106.0,
        home_spreads=(-9.5,), totals=totals,
    )  # fmt: skip
    late, _ = ladder(
        "lal", "okc", "2026-12-06", LATE_TIP, mu_home=112.0, mu_away=112.0, home_spreads=(-1.5,)
    )
    for raw in [*early, *late]:
        store.record_market(parse_market(raw), raw, T0)
    return [raw["slug"] for raw in early], [raw["slug"] for raw in late]


def test_a_close_is_the_median_of_the_last_minutes_but_one_and_the_other_side_its_complement(
    store,
):
    (spread, low, high), _ = archive_ladders(store)
    minute = timedelta(minutes=1)
    prices = FakePrices(
        {
            f"{spread}:0": [
                (TIP - 9 * minute, 0.50),
                (TIP - 2 * minute, 0.515),
                (TIP - 4 * minute, 0.51),
                # In the last minute the book is being emptied: this is not a price.
                (TIP - timedelta(seconds=20), 0.80),
            ],
            # Two prices: the close is half way between them.
            f"{low}:0": [(TIP - 10 * minute, 0.61), (TIP - minute, 0.615)],
            # Nothing in those minutes: what it was an hour before is no close.
            f"{high}:0": [(TIP - 60 * minute, 0.45), (TIP - 30 * timedelta(seconds=1), 0.5)],
        }
    )
    now = TIP + timedelta(hours=3)
    pauses: list[float] = []
    assert ingest_closes(prices, store, now=now, sleep=pauses.append) == (3, 2)

    # One request for the game: the first outcome of each market, the minutes before its tip-off.
    assert prices.asked == [
        ([f"{spread}:0", f"{low}:0", f"{high}:0"], TIP - CLOSE_FROM, TIP - CLOSE_UNTIL)
    ]
    assert (CLOSE_FROM, CLOSE_UNTIL) == (10 * minute, minute)
    assert pauses == []
    # Dated by the last price that went into it.
    assert store.closing_price(f"{spread}:0", TIP) == (0.51, TIP - 2 * minute)
    assert store.closing_price(f"{spread}:1", TIP) == (0.49, TIP - 2 * minute)
    assert store.closing_price(f"{low}:0", TIP) == (0.6125, TIP - minute)
    assert store.closing_price(f"{low}:1", TIP) == (0.3875, TIP - minute)
    assert store.closing_price(f"{high}:0", TIP) is None
    assert store.closing_price(f"{high}:1", TIP) is None

    # The other game is still to be played. Asked again, only the market without a price is
    # asked about: a day after tip-off it is put down as having none, and is not asked again.
    assert ingest_closes(prices, store, now=now, sleep=pauses.append) == (1, 0)
    assert prices.asked[-1][0] == [f"{high}:0"]
    assert [m.slug for m in store.markets_awaiting_close(TIP)] == [high]
    ingest_closes(prices, store, now=TIP + CLOSE_FINAL, sleep=pauses.append)
    assert store.markets_awaiting_close(TIP) == []
    assert store.closing_price(f"{high}:0", TIP) is None


def test_a_close_is_first_asked_for_a_little_after_tip_off(store):
    archive_ladders(store)
    prices = FakePrices()
    assert ingest_closes(prices, store, now=TIP + CLOSE_SETTLED - timedelta(seconds=1)) == (0, 0)
    assert prices.asked == []
    assert ingest_closes(prices, store, now=TIP + CLOSE_SETTLED) == (3, 0)
    # The first game's markets had no price yet: they are asked about again with the second's.
    assert ingest_closes(prices, store, now=LATE_TIP + CLOSE_SETTLED) == (4, 0)
    assert [(len(tokens), end + CLOSE_UNTIL) for tokens, _, end in prices.asked] == [
        (3, TIP),
        (3, TIP),
        (1, LATE_TIP),
    ]


def test_a_market_without_a_price_is_put_down_as_having_none_a_day_after_tip_off(store):
    (spread, low, high), (late,) = archive_ladders(store)
    prices = FakePrices()  # no prices at all: the record not filled in yet, or never
    day = TIP + CLOSE_FINAL
    assert CLOSE_FINAL == timedelta(hours=24)
    assert ingest_closes(prices, store, now=day - timedelta(minutes=1)) == (4, 0)
    assert len(store.markets_awaiting_close(LATE_TIP)) == 4  # nothing put on record
    assert ingest_closes(prices, store, now=day) == (4, 0)
    # The first game's three are on record as having none; the later game's is asked again.
    assert [m.slug for m in store.markets_awaiting_close(LATE_TIP)] == [late]
    assert ingest_closes(prices, store, now=LATE_TIP + CLOSE_FINAL) == (1, 0)
    assert store.markets_awaiting_close(LATE_TIP) == []


def test_a_price_that_turns_up_within_the_day_is_the_close(store):
    (spread, _, _), _ = archive_ladders(store)
    assert ingest_closes(FakePrices(), store, now=TIP + timedelta(hours=1)) == (3, 0)
    later = FakePrices({f"{spread}:0": [(TIP - timedelta(minutes=3), 0.47)]})
    assert ingest_closes(later, store, now=TIP + timedelta(hours=3)) == (3, 1)
    assert store.closing_price(f"{spread}:0", TIP) == (0.47, TIP - timedelta(minutes=3))
    assert store.closing_price(f"{spread}:1", TIP) == (0.53, TIP - timedelta(minutes=3))


def test_closes_are_asked_for_twenty_markets_at_a_time_game_by_game(store):
    totals = tuple(200.5 + step for step in range(24))
    early, late = archive_ladders(store, totals=totals)
    prices = FakePrices()
    pauses: list[float] = []
    asked, found = ingest_closes(
        prices, store, now=LATE_TIP + timedelta(hours=3), sleep=pauses.append
    )
    assert (asked, found) == (26, 0)
    assert [(len(tokens), end + CLOSE_UNTIL) for tokens, _, end in prices.asked] == [
        (20, TIP), (5, TIP), (1, LATE_TIP),
    ]  # fmt: skip
    assert pauses == [0.1, 0.1]  # between requests, not before the first
    sent = [token for tokens, _, _ in prices.asked for token in tokens]
    assert sorted(sent) == sorted(f"{slug}:0" for slug in [*early, *late])


def test_closes_fetched_before_a_failure_are_kept(store):
    totals = tuple(200.5 + step for step in range(24))
    early, _ = archive_ladders(store, totals=totals)
    history = {f"{slug}:0": [(TIP - timedelta(minutes=2), 0.5)] for slug in early}
    failing = FakePrices(history, error=HttpError("clob failed after 3 attempts"), fail_after=1)
    with pytest.raises(HttpError):
        ingest_closes(failing, store, now=LATE_TIP + timedelta(hours=3), sleep=lambda s: None)
    assert len(store.markets_awaiting_close(LATE_TIP)) == 6  # 5 of the first game, and the second
    # The next run asks only for what is missing.
    working = FakePrices(history)
    assert ingest_closes(
        working, store, now=LATE_TIP + timedelta(hours=3), sleep=lambda s: None
    ) == (6, 5)
    assert [len(tokens) for tokens, _, _ in working.asked] == [5, 1]


class PriceService:
    """The data API answering several clients at once, each made by :meth:`client`.

    The first two calls wait for each other, so a test passes only if two
    calls were out at the same time; ``failing`` names a token whose call fails.
    """

    def __init__(self, history, *, failing: str | None = None) -> None:
        self.history = history
        self.failing = failing
        self.clients: list[FakePrices] = []
        self.lock = threading.Lock()
        self.calls = 0
        self.meet = threading.Barrier(2, timeout=10)

    def client(self) -> FakePrices:
        service = self

        class Client(FakePrices):
            def price_history(self, token_ids, start, end):
                with service.lock:
                    service.calls += 1
                    early = service.calls <= 2
                if early:
                    service.meet.wait()
                if service.failing in token_ids:
                    self.asked.append((list(token_ids), start, end))
                    raise HttpError("data-api.polymarket.com failed after 3 attempts: HTTP 429")
                return super().price_history(token_ids, start, end)

        made = Client(self.history)
        with self.lock:
            self.clients.append(made)
        return made


def many_markets(store) -> tuple[list[str], list[str]]:
    """Two games, the first with 61 markets: four calls for it, one for the second."""
    return archive_ladders(store, totals=tuple(180.5 + step for step in range(60)))


def priced_some(slugs: list[str]) -> dict[str, list[tuple[datetime, float]]]:
    """A record with prices in the minutes before tip-off for some, outside them or none for others."""
    history = {}
    for number, slug in enumerate(slugs):
        tip = TIP if number < 61 else LATE_TIP
        price = round(0.05 + (number * 37 % 90) / 100, 3)
        if number % 7 == 3:
            continue  # nothing on record
        if number % 7 == 5:
            history[f"{slug}:0"] = [(tip - timedelta(minutes=30), price)]  # too early
            continue
        history[f"{slug}:0"] = [
            (tip - timedelta(minutes=8), price),
            (tip - timedelta(minutes=3), round(price + 0.01, 3)),
            (tip - timedelta(minutes=2), round(price - 0.02, 3)),
        ]
    return history


def closes_table(store) -> list[tuple]:
    return store._db.execute("SELECT * FROM closes ORDER BY rowid").fetchall()


def test_closes_asked_for_several_at_a_time_go_on_record_as_if_one_at_a_time():
    # A day after the first game's tip-off, not after the second's: both kinds of no price.
    now = TIP + CLOSE_FINAL + timedelta(minutes=5)
    with Store(":memory:") as one_by_one, Store(":memory:") as together:
        early, late = many_markets(one_by_one)
        assert many_markets(together) == (early, late)
        history = priced_some([*early, *late])
        alone = FakePrices(history)
        pauses: list[float] = []
        expected = ingest_closes(alone, one_by_one, now=now, sleep=pauses.append)

        service, unused = PriceService(history), FakePrices()
        worker_pauses: list[float] = []
        found = ingest_closes(
            unused, together, now=now, sleep=worker_pauses.append,
            workers=CLOSE_WORKERS, new_client=service.client,
        )  # fmt: skip

        assert found == expected == (62, 44)
        assert closes_table(together) == closes_table(one_by_one)
        # The 17 of the first game with no price in those minutes are on record as having none.
        assert len(closes_table(together)) == 2 * 44 + 2 * 17
        assert [m.slug for m in together.markets_awaiting_close(now)] == late
        assert [m.slug for m in one_by_one.markets_awaiting_close(now)] == late
        # Every call made once, each by a worker with a client of its own, never the one given.
        asked = sorted(call for client in service.clients for call in client.asked)
        assert asked == sorted(alone.asked) and len(asked) == 5
        assert unused.asked == []
        assert 2 <= len(service.clients) <= CLOSE_WORKERS == 4
        # A worker pauses between its own calls only.
        assert len(pauses) == 4 and len(worker_pauses) == 5 - len(service.clients)


def test_a_failed_call_among_several_keeps_the_answers_in_and_is_raised():
    now = LATE_TIP + timedelta(hours=3)
    with Store(":memory:") as store:
        early, late = many_markets(store)
        history = priced_some([*early, *late])
        # The last call fails: the four before it are on record.
        service = PriceService(history, failing=f"{late[0]}:0")
        with pytest.raises(HttpError, match="HTTP 429"):
            ingest_closes(
                FakePrices(), store, now=now, sleep=lambda s: None, workers=4,
                new_client=service.client,
            )  # fmt: skip
        waiting = {m.slug for m in store.markets_awaiting_close(now)}
        assert waiting == {slug for n, slug in enumerate(early) if n % 7 in (3, 5)} | set(late)

    with Store(":memory:") as store:
        assert many_markets(store) == (early, late)
        # The first call fails: what the others brought back is on record all the same.
        service = PriceService(history, failing=f"{early[0]}:0")
        with pytest.raises(HttpError):
            ingest_closes(
                FakePrices(), store, now=now, sleep=lambda s: None, workers=4,
                new_client=service.client,
            )  # fmt: skip
        waiting = {m.slug for m in store.markets_awaiting_close(now)}
        assert set(early[:20]) <= waiting
        with Store(":memory:") as reference:
            many_markets(reference)
            ingest_closes(FakePrices(history), reference, now=now, sleep=lambda s: None)
            kept = {row[0]: row for row in closes_table(reference)}
            for row in closes_table(store):
                assert row == kept[row[0]]
