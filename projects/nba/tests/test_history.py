from datetime import datetime, timezone

import pytest
from fakes import FakeHttp
from samples import espn_event

from nbapoly.history import (
    LISTING,
    fetch,
    list_season,
    read_gzip_json,
    read_listing,
    season_months,
    season_of,
    summary_path,
)
from nbapoly.http import BlockedHost, HttpError

FINAL = dict(away_periods=[25, 25, 25, 25], home_periods=[30, 20, 30, 21], status="STATUS_FINAL")


def event(espn_id, date, *, season=2016, season_type=2, final=True, away=13, home=25):
    out = espn_event(espn_id, date, away, home, season_type=season_type, **(FINAL if final else {}))
    out["season"]["year"] = season
    return out


def test_a_season_is_named_after_the_year_it_ends_in():
    assert season_of(datetime(2015, 10, 27, tzinfo=timezone.utc)) == 2016
    assert season_of(datetime(2016, 6, 19, tzinfo=timezone.utc)) == 2016
    assert season_of(datetime(2026, 12, 6, tzinfo=timezone.utc)) == 2027


def test_months_listed_reach_from_september_before_to_october_of_the_season():
    months = season_months(2020)
    assert months[0] == "201909" and months[-1] == "202010"
    assert "201912" in months and "202001" in months
    assert len(months) == 14


def scoreboard(by_month):
    def handler(url, params):
        if url.endswith("/scoreboard"):
            return {"events": by_month.get(params["dates"], [])}
        raise AssertionError(f"unexpected request {url} {params}")

    return handler


def test_listing_keeps_only_the_seasons_games_that_count():
    by_month = {
        "201510": [
            event("1", "2015-10-28T00:00Z"),
            event("2", "2015-10-10T00:00Z", season_type=1),  # preseason
        ],
        "201602": [event("3", "2016-02-15T01:00Z", away=99, home=98)],  # All-Star teams
        "201604": [event("4", "2016-04-20T00:00Z", season_type=3), event("1", "2015-10-28T00:00Z")],
        "201610": [event("5", "2016-10-26T00:00Z", season=2017)],  # next season
    }
    http = FakeHttp(scoreboard(by_month))
    events = list_season(http, 2016, pause=0.0, sleep=lambda _: None)
    assert [e["id"] for e in events] == ["1", "4"]
    assert len(http.calls) == 14
    assert http.calls[0][1] == {"dates": "201509", "limit": 500}


def summary_answer(espn_id):
    return {"boxscore": {"teams": [], "players": []}, "plays": [], "header": {"id": espn_id}}


def fetching(by_month, summaries):
    def handler(url, params):
        if url.endswith("/scoreboard"):
            return {"events": by_month.get(params["dates"], [])}
        if url.endswith("/summary"):
            answer = summaries[params["event"]]
            return answer(params["event"]) if callable(answer) else answer
        raise AssertionError(url)

    return handler


def test_fetch_saves_each_finished_games_summary_and_resumes(tmp_path):
    by_month = {
        "201511": [event("1", "2015-11-01T00:00Z"), event("2", "2015-11-02T00:00Z")],
        "201512": [event("3", "2015-12-01T00:00Z", final=False)],  # postponed, never played
    }
    http = FakeHttp(fetching(by_month, {"1": summary_answer, "2": summary_answer}))
    result = fetch(http, tmp_path, [2016], current=2027, pause=0.0, sleep=lambda _: None)
    assert (result.saved, result.already, result.failed) == (2, 0, [])
    assert result.seasons == {2016: 2}
    assert read_gzip_json(summary_path(tmp_path, 2016, "2"))["header"] == {"id": "2"}
    assert [e["id"] for e in read_listing(tmp_path, 2016)] == ["1", "2", "3"]
    assert (tmp_path / "2016" / LISTING).exists()

    # A past season's listing is not asked for again, and saved games are skipped.
    again = FakeHttp(fetching(by_month, {}))
    result = fetch(again, tmp_path, [2016], current=2027, pause=0.0, sleep=lambda _: None)
    assert (result.saved, result.already) == (0, 2)
    assert again.calls == []


def test_the_current_season_is_listed_afresh_for_newly_finished_games(tmp_path):
    first = {"202611": [event("1", "2026-11-01T00:00Z", season=2027)]}
    fetch(FakeHttp(fetching(first, {"1": summary_answer})), tmp_path, [2027], current=2027,
          pause=0.0, sleep=lambda _: None)  # fmt: skip
    later = {"202611": first["202611"] + [event("2", "2026-11-05T00:00Z", season=2027)]}
    http = FakeHttp(fetching(later, {"2": summary_answer}))
    result = fetch(http, tmp_path, [2027], current=2027, pause=0.0, sleep=lambda _: None)
    assert (result.saved, result.already) == (1, 1)


def test_failed_summaries_are_reported_and_left_for_next_time(tmp_path):
    by_month = {"201511": [event("1", "2015-11-01T00:00Z"), event("2", "2015-11-02T00:00Z")]}
    answers = {"1": HttpError("timed out"), "2": {"plays": []}}  # the second has no box score
    result = fetch(FakeHttp(fetching(by_month, answers)), tmp_path, [2016], current=2027,
                   pause=0.0, sleep=lambda _: None)  # fmt: skip
    assert result.saved == 0
    assert [problem.split(":")[0] for problem in result.failed] == ["2016/1", "2016/2"]
    assert not summary_path(tmp_path, 2016, "1").exists()


def test_a_blocked_host_stops_the_download_at_once(tmp_path):
    by_month = {"201511": [event("1", "2015-11-01T00:00Z"), event("2", "2015-11-02T00:00Z")]}
    answers = {"1": BlockedHost("site.api.espn.com is blocked", status=403), "2": summary_answer}
    http = FakeHttp(fetching(by_month, answers))
    with pytest.raises(BlockedHost):
        fetch(http, tmp_path, [2016], current=2027, pause=0.0, sleep=lambda _: None)
    assert [params for url, params in http.calls if url.endswith("/summary")] == [{"event": "1"}]


def test_too_many_failures_in_a_row_stop_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr("nbapoly.history.MAX_FAILURES_IN_A_ROW", 2)
    games = [event(str(i), f"2015-11-0{i}T00:00Z") for i in range(1, 6)]
    answers = {str(i): HttpError("server error") for i in range(1, 6)}
    with pytest.raises(RuntimeError, match="3 summaries failed in a row"):
        fetch(FakeHttp(fetching({"201511": games}, answers)), tmp_path, [2016], current=2027,
              pause=0.0, sleep=lambda _: None)  # fmt: skip


def test_games_already_in_the_history_database_are_not_fetched_again(tmp_path):
    # ESPN's raw summaries are not backed up: a new environment has none of them, while
    # the history database restored from the backup has read them all in long ago.
    by_month = {"201511": [event("1", "2015-11-01T00:00Z"), event("2", "2015-11-02T00:00Z")]}
    http = FakeHttp(fetching(by_month, {"2": summary_answer}))
    result = fetch(http, tmp_path, [2016], current=2016, pause=0.0, sleep=lambda _: None,
                   skip={"1"})  # fmt: skip
    assert (result.saved, result.already, result.failed) == (1, 1, [])
    assert [params for url, params in http.calls if url.endswith("/summary")] == [{"event": "2"}]
    assert not summary_path(tmp_path, 2016, "1").exists()


def test_the_summaries_saved_before_a_failure_are_kept(tmp_path, monkeypatch):
    by_month = {"201511": [event(str(i), f"2015-11-0{i}T00:00Z") for i in range(1, 4)]}
    answers = {"1": summary_answer, "2": HttpError("timed out"), "3": summary_answer}
    result = fetch(FakeHttp(fetching(by_month, answers)), tmp_path, [2016], current=2027,
                   pause=0.0, sleep=lambda _: None)  # fmt: skip
    assert result.saved == 2 and [p.split(":")[0] for p in result.failed] == ["2016/2"]
    assert summary_path(tmp_path, 2016, "3").exists()
    # Stopped after too many failures in a row, what came before stays saved too.
    monkeypatch.setattr("nbapoly.history.MAX_FAILURES_IN_A_ROW", 1)
    by_month["201511"] += [event(str(i), f"2015-11-0{i}T00:00Z") for i in range(4, 8)]
    answers.update({"4": summary_answer, **{str(i): HttpError("server error") for i in (5, 6, 7)}})
    with pytest.raises(RuntimeError, match="summaries failed in a row"):
        fetch(FakeHttp(fetching(by_month, answers)), tmp_path, [2016], current=2016,
              pause=0.0, sleep=lambda _: None)  # fmt: skip
    assert summary_path(tmp_path, 2016, "4").exists()
