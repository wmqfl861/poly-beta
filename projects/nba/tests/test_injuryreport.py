from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from nbapoly import injuryreport as ir
from nbapoly.injuryreport import (
    EASTERN,
    NOT_SUBMITTED,
    InjuryArchive,
    Report,
    Word,
    file_name,
    known_slot,
    match_names,
    name_key,
    parse_words,
    reason_kind,
    slot_of,
)


def et(*args) -> datetime:
    return datetime(*args, tzinfo=EASTERN)


# --- slots and names -------------------------------------------------------------


def test_hourly_slots_before_the_switch_and_quarter_hours_after():
    assert slot_of(et(2025, 1, 15, 17, 44)) == et(2025, 1, 15, 17, 0)
    assert file_name(et(2025, 1, 15, 17, 0)) == "Injury-Report_2025-01-15_05PM.pdf"
    assert file_name(et(2025, 1, 15, 0, 0)) == "Injury-Report_2025-01-15_12AM.pdf"
    assert file_name(et(2025, 1, 15, 12, 0)) == "Injury-Report_2025-01-15_12PM.pdf"
    assert slot_of(et(2025, 12, 22, 8, 59)) == et(2025, 12, 22, 8, 0)
    assert slot_of(et(2025, 12, 22, 9, 14)) == et(2025, 12, 22, 9, 0)
    assert slot_of(et(2026, 12, 5, 17, 44)) == et(2026, 12, 5, 17, 30)
    assert file_name(et(2026, 12, 5, 17, 30)) == "Injury-Report_2026-12-05_05_30PM.pdf"
    assert file_name(et(2026, 12, 5, 0, 15)) == "Injury-Report_2026-12-05_12_15AM.pdf"


def test_slot_of_works_from_any_time_zone():
    assert slot_of(datetime(2025, 1, 15, 22, 44, tzinfo=timezone.utc)) == et(2025, 1, 15, 17, 0)


def test_known_slot_waits_for_the_report_to_be_made_and_published():
    # Hourly reports are made at half past: at 18:20 the 17:00 one (made 17:30) is known.
    assert known_slot(et(2025, 1, 15, 18, 20)) == et(2025, 1, 15, 17, 0)
    # At 18:44 the 18:00 one (made 18:30) is not yet 15 minutes old.
    assert known_slot(et(2025, 1, 15, 18, 44)) == et(2025, 1, 15, 17, 0)
    assert known_slot(et(2025, 1, 15, 18, 45)) == et(2025, 1, 15, 18, 0)
    # Quarter-hourly reports are made on the slot.
    assert known_slot(et(2026, 12, 5, 18, 20)) == et(2026, 12, 5, 18, 0)
    assert known_slot(et(2026, 12, 5, 18, 29)) == et(2026, 12, 5, 18, 0)
    # Across the switch: at 09:10 on 2025-12-22 the last hourly one is the newest known.
    assert known_slot(et(2025, 12, 22, 9, 10)) == et(2025, 12, 22, 8, 0)
    assert known_slot(et(2025, 12, 22, 9, 20)) == et(2025, 12, 22, 9, 0)


# --- reading the table --------------------------------------------------------------

HEAD = [(23, "Game"), (45, "Date"), (120, "Game"), (142, "Time"), (200, "Matchup"),
        (264, "Team"), (425, "Player"), (455, "Name"), (586, "Current"), (620, "Status"),
        (666, "Reason")]  # fmt: skip


def words(page: int, top: float, cells: list[tuple[float, str]]) -> list[Word]:
    out = []
    for x, text in cells:
        for offset, part in enumerate(text.split()):
            out.append(Word(page, x + 8 * offset, top, part))
    return out


def title(page: int, made: str) -> list[Word]:
    return words(page, 45, [(289, f"Injury Report: {made}")])


def test_parses_entries_with_wrapped_reasons_and_carried_cells():
    w = title(0, "12/05/26 05:00 PM") + words(0, 107, HEAD)
    # A reason wrapped around the player's line, above and below.
    w += words(0, 129, [(667, "Injury/Illness - Right Knee")])
    w += words(0, 136, [(24, "12/05/2026"), (121, "07:30 (ET)"), (201, "BOS@DET"),
                        (265, "Detroit Pistons"), (426, "Cunningham, Cade"), (587, "Out")])  # fmt: skip
    w += words(0, 143, [(667, "Tendinopathy")])
    # The next player: every cell but his own left blank.
    w += words(0, 165, [(426, "Jones, Isaac"), (587, "Questionable"), (667, "Rest")])
    # The other side of the game.
    w += words(0, 190, [(265, "Boston Celtics"), (426, "Brown, Jaylen"), (587, "Probable"),
                        (667, "Injury/Illness - Left Knee; Soreness")])  # fmt: skip
    w += words(0, 538, [(398, "Page 1 of 2")])
    # Page two: title again, no headings, cells carried over.
    w += title(1, "12/05/26 05:00 PM")
    w += words(1, 83, [(426, "Holiday, Jrue"), (587, "Doubtful"), (667, "G League - Two-Way")])
    w += words(1, 105, [(121, "10:00 (ET)"), (201, "LAC@POR"), (265, "LA Clippers"),
                        (667, NOT_SUBMITTED)])  # fmt: skip
    w += words(1, 127, [(265, "Portland Trail Blazers"), (667, NOT_SUBMITTED)])

    report = parse_words(w)

    assert report.made == et(2026, 12, 5, 17, 0)
    assert report.unread == ()
    got = [(e.team, e.player, e.status, e.reason, e.away, e.home) for e in report.entries]
    assert got == [
        (
            "det",
            "Cunningham, Cade",
            "Out",
            "Injury/Illness - Right Knee Tendinopathy",
            "bos",
            "det",
        ),
        ("det", "Jones, Isaac", "Questionable", "Rest", "bos", "det"),
        ("bos", "Brown, Jaylen", "Probable", "Injury/Illness - Left Knee; Soreness", "bos", "det"),
        ("bos", "Holiday, Jrue", "Doubtful", "G League - Two-Way", "bos", "det"),
        ("lac", None, None, NOT_SUBMITTED, "lac", "por"),
        ("por", None, None, NOT_SUBMITTED, "lac", "por"),
    ]
    assert all(e.game_date == date(2026, 12, 5) for e in report.entries)
    assert report.entries[4].tip == "10:00 (ET)"
    assert not report.entries[4].submitted


def test_a_team_printed_level_with_the_first_line_of_a_wrapped_reason_belongs_to_the_next_player():
    w = title(0, "12/01/21 05:30 PM") + words(0, 107, HEAD)
    w += words(0, 330, [(24, "12/01/2021"), (121, "07:00 (ET)"), (201, "DEN@ORL"),
                        (265, "Denver Nuggets"), (426, "Rivers, Austin"), (587, "Out"),
                        (667, "Health and Safety Protocols")])  # fmt: skip
    w += words(0, 365, [(265, "Orlando Magic"), (667, "Injury/Illness - Left Ankle; Health &")])
    w += words(0, 373, [(426, "Carter-Williams, Michael"), (587, "Out"), (667, "safety protocols")])

    report = parse_words(w)

    assert report.made == et(2021, 12, 1, 17, 30)
    assert [(e.team, e.player, e.reason) for e in report.entries] == [
        ("den", "Rivers, Austin", "Health and Safety Protocols"),
        (
            "orl",
            "Carter-Williams, Michael",
            "Injury/Illness - Left Ankle; Health & safety protocols",
        ),
    ]


def test_lines_that_make_no_entry_are_kept_as_unread():
    w = title(0, "12/05/26 05:00 PM") + words(0, 107, HEAD)
    w += words(0, 136, [(24, "12/05/2026"), (121, "07:30 (ET)"), (201, "XXX@DET"),
                        (265, "Detroit Pistons"), (426, "Cunningham, Cade"), (587, "Out")])  # fmt: skip
    w += words(0, 160, [(426, "Stray, Name")])
    report = parse_words(w)
    assert report.entries == ()
    assert len(report.unread) == 2
    assert "unknown team" in report.unread[1] or "unknown team" in report.unread[0]


def test_a_page_without_title_or_headings_is_refused():
    with pytest.raises(ValueError):
        parse_words(words(0, 136, [(426, "Cunningham, Cade"), (587, "Out")]))
    with pytest.raises(ValueError):
        parse_words(title(0, "12/05/26 05:00 PM"))


def test_reason_kinds():
    assert reason_kind("Injury/Illness - Right Knee; Soreness") == "injury"
    assert reason_kind("Injury/Illness - Right Calf Injury Management") == "rest"
    assert reason_kind("Rest") == "rest"
    assert reason_kind("G League - Two-Way") == "g_league"
    assert reason_kind("G League - On Assignment") == "g_league"
    assert reason_kind("League Suspension") == "suspension"
    assert reason_kind("Personal Reasons") == "personal"
    assert reason_kind("Not With Team") == "personal"
    assert reason_kind("Health and Safety Protocols") == "injury"
    assert reason_kind("Coach's Decision") == "other"


def test_team_names():
    assert ir.team_code("LA Clippers") == "lac"
    assert ir.team_code("Los Angeles Clippers") == "lac"
    assert ir.team_code("Portland Trail Blazers") == "por"
    assert ir.team_code("Philadelphia 76ers") == "phi"
    assert ir.team_code("Team LeBron") is None


# --- names ---------------------------------------------------------------------------


def test_name_key_turns_report_names_around_and_drops_suffixes_and_accents():
    assert name_key("Pippen Jr., Scotty") == name_key("Scotty Pippen Jr.") == "scotty pippen"
    assert name_key("Williams III, Robert") == "robert williams"
    assert name_key("Dončić, Luka") == "luka doncic"
    assert name_key("Hunter, De'Andre") == "deandre hunter"
    assert name_key("Gilgeous-Alexander, Shai") == "shai gilgeous alexander"


def test_match_names_by_full_name_then_initial_then_unique_last_name():
    roster = {
        "1": "Cade Cunningham",
        "2": "Jalen Duren",
        "3": "GG Jackson II",
        "4": "Jaren Jackson Jr.",
        "5": "Nicolas Claxton",
        "6": "Jalen Smith",
        "7": "Jabari Smith Jr.",
    }
    got = match_names(
        [
            "Cunningham, Cade",
            "Duren, Jalen",
            "Jackson, GG",
            "Jackson Jr., Jaren",
            "Claxton, Nic",
            "Smith, J.",  # initial matches two players: left out
            "Nobody, Here",
        ],
        roster,
    )
    assert got == {
        "Cunningham, Cade": "1",
        "Duren, Jalen": "2",
        "Jackson, GG": "3",
        "Jackson Jr., Jaren": "4",
        "Claxton, Nic": "5",
    }


# --- fetching and keeping ----------------------------------------------------------------


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"") -> None:
        self.status_code = status
        self.content = body


class FakeSession:
    def __init__(self, answers) -> None:
        self.answers = list(answers)
        self.urls: list[str] = []

    def get(self, url, timeout=None):
        self.urls.append(url)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_fetch_treats_403_as_not_published_and_retries_server_trouble():
    assert ir.fetch(FakeSession([FakeResponse(403)]), "u", sleep=lambda s: None) is None
    assert ir.fetch(FakeSession([FakeResponse(404)]), "u", sleep=lambda s: None) is None
    session = FakeSession(
        [FakeResponse(503), requests.exceptions.Timeout("slow"), FakeResponse(200, b"%PDF-1.4 x")]
    )
    assert ir.fetch(session, "u", sleep=lambda s: None) == b"%PDF-1.4 x"
    with pytest.raises(ir.ArchiveError):
        ir.fetch(FakeSession([FakeResponse(503)] * 3), "u", sleep=lambda s: None)


def test_fetch_asks_again_for_a_body_that_broke_off_or_is_not_a_pdf():
    broken = [
        requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead"),
        requests.exceptions.ContentDecodingError("Received response with content-encoding: gzip"),
    ]
    session = FakeSession([*broken, FakeResponse(200, b"%PDF-1.4 x")])
    assert ir.fetch(session, "u", sleep=lambda s: None) == b"%PDF-1.4 x"
    assert len(session.urls) == 3
    session = FakeSession([FakeResponse(200, b"<html>"), FakeResponse(200, b"%PDF-1.4 x")])
    assert ir.fetch(session, "u", sleep=lambda s: None) == b"%PDF-1.4 x"
    for answers in ([broken[0]] * 3, [FakeResponse(200, b"<html>")] * 3):
        session = FakeSession(answers)
        with pytest.raises(ir.ArchiveError, match="failed after 3 attempts"):
            ir.fetch(session, "u", sleep=lambda s: None)
        assert len(session.urls) == 3


def test_fetch_reports_a_proxy_refusal_instead_of_calling_it_missing():
    session = FakeSession([requests.exceptions.ProxyError("Tunnel connection failed: 403")])
    with pytest.raises(ir.ArchiveError, match="proxy"):
        ir.fetch(session, "u", sleep=lambda s: None)


def sample_report(made: datetime) -> Report:
    return Report(
        made,
        (
            ir.Entry(
                date(2026, 12, 5),
                "07:30 (ET)",
                "bos",
                "det",
                "det",
                "Cunningham, Cade",
                "Out",
                "Rest",
            ),
            ir.Entry(
                date(2026, 12, 6), "07:00 (ET)", "lal", "okc", "okc", None, None, NOT_SUBMITTED
            ),
        ),
    )


def test_archive_round_trip_and_missing_slots(tmp_path: Path):
    slot = et(2026, 12, 5, 17, 0)
    with InjuryArchive(tmp_path / "inj.sqlite") as archive:
        archive.add(slot, sample_report(slot))
        archive.add(et(2026, 12, 5, 17, 15), None)
    with InjuryArchive(tmp_path / "inj.sqlite") as archive:
        assert archive.has(slot) and archive.has(et(2026, 12, 5, 17, 15))
        assert not archive.has(et(2026, 12, 5, 17, 30))
        known = archive.report(slot)
        assert known is not None and known.made == slot
        assert known.entries == sample_report(slot).entries
        assert archive.report(et(2026, 12, 5, 17, 15)) is None
        assert archive.made_times() == [(slot, slot)]


def test_fetch_slots_reads_new_slots_once(tmp_path: Path):
    slots = [et(2026, 12, 5, 17, 0), et(2026, 12, 5, 17, 10), et(2026, 12, 5, 17, 15)]
    session = FakeSession([FakeResponse(200, b"%PDF-1.4 a"), FakeResponse(403)])
    seen = []

    def reader(path: Path) -> Report:
        seen.append(path.read_bytes())
        return sample_report(et(2026, 12, 5, 17, 0))

    with InjuryArchive(tmp_path / "inj.sqlite") as archive:
        result = ir.fetch_slots(
            archive, slots, session=session, pause=0, reader=reader, scratch=tmp_path / "s.pdf"
        )
        again = ir.fetch_slots(archive, slots, session=FakeSession([]), pause=0, reader=reader)
    # 17:00 and 17:10 share a slot.
    assert session.urls == [
        f"{ir.ARCHIVE}/Injury-Report_2026-12-05_05_00PM.pdf",
        f"{ir.ARCHIVE}/Injury-Report_2026-12-05_05_15PM.pdf",
    ]
    assert (result.fetched, result.missing, result.failed) == (1, 1, 0)
    assert again.skipped == 2 and again.fetched == 0
    assert seen == [b"%PDF-1.4 a"]


def test_fetch_slots_does_not_store_a_report_it_cannot_read(tmp_path: Path):
    def reader(path: Path) -> Report:
        raise ValueError("new layout")

    with InjuryArchive(tmp_path / "inj.sqlite") as archive:
        result = ir.fetch_slots(
            archive,
            [et(2026, 12, 5, 17, 0)],
            session=FakeSession([FakeResponse(200, b"%PDF-1.4")]),
            pause=0,
            reader=reader,
            scratch=tmp_path / "s.pdf",
        )
        assert result.failed == 1
        assert not archive.has(et(2026, 12, 5, 17, 0))


def test_latest_known_report():
    times = [
        (et(2026, 12, 5, 17, 0), et(2026, 12, 5, 17, 0)),
        (et(2026, 12, 5, 17, 15), et(2026, 12, 5, 17, 15)),
    ]
    lag = timedelta(minutes=15)
    assert ir.latest_known(times, et(2026, 12, 5, 17, 14), lag) is None
    assert ir.latest_known(times, et(2026, 12, 5, 17, 29), lag) == times[0]
    assert ir.latest_known(times, et(2026, 12, 5, 17, 30), lag) == times[1]
