from datetime import date, datetime, timezone

from nbapoly.schedule import scan_moments, scans_between


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def test_a_winter_day_has_eight_scans():
    got = [m.strftime("%H:%M") for m in scan_moments(date(2025, 12, 1), date(2025, 12, 1))]
    assert got == ["01:47", "03:47", "05:47", "18:20", "19:47", "21:47", "23:20", "23:47"]


def test_the_eastern_scans_follow_daylight_saving():
    got = [m.strftime("%H:%M") for m in scan_moments(date(2026, 4, 1), date(2026, 4, 1))]
    assert got == ["01:47", "03:47", "05:47", "17:20", "19:47", "21:47", "22:20", "23:47"]


def test_scans_between_includes_the_start_and_not_the_end():
    got = list(scans_between(utc(2025, 12, 1, 18, 20), utc(2025, 12, 1, 23, 20)))
    assert got == [utc(2025, 12, 1, 18, 20), utc(2025, 12, 1, 19, 47), utc(2025, 12, 1, 21, 47)]
