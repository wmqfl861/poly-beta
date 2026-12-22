import pandas as pd
import pytest

from blpoly.data import football_data_org as fdo


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


class _Session:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, headers=None, timeout=None, params=None):
        self.calls.append((url, headers, params))
        return _Resp(self.payload)


def test_upcoming_parses_and_filters():
    now = pd.Timestamp("2026-12-10T12:00:00Z")
    payload = {"matches": [
        {"id": 1, "utcDate": "2026-12-12T14:30:00Z", "status": "TIMED", "matchday": 14,
         "homeTeam": {"name": "FC Bayern München"}, "awayTeam": {"name": "TSG 1899 Hoffenheim"}},
        {"id": 2, "utcDate": "2026-12-09T19:30:00Z", "status": "FINISHED", "matchday": 13,
         "homeTeam": {"name": "Borussia Dortmund"}, "awayTeam": {"name": "SC Freiburg"}},
    ]}
    s = _Session(payload)
    df = fdo.upcoming("BL1", days=7, key="k", now=now, session=s)
    assert list(df["home"]) == ["FC Bayern München"] and df["kickoff"].iloc[0].tzinfo is not None
    url, headers, params = s.calls[0]
    assert url.endswith("/competitions/BL1/matches") and headers["X-Auth-Token"] == "k"
    assert params == {"dateFrom": "2026-12-10", "dateTo": "2026-12-17"}


def test_bl2_not_in_free_tier():
    with pytest.raises(ValueError):
        fdo.upcoming("BL2", key="k")
