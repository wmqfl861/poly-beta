"""O4 第 1 项（赔率缓存，用户 12-14 同意 180 分钟）、第 3 项（min_remaining）、--no-odds、
第 4 项（取不到 Pinnacle 时用 football-data.co.uk fixtures.csv 的市场平均赔率，用户 12-14 同意）。全部用假 session，不联网。"""
import json
from pathlib import Path

import pandas as pd
import requests

import e2e_helpers as E
from blpoly.data import football_data_uk as fdu
from blpoly.data.odds_api import OddsAPI, cached_odds, odds_frame

FIX = Path(__file__).parent / "fixtures" / "fdcouk_fixtures_sample.csv"
T0 = pd.Timestamp("2026-12-18T00:00:00Z")


def _events(home="Team00", away="Team01", ko=None):
    ko = ko or "2026-12-19T14:30:00Z"
    return [{"home_team": home, "away_team": away, "commence_time": ko, "bookmakers": [
        {"key": "pinnacle", "last_update": "2026-12-18T00:00:00Z", "markets": [
            {"key": "h2h", "outcomes": [{"name": home, "price": 2.1}, {"name": "Draw", "price": 3.5}, {"name": away, "price": 3.6}]},
            {"key": "totals", "outcomes": [{"name": "Over", "price": 1.9, "point": 2.5}, {"name": "Under", "price": 1.95, "point": 2.5}]}]}]}]


class CountingSession:
    """假 session：记下每次请求的 URL（不含查询串），返回 200 和固定的赔率；剩余额度从 remaining 开始每次减 2。"""

    def __init__(self, remaining=50, events=None):
        self.calls, self.remaining, self.events = [], remaining, events if events is not None else _events()

    def get(self, url, params=None, timeout=None, **k):
        self.calls.append(url)
        self.remaining -= 2
        r = requests.Response()
        r.status_code = 200
        r._content = json.dumps(self.events).encode()
        r.headers["x-requests-remaining"] = str(self.remaining)
        return r


def test_cache_minutes_zero_is_old_behaviour(tmp_path):
    s = CountingSession()
    oa = OddsAPI(key="FAKE_KEY_123456", session=s)
    for _ in range(2):
        ev, info = cached_odds(oa, "BL1", tmp_path, cache_minutes=0)
        assert info["source"] == "api" and len(ev) == 1
    assert len(s.calls) == 2 and not list(tmp_path.iterdir())     # 每次都请求，不写缓存文件


def test_cache_hit_within_window_and_refetch_after(tmp_path):
    s = CountingSession()
    oa = OddsAPI(key="FAKE_KEY_123456", session=s)
    ev, info = cached_odds(oa, "BL1", tmp_path, cache_minutes=180, now=T0)
    assert info["source"] == "api" and len(s.calls) == 1
    d = json.loads((tmp_path / "odds_BL1.json").read_text(encoding="utf-8"))
    assert d["remaining"] == "48" and d["events"] == ev and "FAKE_KEY" not in json.dumps(d)
    fetched = pd.Timestamp(d["fetched_at"])
    ev2, info2 = cached_odds(OddsAPI(key="FAKE_KEY_123456", session=s), "BL1", tmp_path, cache_minutes=180,
                             now=fetched + pd.Timedelta(minutes=179))
    assert info2["source"] == "cache" and round(info2["age_min"]) == 179 and info2["remaining"] == "48" and len(s.calls) == 1
    assert odds_frame(ev2).iloc[0]["book_1x2"] == "pinnacle"
    _, info3 = cached_odds(OddsAPI(key="FAKE_KEY_123456", session=s), "BL1", tmp_path, cache_minutes=180,
                           now=fetched + pd.Timedelta(minutes=181))
    assert info3["source"] == "api" and len(s.calls) == 2
    _, info4 = cached_odds(OddsAPI(key="FAKE_KEY_123456", session=s), "BL2", tmp_path, cache_minutes=180, now=T0)
    assert info4["source"] == "api" and len(s.calls) == 3                                  # 每个联赛各自缓存


def test_bad_or_empty_cache_is_ignored(tmp_path):
    s = CountingSession()
    (tmp_path / "odds_BL1.json").write_text("", encoding="utf-8")                           # 被杀时留下的空文件
    _, info = cached_odds(OddsAPI(key="FAKE_KEY_123456", session=s), "BL1", tmp_path, cache_minutes=180)
    assert info["source"] == "api" and len(s.calls) == 1
    s2 = CountingSession(events=[])
    cached_odds(OddsAPI(key="FAKE_KEY_123456", session=s2), "BL2", tmp_path, cache_minutes=180)
    assert not (tmp_path / "odds_BL2.json").exists()                                        # 空结果不缓存


def test_min_remaining(tmp_path):
    s = CountingSession(remaining=7)
    oa = OddsAPI(key="FAKE_KEY_123456", session=s)
    cached_odds(oa, "BL1", tmp_path, cache_minutes=60, min_remaining=0, now=T0)            # 剩余 5
    _, info = cached_odds(OddsAPI(key="FAKE_KEY_123456", session=s), "BL1", tmp_path, cache_minutes=60, min_remaining=10,
                          now=T0 + pd.Timedelta(hours=2))
    assert info == {"source": "skipped", "remaining": 5} and len(s.calls) == 1
    _, info = cached_odds(oa, "BL2", tmp_path, cache_minutes=0, min_remaining=10)            # 本次运行里已知剩余 5
    assert info["source"] == "skipped" and len(s.calls) == 1


def test_fixture_odds_from_real_sample():
    raw = pd.read_csv(FIX)
    fx = pd.concat([fdu.normalize(g, div) for div, g in raw[raw["Div"].isin(["D1", "D2"])].groupby("Div")], ignore_index=True)
    bl1 = fdu.fixture_odds(fx, "BL1")
    assert list(bl1["home"]) == ["Hamburg", "Dortmund", "FC Koln"] and set(bl1["book_1x2"]) == {"fdcouk_avg"}
    r = bl1.iloc[0]
    assert (r.h, r.d, r.a, r.total_line, r.over, r.under) == (2.22, 3.48, 3.03, 2.5, 1.70, 2.08)
    assert r.date == pd.Timestamp("2026-12-11")
    dort = bl1.iloc[1]
    assert pd.isna(dort.over) and pd.isna(dort.total_line) and pd.isna(dort.book_ou)          # 缺大小球：只用胜平负
    bl2 = fdu.fixture_odds(fx, "BL2")
    assert list(bl2["home"]) == ["Bielefeld"]                                                # 缺胜平负平均赔率的跳过
    assert fdu.fixture_odds(pd.DataFrame(), "BL1").empty


def _fixtures_for(ko, rows=(("Team00", "Team01"),)):
    d = ko.tz_convert("Europe/Berlin")
    return pd.DataFrame([{"Div": "D1", "Date": f"{d:%d/%m/%Y}", "Time": "14:30", "HomeTeam": h, "AwayTeam": a, "AvgH": 2.10,
                          "AvgD": 3.50, "AvgA": 3.60, "Avg>2.5": 1.90, "Avg<2.5": 1.95} for h, a in rows])


def test_e2e_fallback_market_average(tmp_path, monkeypatch):
    calls = []

    def fake_load(*a, **k):
        calls.append(1)
        raw = _fixtures_for(pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=24))
        return pd.concat([fdu.normalize(g, div) for div, g in raw.groupby("Div")], ignore_index=True)

    monkeypatch.setattr(fdu, "load_fixtures", fake_load)
    r = E.run(tmp_path, monkeypatch, extra_cfg="market_prior: {fallback_fixtures_csv: true}\n")
    assert len(calls) == 1
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    first = q[q["home"] == "Team00"]
    assert set(first["ref_book"]) == {"fdcouk_avg"} and first["q_ref"].notna().all()
    assert q[q["home"] == "Team04"]["ref_book"].isna().all() and q[q["home"] == "Team04"]["gap_big"].isna().all()
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "参考（市场平均）" in rep


def test_e2e_fallback_off_by_default(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(fdu, "load_fixtures", lambda *a, **k: calls.append(1) or pd.DataFrame())
    r = E.run(tmp_path, monkeypatch)
    assert not calls
    q = pd.read_csv(E.latest(r.dir, "*_all_quotes.csv"))
    assert q["ref_book"].isna().all()


def test_e2e_cache_and_no_odds(tmp_path, monkeypatch):
    """两次扫描：第二次用缓存，不再请求；--no-odds 时 The Odds API 一个请求都不发（包括欧战 /events）。"""
    import blpoly.data.odds_api as oa_mod

    s = CountingSession(events=_events(ko=(pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=24)).isoformat()))
    monkeypatch.setenv("ODDS_API_KEY", "FAKE_KEY_123456")
    real_oa, real_euro = oa_mod.OddsAPI, oa_mod.european_fixtures

    class FakeOddsAPI(real_oa):
        def __init__(self, key=None, session=None):
            super().__init__(key, session=s)

    monkeypatch.setattr(oa_mod, "OddsAPI", FakeOddsAPI)
    monkeypatch.setattr(oa_mod, "european_fixtures", lambda *a, **k: real_euro(*a, **{**k, "session": s}))
    cfg = "odds_api: {enabled: true, cache_minutes: 180}\n"
    E.run(tmp_path, monkeypatch, extra_cfg=cfg)
    odds_calls = [u for u in s.calls if u.endswith("/odds")]
    assert len(odds_calls) == 1 and (tmp_path / "data/cache/odds_BL1.json").exists()
    E.run(tmp_path, monkeypatch, extra_cfg=cfg)
    assert len([u for u in s.calls if u.endswith("/odds")]) == 1                    # 第二次命中缓存
    q = pd.read_csv(E.latest(tmp_path, "*_all_quotes.csv"))
    assert set(q[q["home"] == "Team00"]["ref_book"]) == {"pinnacle"}
    n = len(s.calls)
    (tmp_path / "data/cache/odds_BL1.json").unlink()
    E.run(tmp_path, monkeypatch, extra_cfg=cfg, argv_extra=("--no-odds",))
    assert len(s.calls) == n                                                          # 一个请求都没有
