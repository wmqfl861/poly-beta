"""F20：OpenLigaDB 的解析（从真实返回裁出的几场）和 upcoming 的时间过滤。假 session，不联网。"""
import json
from pathlib import Path

import pandas as pd

from blpoly.data import openligadb as o

RAW = json.loads((Path(__file__).parent / "fixtures" / "oldb_bl1_sample.json").read_text(encoding="utf-8"))


class S:
    def __init__(self):
        self.urls = []

    def get(self, url, timeout=None, headers=None):
        self.urls.append(url)

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return RAW
        return R()


def test_to_frame_final_and_half_time():
    d = o.to_frame(RAW, "BL1")
    assert list(d["match_id"]) == [83269, 83264, 83266, 83273, 83275]
    r = d.iloc[0]   # 汉堡 1:3 沙尔克，半场 0:3
    assert (r.home, r.away, bool(r.finished), r.hg, r.ag, r.hthg, r.htag) == ("Hamburger SV", "FC Schalke 04", True, 1, 3, 0, 3)
    assert r.kickoff == pd.Timestamp("2026-12-11T19:30:00Z") and r.date == pd.Timestamp("2026-12-11") and r.matchday == 13
    u = d.iloc[3]   # 还没踢：没有比分
    assert not u.finished and pd.isna(u.hg) and pd.isna(u.hthg)
    assert d.iloc[2][["hg", "ag"]].tolist() == [3, 1]       # 霍芬海姆 3:1 拜仁（终场，不是半场 1:1）


def test_upcoming_time_window():
    s = S()
    now = pd.Timestamp("2026-12-17T12:00:00Z")
    up = o.upcoming("BL1", 2026, days=2.5, now=now, session=s)
    assert list(up["match_id"]) == [83273, 83275]           # 已结束的不要；未来 2.5 天内的按开球时间排好
    assert s.urls == ["https://api.openligadb.de/getmatchdata/bl1/2026"]
    assert o.upcoming("BL1", 2026, days=1.5, now=now, session=s)["match_id"].tolist() == [83273]
    late = o.upcoming("BL1", 2026, days=2, now=pd.Timestamp("2026-12-18T21:00:00Z"), session=s)
    assert late["match_id"].tolist() == [83273, 83275]      # 开球 2 小时内、还没结束的仍保留（由 run_matchday 再去掉）


# ---------------- F12：欧战赛程改用 OpenLigaDB（踢完的也在），带缓存 ----------------
EURO = json.loads((Path(__file__).parent / "fixtures" / "oldb_euro_sample.json").read_text(encoding="utf-8"))


class EuroS:
    """按 URL 里的赛事代码返回裁好的真实数据；missing 里的代码返回 404。"""

    def __init__(self, missing=()):
        self.urls, self.missing = [], set(missing)

    def get(self, url, timeout=None, headers=None):
        self.urls.append(url)
        code = url.rstrip("/").split("/")[-2]
        status = 404 if code in self.missing else 200

        class R:
            status_code = status

            def raise_for_status(self):
                if status >= 400:
                    raise RuntimeError(f"HTTP {status}")

            def json(self):
                return EURO.get(code.replace("2026", "2026"), [])
        return R()


def test_european_fixtures_skip_missing_codes():
    s = EuroS(missing={"uecl2026"})
    e = o.european_fixtures(2026, session=s)
    assert s.urls == ["https://api.openligadb.de/getmatchdata/ucl/2026", "https://api.openligadb.de/getmatchdata/uel2026/2026",
                      "https://api.openligadb.de/getmatchdata/uecl2026/2026"]
    assert list(e.columns) == ["kickoff", "home", "away", "comp"] and e.attrs["failed"] == ["uecl2026"]
    assert set(e["comp"]) == {"ucl", "uel2026"} and len(e) == 8
    hof = e[(e["away"] == "TSG Hoffenheim") & (e["kickoff"] < pd.Timestamp("2026-12-31", tz="UTC"))].iloc[0]
    assert hof["home"] == "RSC Anderlecht" and hof["kickoff"] == pd.Timestamp("2026-12-10T17:45:00Z")   # 已经踢完的也在


def test_european_fixtures_cache(tmp_path):
    now = pd.Timestamp("2026-12-12T10:00:00Z")
    s = EuroS()
    a = o.cached_european_fixtures(2026, tmp_path, 6, session=s, now=now)
    assert len(s.urls) == 3 and a.attrs["source"] == "api" and (tmp_path / "euro_2026.json").exists()
    b = o.cached_european_fixtures(2026, tmp_path, 6, session=s, now=now + pd.Timedelta(hours=5))
    assert len(s.urls) == 3 and b.attrs["source"] == "cache" and len(b) == len(a) and b["kickoff"].equals(a["kickoff"])
    o.cached_european_fixtures(2026, tmp_path, 6, session=s, now=now + pd.Timedelta(hours=7))     # 过期：重新取
    assert len(s.urls) == 6
    o.cached_european_fixtures(2026, tmp_path, 6, ["ucl"], session=s, now=now + pd.Timedelta(hours=7))   # 代码列表变了：重新取
    assert len(s.urls) == 7
    empty = o.cached_european_fixtures(2026, tmp_path / "e", 6, session=EuroS(missing={"ucl", "uel2026", "uecl2026"}), now=now)
    assert empty.empty and not (tmp_path / "e" / "euro_2026.json").exists()                     # 空结果不缓存
    (tmp_path / "euro_2026.json").write_text("{坏了", encoding="utf-8")
    assert len(o.cached_european_fixtures(2026, tmp_path, 6, session=s, now=now)) > 0            # 缓存坏了：当作没有


def test_rest_days_after_euro_match():
    from blpoly.features.schedule_form import rest_adjustments, rest_days

    e = o.european_fixtures(2026, session=EuroS())
    played = e.assign(date=e["kickoff"].dt.tz_localize(None))
    d = rest_days("TSG Hoffenheim", pd.Timestamp("2026-12-13 16:30"), played)
    assert abs(d - 2.95) < 0.01
    assert [round(a.pct(), 4) for a in rest_adjustments("home", "TSG Hoffenheim", d)] == [-0.015, 0.015]
