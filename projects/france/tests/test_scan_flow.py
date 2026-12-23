"""scan 主流程（不联网）：用与真实 Gamma 返回同结构的假数据替换网络调用。"""
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from ligue_poly import runner
from ligue_poly.config import load_config
from ligue_poly.polymarket.gamma import GammaClient
from ligue_poly.synthetic import synthetic_league

L1 = ["Angers", "Auxerre", "Brest", "Le Havre", "Le Mans", "Lens", "Lille", "Lorient", "Lyon", "Marseille",
      "Monaco", "Nice", "Paris FC", "Paris SG", "Rennes", "Strasbourg", "Toulouse", "Troyes"]
H, A = "Olympique Lyonnais", "AS Monaco FC"


def _history():
    df, truth = synthetic_league("F1", seed=21)
    mapping = dict(zip(truth["teams"], L1))
    df["home"] = df["home"].map(mapping)
    df["away"] = df["away"].map(mapping)
    return df


def _m(q, mtype, toks, outcomes=("Yes", "No"), **kw):
    d = {"id": toks[0], "question": q, "sportsMarketType": mtype, "outcomes": json.dumps(list(outcomes)),
         "clobTokenIds": json.dumps(list(toks)), "gameStartTime": kw.pop("start"), "acceptingOrders": True,
         "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True, "rebateRate": 0.15},
         "orderPriceMinTickSize": 0.01, "orderMinSize": 5}
    d.update(kw)
    return d


class FakeGamma(GammaClient):
    def __init__(self, *a, **k):
        start = (datetime.now(timezone.utc) + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S+00")
        day = start[:10]
        self.slug = f"fl1-lyo-asm-{day}"
        self.main = {"slug": self.slug, "title": f"{H} vs. {A}", "markets": [
            _m(f"Will {H} win on {day}?", "moneyline", ("h1", "h2"), start=start,
               marketMetadata={"opticOddsSelectionLine": "home"}),
            _m(f"Will {H} vs. {A} end in a draw?", "moneyline", ("d1", "d2"), start=start,
               marketMetadata={"opticOddsSelectionLine": "draw"}),
            _m(f"Will {A} win on {day}?", "moneyline", ("a1", "a2"), start=start,
               marketMetadata={"opticOddsSelectionLine": "away"})]}
        self.more = {"slug": self.slug + "-more-markets", "title": f"{H} vs. {A} - More Markets", "markets": [
            _m(f"Spread: {H} (-1.5)", "spreads", ("s1", "s2"), (H, A), start=start, line=-1.5,
               slug=self.slug + "-spread-home-1pt5"),
            _m(f"{H} vs. {A}: O/U 2.5", "totals", ("t1", "t2"), ("Over", "Under"), start=start, line=2.5),
            _m(f"{H} vs. {A}: Both Teams to Score", "both_teams_to_score", ("b1", "b2"), start=start),
            _m(f"{H} vs. {A}: {A} O/U 0.5", "soccer_team_totals", ("u1", "u2"), ("Over", "Under"), start=start,
               line=0.5, slug=self.slug + "-team-total-away-0pt5")]}

    def list_upcoming_main_events(self, tag_id=None, days=4, series_id=None, page_size=50, max_pages=20):
        return [self.main]

    def event_by_slug(self, slug):
        return self.more if slug.endswith("-more-markets") else self.main


class FakeClob:
    def __init__(self, *a, **k):
        pass

    def books(self, token_ids):
        rng = np.random.default_rng(3)
        out = {}
        for t in token_ids:
            mid = float(rng.uniform(0.2, 0.8))
            ask = round(mid + 0.01, 2)
            out[t] = {"best_bid": round(mid - 0.01, 2), "best_ask": ask, "asks": [(ask, 300.0), (ask + 0.01, 300.0)],
                      "bids": [], "tick_size": 0.01, "min_order_size": 5.0}
        return out


class NoEspn:
    """离线测试：ESPN 一律不可用（球员层跳过）。"""

    def __init__(self, *a, **k):
        self.calls = 0

    def get(self, *a, **k):
        raise requests.ConnectionError("offline")

    def scoreboard(self, *a, **k):
        return self.get()

    def calendar(self, *a, **k):
        return self.get()

    def summary(self, *a, **k):
        return self.get()


def test_scan_offline(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    monkeypatch.setattr(runner, "Espn", NoEspn)
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", FakeClob)
    res = runner.run_scan(cfg, days=4, offline_history=True)
    assert res["matches"] == 1
    html = open(res["report"], encoding="utf-8").read()
    assert "Lyon vs Monaco" in html and "让球" in html and "双方进球" in html
    rows = pd.read_sql("select * from signals", runner.Engine(cfg).store.conn)
    assert len(rows) == 14  # 胜平负 3×2 + 让球 2 + 总进球 2 + 双方进球 2 + 单队大小 2
    assert set(rows["accepted"]) <= {0, 1}


class CheapClob(FakeClob):
    """每个份额卖一都是 0.30：模型概率在 35–65% 的份额都会通过筛选（好检查 signal_list）。"""

    def books(self, token_ids):
        return {t: {"best_bid": 0.29, "best_ask": 0.30, "asks": [(0.30, 300.0), (0.31, 300.0)], "bids": [],
                    "tick_size": 0.01, "min_order_size": 5.0} for t in token_ids}


def _odds_cache(tmp_path, kickoff: str) -> None:
    """data/cache/odds_api 里刚抓的 Lyon–Monaco 赔率（与 The Odds API 返回同结构）。"""
    ev = [{"home_team": "Olympique Lyonnais", "away_team": "AS Monaco FC", "commence_time": kickoff,
           "bookmakers": [{"key": "pinnacle", "last_update": kickoff, "markets": [
               {"key": "h2h", "outcomes": [{"name": "Olympique Lyonnais", "price": 2.3}, {"name": "Draw", "price": 3.5},
                                           {"name": "AS Monaco FC", "price": 3.1}]},
               {"key": "totals", "outcomes": [{"name": "Over", "point": 2.5, "price": 1.9},
                                              {"name": "Under", "point": 2.5, "price": 1.95}]}]}]}]
    d = tmp_path / "cache" / "odds_api"
    d.mkdir(parents=True, exist_ok=True)
    (d / "soccer_france_ligue_one.json").write_text(json.dumps({
        "fetched_at": datetime.now(timezone.utc).isoformat(), "regions": "eu", "markets": "h2h,totals",
        "remaining": "300", "data": ev}))


def test_missing_reference_is_visible(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["model"]["residual"]["required"] = False  # 测试里没有训练好的修正层，只用统计核心
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["odds_api"]["key"] = "fake-key"  # 有 key 也不请求：scan --offline 只用缓存
    urls = []

    def no_network(self, url, *a, **k):
        urls.append(str(url))
        raise requests.ConnectionError("offline test")

    monkeypatch.setattr(requests.Session, "get", no_network)
    monkeypatch.setattr(runner, "Espn", NoEspn)
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", CheapClob)
    for _ in range(2):  # 连续两次 scan --offline
        res = runner.run_scan(cfg, days=4, offline_history=True, offline_odds=True)
    assert not any("the-odds-api" in u for u in urls)
    ref = res["reference"]
    assert ref["status"] == "missing" and ref["matches_missing"] == 1 and "离线" in ref["error"]
    sl = res["signal_list"]
    assert sl and all(s["ref_status"] == "missing" and s["flag"] is False for s in sl)
    assert {"match", "bet", "p_model", "price", "ev", "stake_usdc", "p_ref", "flag", "kickoff", "day_scale"} <= set(sl[0])
    html = open(res["report"], encoding="utf-8").read()
    assert "未对照" in html and "本次没有博彩参考" in html
    conn = runner.Engine(cfg).store.conn
    assert set(pd.read_sql("select ref_status from signals", conn)["ref_status"]) == {"missing"}
    last = json.loads((tmp_path / "last_scan.json").read_text(encoding="utf-8"))
    assert last["reference"]["status"] == "missing" and last["signal_list"][0]["ref_status"] == "missing"
    # 有未过期的缓存：照常对照（仍然不联网）
    _odds_cache(tmp_path, FakeGamma().main["markets"][0]["gameStartTime"].replace(" ", "T").replace("+00", "Z"))
    res = runner.run_scan(cfg, days=4, offline_history=True, offline_odds=True)
    assert not any("the-odds-api" in u for u in urls)
    assert res["reference"]["status"] == "cache" and res["reference"]["matches_missing"] == 0
    assert res["signal_list"] and all(s["ref_status"] == "ok" and s["p_ref"] is not None for s in res["signal_list"])
    assert "本次没有博彩参考" not in open(res["report"], encoding="utf-8").read()


class TwoMatchGamma(FakeGamma):
    """两场比赛（里昂–摩纳哥、朗斯–尼斯）；fail=True 时朗斯–尼斯的附属盘口返回 HTTP 500、法乙的赛事列表直接失败。"""

    fail = False

    def __init__(self, *a, **k):
        super().__init__()
        start = self.main["markets"][0]["gameStartTime"]
        day = start[:10]
        h, a = "RC Lens", "OGC Nice"
        self.second = {"slug": f"fl1-len-nic-{day}", "title": f"{h} vs. {a}", "markets": [
            _m(f"Will {h} win on {day}?", "moneyline", ("lh1", "lh2"), start=start,
               marketMetadata={"opticOddsSelectionLine": "home"}),
            _m(f"Will {h} vs. {a} end in a draw?", "moneyline", ("ld1", "ld2"), start=start,
               marketMetadata={"opticOddsSelectionLine": "draw"}),
            _m(f"Will {a} win on {day}?", "moneyline", ("la1", "la2"), start=start,
               marketMetadata={"opticOddsSelectionLine": "away"})]}

    def list_upcoming_main_events(self, tag_id=None, days=4, series_id=None, page_size=50, max_pages=20):
        if self.fail and str(tag_id) == "102871":  # 法乙
            raise requests.HTTPError("502 Server Error: Bad Gateway")
        return [self.main, self.second]

    def event_by_slug(self, slug):
        if slug.startswith("fl1-len-nic"):
            if self.fail and slug.endswith("-more-markets"):
                raise requests.HTTPError("500 Server Error: Internal Server Error")
            return None if slug.endswith("-more-markets") else self.second
        return super().event_by_slug(slug)


def _two_match_scan(tmp_path, monkeypatch, leagues=("F1",)):
    cfg = load_config(None)
    cfg["model"]["residual"]["required"] = False  # 测试里没有训练好的修正层，只用统计核心
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = list(leagues)
    monkeypatch.setattr(runner, "Espn", NoEspn)
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", TwoMatchGamma)
    monkeypatch.setattr(runner, "ClobPublic", CheapClob)
    return cfg


def test_one_bad_event_does_not_kill_scan(tmp_path, monkeypatch):
    cfg = _two_match_scan(tmp_path, monkeypatch, leagues=("F1", "F2"))
    monkeypatch.setattr(TwoMatchGamma, "fail", True)
    res = runner.run_scan(cfg, days=4, offline_history=True)
    assert res["matches"] == 1 and "Lyon vs Monaco" in open(res["report"], encoding="utf-8").read()
    gamma = res["errors"]["gamma"]
    assert len(gamma) == 2 and any("F2" in e for e in gamma) and any("fl1-len-nic" in e for e in gamma)
    last = json.loads((tmp_path / "last_scan.json").read_text(encoding="utf-8"))
    assert last["errors"]["gamma"] == gamma and last["matches"] == 1


def test_pricing_error_isolated_per_match(tmp_path, monkeypatch):
    cfg = _two_match_scan(tmp_path, monkeypatch)
    real = runner.price_outcomes

    def flaky(pred, m, *a, **k):
        if m.home == "Lens":
            raise KeyError("unknown contract kind")
        return real(pred, m, *a, **k)

    monkeypatch.setattr(runner, "price_outcomes", flaky)
    res = runner.run_scan(cfg, days=4, offline_history=True)
    assert res["matches"] == 1 and len(res["errors"]["pricing"]) == 1 and "Lens" in res["errors"]["pricing"][0]
    rows = pd.read_sql("select match_key from signals", runner.Engine(cfg).store.conn)
    assert len(rows) == 14 and rows["match_key"].str.contains("Lyon-Monaco").all()  # 另一场照常定价、入库
    monkeypatch.setattr(runner, "price_outcomes", real)
    ok = runner.run_scan(cfg, days=4, offline_history=True)
    assert ok["matches"] == 2 and ok["errors"] == {}


def test_last_scan_written_atomically(tmp_path, monkeypatch):
    p = tmp_path / "last_scan.json"
    runner.write_json_atomic(p, {"a": 1})
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1} and not (tmp_path / "last_scan.json.tmp").exists()

    class Bad:
        def __str__(self):
            raise RuntimeError("cannot serialize")

    with pytest.raises(RuntimeError):  # 序列化失败：旧文件不变
        runner.write_json_atomic(p, {"a": Bad()})
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}

    def disk_full(self, *a, **k):
        raise OSError("No space left on device")

    with monkeypatch.context() as mp:  # 写到一半出错：旧文件不变，也不留 .tmp
        mp.setattr(Path, "write_text", disk_full)
        with pytest.raises(OSError):
            runner.write_json_atomic(p, {"a": 2})
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1} and not (tmp_path / "last_scan.json.tmp").exists()
    replaced = []
    real_replace = os.replace
    monkeypatch.setattr(runner.os, "replace", lambda a, b: replaced.append((str(a), str(b))) or real_replace(a, b))
    cfg = _two_match_scan(tmp_path, monkeypatch)
    runner.run_scan(cfg, days=4, offline_history=True)
    assert (str(p) + ".tmp", str(p)) in replaced  # scan 先写 .tmp 再替换


def test_store_wal_and_batched_commit(tmp_path):
    from ligue_poly.betting.staking import Candidate
    from ligue_poly.store import Store

    st = Store(tmp_path / "db.sqlite")
    assert st.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    other = sqlite3.connect(tmp_path / "db.sqlite")
    st.save_signal("r1", Candidate("F1:2026-12-12:A-B", "x", "t", None, 0.5, 0.4, 0.41), commit=False)
    assert other.execute("select count(*) from signals").fetchone()[0] == 0  # 还没提交（WAL 下读不被写挡住）
    st.commit()
    assert other.execute("select count(*) from signals").fetchone()[0] == 1
    Store(tmp_path / "db.sqlite")  # 再打开一次：迁移幂等


class FakeAF:
    """模拟 API-Football 免费档返回结构（字段名与官方文档一致）。"""

    reserve = 5

    def __init__(self, *a, **k):
        self.kick = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)

    def remaining(self):
        return 80

    def fixtures(self, league_id, season, date_from, date_to, tz="Europe/Paris"):
        return [{"fixture": {"id": 555, "date": self.kick.isoformat(), "status": {"short": "NS"}, "referee": "X"},
                 "teams": {"home": {"id": 80, "name": "Lyon"}, "away": {"id": 91, "name": "Monaco"}},
                 "goals": {"home": None, "away": None}}]

    def injuries(self, league_id, season, date):
        return [{"player": {"id": 8001, "name": "Lyon Star", "type": "Missing Fixture", "reason": "Suspended"},
                 "team": {"id": 80, "name": "Lyon"}, "fixture": {"id": 555}}]

    def team_players(self, team_id, season, max_pages=4):
        name = "Lyon" if team_id == 80 else "Monaco"
        rows = []
        for k, (pos, mins, g, a) in enumerate([("Goalkeeper", 1350, 0, 0), ("Defender", 1300, 1, 1),
                                               ("Defender", 1250, 0, 2), ("Defender", 1200, 1, 0),
                                               ("Defender", 1100, 0, 1), ("Midfielder", 1250, 2, 3),
                                               ("Midfielder", 1200, 1, 2), ("Midfielder", 900, 1, 1),
                                               ("Attacker", 1300, 9, 3), ("Attacker", 1150, 4, 4),
                                               ("Attacker", 1000, 3, 2), ("Attacker", 300, 1, 0),
                                               ("Goalkeeper", 90, 0, 0), ("Defender", 250, 0, 0),
                                               ("Midfielder", 300, 0, 1)]):
            pid = (8000 if team_id == 80 else 9100) + (1 if k == 8 else 100 + k)
            rows.append({"player": {"id": pid, "name": f"{name} P{k}"}, "statistics": [{
                "team": {"id": team_id, "name": name}, "league": {"id": 61},
                "games": {"appearences": max(1, mins // 85), "minutes": mins, "position": pos, "rating": "6.9"},
                "shots": {"on": g * 2}, "goals": {"total": g, "assists": a}, "passes": {"key": a * 3},
                "cards": {"yellow": 4 if k == 1 else 1, "red": 0, "yellowred": 0}}]})
        return rows

    def recent_league_fixtures(self, league_id, season, last=20):
        return [{"fixture": {"id": 444, "status": {"short": "FT"}}}]

    def fixtures_by_ids(self, ids):
        return [{"fixture": {"id": 444, "date": (self.kick - timedelta(days=5)).isoformat()},
                 "players": [{"team": {"name": "Monaco"}, "players": [
                     {"player": {"id": 9109, "name": "Monaco P9"},
                      "statistics": [{"games": {"minutes": 90, "rating": "8.1"}, "goals": {"total": 2, "assists": 1},
                                      "shots": {"on": 4}, "passes": {"key": 3}}]}]}]}]

    def fixtures_on_date(self, date):
        # 摩纳哥 3 天前踢过欧战 → 应触发"休息不足"
        if date == str((self.kick - timedelta(days=3)).date()):
            return [{"fixture": {"id": 777, "date": (self.kick - timedelta(days=3)).isoformat(),
                                 "status": {"short": "FT"}},
                     "teams": {"home": {"id": 91, "name": "Monaco"}, "away": {"id": 5000, "name": "Some Club"}}}]
        return []

    def lineups(self, fixture_id):
        return []


def test_scan_with_api_football(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["api_football"]["key"] = "fake"
    cfg["api_football"]["enabled"] = True
    cfg["player_data"]["source"] = "api_football"
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", FakeClob)
    monkeypatch.setattr(runner, "ApiFootball", FakeAF)
    res = runner.run_scan(cfg, days=4, offline_history=True)
    html = open(res["report"], encoding="utf-8").read()
    assert "Lyon P8(出场 0.0" in html  # API 伤停里的停赛球员进入阵容修正
    assert "Monaco 休息 3.0 天" in html
    pred = pd.read_sql("select payload from predictions where variant='full'", runner.Engine(cfg).store.conn)
    payload = json.loads(pred.iloc[0]["payload"])
    assert payload["details"]["lineup"]["home"]["d_att"] < 0


# ---------------- ESPN（默认的球员层数据源）----------------
def _ath(pid, name, pos, starter=True, sub_in=False, sub_out=False, goals=0, assists=0, son=0, yellow=0, red=0):
    st = {"appearances": 1.0, "totalGoals": goals, "goalAssists": assists, "shotsOnTarget": son,
          "totalShots": son * 2, "yellowCards": yellow, "redCards": red}
    abbr = {"Goalkeeper": "G", "Center Defender": "CD", "Center Midfielder": "CM", "Forward": "F"}[pos]
    return {"starter": starter, "subbedIn": sub_in, "subbedOut": sub_out,
            "position": {"name": pos if starter else "Substitute", "abbreviation": abbr if starter else "SUB"},
            "athlete": {"id": str(pid), "displayName": name},
            "stats": [{"name": k, "value": float(v)} for k, v in st.items()]}


POS11 = ["Goalkeeper"] + ["Center Defender"] * 4 + ["Center Midfielder"] * 3 + ["Forward"] * 3


def _roster(team, tid, base, absent=(), red=None, goals=None):
    goals = goals or {}
    ro = []
    for k, pos in enumerate(POS11):
        pid = base + k
        if pid in absent:
            pid = base + 20 + k  # 替补顶上
        ro.append(_ath(pid, f"{team} P{pid - base}", pos, goals=goals.get(pid, 0), son=goals.get(pid, 0) * 2,
                       red=1 if pid == red else 0))
    ro.append(_ath(base + 11, f"{team} P11", "Forward", starter=False, sub_in=True))
    return {"team": {"id": tid, "displayName": team}, "formation": "4-3-3", "roster": ro}


class FakeEspn:
    """与 ESPN site API 同结构的假数据：里昂上一场有人吃红牌、一名主力上一场不在大名单；摩纳哥 3 天前踢了欧冠。"""

    def __init__(self, *a, **k):
        self.calls = 0
        self.kick = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0, second=0)
        self.d1 = (self.kick - timedelta(days=12)).replace(hour=19, minute=0)
        self.d2 = (self.kick - timedelta(days=6)).replace(hour=19, minute=0)
        self.ucl = self.kick - timedelta(days=3)
        self.events = {  # event_id -> (日期, 主队, 主队 id, 客队, 客队 id, 比分, 赛事)
            "1": (self.d1, "Lyon", "167", "Nice", "2502", (2, 1), "fra.1"),
            "2": (self.d2, "Marseille", "176", "Lyon", "167", (1, 1), "fra.1"),
            "3": (self.d1, "Monaco", "174", "Lens", "175", (0, 0), "fra.1"),
            "4": (self.d2, "Paris SG", "160", "Monaco", "174", (2, 2), "fra.1"),
            "9": (self.kick, "Lyon", "167", "Monaco", "174", None, "fra.1"),
            "50": (self.ucl, "Monaco", "174", "Some Club", "9999", (1, 0), "uefa.champions"),
        }

    def _event(self, eid):
        when, h, hid, a, aid, score, _ = self.events[eid]
        done = score is not None
        comp = {"competitors": [
            {"homeAway": "home", "team": {"id": hid, "displayName": h}, "score": str(score[0]) if done else "0"},
            {"homeAway": "away", "team": {"id": aid, "displayName": a}, "score": str(score[1]) if done else "0"}]}
        return {"id": eid, "date": when.strftime("%Y-%m-%dT%H:%MZ"), "competitions": [comp],
                "status": {"type": {"completed": done, "state": "post" if done else "pre",
                                    "name": "STATUS_FULL_TIME" if done else "STATUS_SCHEDULED"}}}

    def scoreboard(self, slug, day=None):
        self.calls += 1
        if day is None:
            days = sorted({v[0].date() for v in self.events.values() if v[6] == slug})
            return {"leagues": [{"calendar": [d.strftime("%Y-%m-%dT07:00Z") for d in days]}], "events": []}
        return {"events": [self._event(e) for e, v in self.events.items() if v[6] == slug and v[0].date() == day]}

    def calendar(self, slug, season_day=None):
        from ligue_poly.data.espn import Espn
        return Espn.calendar(self, slug, season_day)

    def summary(self, slug, event_id, final=False):
        self.calls += 1
        lyon = {"1": _roster("Lyon", "167", 1000, goals={1008: 2}),
                "2": _roster("Lyon", "167", 1000, absent={1005}, red=1006)}
        monaco = {"3": _roster("Monaco", "174", 2000), "4": _roster("Monaco", "174", 2000, goals={2008: 1})}
        other = {"1": _roster("Nice", "2502", 3000), "2": _roster("Marseille", "176", 4000),
                 "3": _roster("Lens", "175", 5000), "4": _roster("Paris SG", "160", 6000)}
        if event_id == "9":
            return {"rosters": [{"team": {"id": "167", "displayName": "Lyon"}, "roster": []},
                                {"team": {"id": "174", "displayName": "Monaco"}, "roster": []}]}
        ro = [r for r in (lyon.get(event_id), monaco.get(event_id), other.get(event_id)) if r]
        key = [{"type": {"text": "Substitution", "type": "substitution"}, "clock": {"value": 3900.0},
                "participants": [{"athlete": {"id": str(ro[0]["roster"][-1]["athlete"]["id"])}},
                                 {"athlete": {"id": str(ro[0]["roster"][10]["athlete"]["id"])}}]}]
        return {"header": {"id": event_id}, "rosters": ro, "keyEvents": key}


def test_scan_with_espn_player_layer(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", FakeClob)
    monkeypatch.setattr(runner, "Espn", FakeEspn)
    res = runner.run_scan(cfg, days=4, offline_history=True)
    lay = res["player_layer"]["F1"]
    assert lay["teams"] >= 2 and lay["availability_flags"] >= 2
    html = open(res["report"], encoding="utf-8").read()
    assert "Lyon P6(出场 0.0" in html and "红牌" in html  # 上一场红牌 → 自动停赛
    assert "Lyon P5(出场" in html and "不在大名单" in html  # 主力上一场缺席 → 缺阵信号
    assert "Monaco 休息 3.0 天" in html  # 欧冠赛程算进休息天数
    names = pd.read_csv(next((tmp_path / "cache" / "squads").glob("espn_Lyon_*.csv")))
    assert {"player_id", "name", "presence"} <= set(names.columns)


class FakeLLM:
    """返回固定 AI 研判的假大模型（结构与真实输出一致）。"""

    def __init__(self):
        self.calls = 0
        self.tokens_in = self.tokens_out = 0

    def chat_json(self, system, user):
        self.calls += 1
        self.tokens_out += 100
        assert "Ligue 1" in user and "Lyon" in user  # 上下文里有比赛信息
        return {"home": {"goals_for_pct": 3, "goals_against_pct": 1, "rotation_risk": 0.1, "motivation": 0.5,
                         "confidence": 0.6, "key_points_zh": ["争欧战资格，战意强"]},
                "away": {"goals_for_pct": -2, "goals_against_pct": 2, "rotation_risk": 0.6, "motivation": 0.0,
                         "confidence": 0.7, "key_points_zh": ["三天后踢欧冠，可能轮换"]},
                "summary_zh": "摩纳哥三天后有欧冠，轮换风险高。"}


def test_scan_runs_ai_assessment_and_caches(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["llm"]["api_key"] = "fake"
    hist = _history()
    fake = FakeLLM()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", FakeClob)
    monkeypatch.setattr(runner, "Espn", FakeEspn)
    monkeypatch.setattr(runner, "make_llm", lambda cfg: fake)
    res = runner.run_scan(cfg, days=4, offline_history=True)
    assert res["ai_assess"]["assessed"] == 1 and fake.calls == 1
    html = open(res["report"], encoding="utf-8").read()
    assert "AI 研判" in html and "轮换风险" in html and "可能轮换" in html
    conn = runner.Engine(cfg).store.conn
    variants = set(pd.read_sql("select variant from predictions", conn)["variant"])
    assert variants == {"full", "stat_only", "no_ai", "no_news"}
    full = json.loads(pd.read_sql("select payload from predictions where variant='full'", conn).iloc[0, 0])
    assert full["details"]["ai"]["away"]["rotation_risk"] == 0.6
    assert full["details"]["rotation"]["away"] < 1.0  # 客队轮换风险进入阵容强度
    ctx = json.loads(pd.read_sql("select context from assessments", conn).iloc[0, 0])
    assert ctx["teams"]["away"]["rest_days"] == 3.0  # ESPN 欧冠赛程进入上下文
    res2 = runner.run_scan(cfg, days=4, offline_history=True)  # 输入没变：直接用缓存
    assert res2["ai_assess"]["cached"] == 1 and res2["ai_assess"]["assessed"] == 0 and fake.calls == 1
