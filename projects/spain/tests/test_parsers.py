import pytest
"""用固定的样例响应测试各数据源的解析逻辑（不联网）。"""
import codecs
import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from lpoly.data.espn import ESPN
from lpoly.data.football_data import FootballData
from lpoly.data.odds_api import OddsAPI
from lpoly.data.understat import Understat, _decode_js_json, attach_xg
from lpoly.poly.clob import Clob
from lpoly.poly.gamma import Gamma
from lpoly.teams import TeamRegistry

REG = TeamRegistry()


class Resp:
    def __init__(self, data=None, content=None, status=200, headers=None):
        self._data = data
        self.content = content if content is not None else json.dumps(data).encode()
        self.status_code = status
        self.headers = headers or {}
        self.text = self.content.decode("utf-8", "replace")

    def json(self):
        return self._data if self._data is not None else json.loads(self.content)


class FakeHttp:
    def __init__(self, routes):
        self.routes = routes   # [(子串, 响应)]
        self.calls = []

    def set_min_interval(self, *a):
        pass

    def forget(self, url, params=None):
        self.forgotten = getattr(self, "forgotten", []) + [url]

    def _match(self, url, params):
        self.calls.append((url, params))
        full = url + "?" + json.dumps(params or {}, sort_keys=True)
        for key, resp in self.routes:
            if key in full:
                return resp(params) if callable(resp) else resp
        return Resp(status=404, content=b"")

    def get(self, url, params=None, headers=None, ttl=None, allow_status=()):
        return self._match(url, params)

    def get_json(self, url, params=None, headers=None, ttl=None):
        from lpoly.util.http import HttpError
        r = self._match(url, params)
        if r.status_code != 200:
            raise HttpError(url)
        try:                                   # 和真实 Http 一样：不是 JSON 也算失败
            return r.json()
        except ValueError as e:
            raise HttpError(url) from e

    def post_json(self, url, payload, headers=None):
        return self._match(url, {"payload": payload}).json()


FD_CSV = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,HY,AY,HR,AR,B365H,B365D,B365A,PSH,PSD,PSA,P>2.5,P<2.5,AHh,PAHH,PAHA,PSCH,PSCD,PSCA,PC>2.5,PC<2.5
SP1,15/08/2026,20:00,Alaves,Getafe,1,0,H,10,8,4,2,2,3,0,1,2.4,3.0,3.4,2.45,3.05,3.5,2.7,1.5,-0.25,1.95,1.95,2.5,3.0,3.4,2.75,1.48
SP1,16/08/2026,18:30,Ath Madrid,Sociedad,2,2,D,15,9,6,3,1,2,0,0,1.6,4.0,5.5,1.62,4.1,5.6,1.8,2.1,-0.75,1.9,2.0,1.6,4.2,5.7,1.85,2.05
"""


def test_football_data_standardize():
    fd = FootballData(FakeHttp([("SP1.csv", Resp(content=FD_CSV.encode()))]), REG)
    df = fd.load_season("SP1", 2026, current=True)
    assert list(df["home"]) == ["Alaves", "Atletico Madrid"]
    assert df["date"].iloc[0] == pd.Timestamp("2026-08-15")
    assert df["odds_h"].iloc[0] == 2.5 and df["odds_h_open"].iloc[0] == 2.45      # 收盘优先、开盘单列
    assert df["odds_o25"].iloc[1] == 1.85 and df["a_red"].iloc[0] == 1


def test_understat_api_and_legacy_page():
    api = {"dates": [{"id": "29001", "isResult": True, "h": {"title": "Real Betis"}, "a": {"title": "Sevilla"},
                      "goals": {"h": "2", "a": "1"}, "xG": {"h": "1.85", "a": "0.92"}, "datetime": "2026-09-20 19:00:00"}],
           "teams": {}, "players": [{"player_name": "Isco", "games": "10", "time": "800", "npxG": "2.5", "xA": "1.8",
                                     "position": "M S", "team_title": "Real Betis", "yellow_cards": "4"}]}
    us = Understat(FakeHttp([("getLeagueData", Resp(api))]), REG)
    m = us.matches(2026)
    assert m.iloc[0]["home"] == "Real Betis" and m.iloc[0]["hxg"] == 1.85
    assert us.players(2026).iloc[0]["team"] == "Real Betis"
    # 旧版页面：JSON 以 \\x 转义写在脚本里
    raw = json.dumps(api["dates"])
    esc = "".join(f"\\x{b:02X}" if chr(b) in "[]{}\"'" else chr(b) for b in raw.encode("utf-8"))
    assert _decode_js_json(esc) == api["dates"]
    html = f"<script>var datesData = JSON.parse('{esc}');</script>".encode()
    us2 = Understat(FakeHttp([("/league/La_liga/2026", Resp(content=html))]), REG)
    assert us2.matches(2026).iloc[0]["away"] == "Sevilla"
    res = pd.DataFrame({"div": ["SP1"], "date": [pd.Timestamp("2026-09-20")], "home": ["Real Betis"], "away": ["Sevilla"],
                        "hg": [2], "ag": [1]})
    assert attach_xg(res, m).iloc[0]["axg"] == 0.92


def test_espn_scoreboard_and_lineups():
    sb = {"events": [{"id": "701", "date": "2026-12-13T20:00Z", "status": {"type": {"completed": False, "state": "pre"}},
                      "competitions": [{"competitors": [
                          {"homeAway": "home", "team": {"displayName": "Real Betis"}, "score": "0"},
                          {"homeAway": "away", "team": {"displayName": "Sevilla"}, "score": "0"}]}]}]}
    summ = {"rosters": [{"homeAway": "home", "team": {"displayName": "Real Betis"}, "roster": [
        {"starter": True, "athlete": {"displayName": "Isco", "id": "1"}, "position": {"abbreviation": "M"}}]}],
        "keyEvents": [{"type": {"text": "Red Card"}, "clock": {"displayValue": "67'"}, "team": {"displayName": "Sevilla"},
                       "participants": [{"athlete": {"displayName": "Pepe"}}]}],
        "gameInfo": {"officials": [{"displayName": "J. Sánchez", "position": {"name": "Referee"}}]}}
    e = ESPN(FakeHttp([("scoreboard", Resp(sb)), ("summary", Resp(summ))]), REG)
    df = e.events_df("esp.1", datetime(2026, 12, 12).date(), datetime(2026, 12, 14).date())
    assert df.iloc[0]["home"] == "Real Betis" and not df.iloc[0]["completed"]
    assert e.lineups("esp.1", "701").iloc[0]["starter"]
    cards = e.card_events("esp.1", "701")
    assert cards.iloc[0]["card"] == "red" and cards.iloc[0]["minute"] == 67
    assert e.referee("esp.1", "701") == "J. Sánchez"


def test_odds_api_consensus():
    ev = [{"home_team": "Real Betis", "away_team": "Sevilla", "commence_time": "2026-12-13T20:00:00Z",
           "bookmakers": [{"key": "pinnacle", "markets": [
               {"key": "h2h", "outcomes": [{"name": "Real Betis", "price": 2.1}, {"name": "Sevilla", "price": 3.6},
                                           {"name": "Draw", "price": 3.4}]},
               {"key": "totals", "outcomes": [{"name": "Over", "price": 2.05, "point": 2.5},
                                              {"name": "Under", "price": 1.82, "point": 2.5}]}]}]}]
    c = OddsAPI(FakeHttp([]), REG, "k").consensus(ev)
    r = c.iloc[0]
    assert abs(r["p_home"] + r["p_draw"] + r["p_away"] - 1) < 1e-9 and r["p_home"] > r["p_away"]
    assert r["total_line"] == 2.5 and 0.4 < r["p_over"] < 0.5


def test_gamma_discovery_and_clob_books():
    ko = (datetime.now(timezone.utc) + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S+00")
    mkt = lambda q, t, outs, line=None: {"id": q, "question": q, "sportsMarketType": t, "line": line, "gameId": "555",
                                         "gameStartTime": ko, "outcomes": json.dumps(outs),
                                         "clobTokenIds": json.dumps([q + "-a", q + "-b"]), "active": True}
    main_ev = {"slug": "lal-bet-sev-x", "title": "Real Betis Balompié vs. Sevilla FC",
               "markets": [mkt("Will Real Betis Balompié win?", "moneyline", ["Yes", "No"])]}
    more_ev = {"slug": "lal-bet-sev-x-more-markets", "title": "Real Betis vs Sevilla - More Markets",
               "markets": [mkt("Real Betis Team Total: O/U 1.5", "soccer_home_team_totals", ["Over", "Under"], 1.5)]}
    other = {"slug": "lal-winner-2027", "title": "LaLiga winner", "markets": []}
    routes = [("/sports", Resp([{"sport": "lal", "tags": "1,100350", "series": "10193"},
                                {"sport": "epl", "tags": "1,82", "series": "10188"}])),
              ('"series_id": 10193', Resp({"events": [main_ev, other], "next_cursor": None})),
              ('"game_id": 555', Resp({"events": [main_ev, more_ev]}))]
    g = Gamma(FakeHttp(routes), REG).games("SP1", "lal")
    assert len(g) == 1 and g[0].home == "Real Betis" and g[0].away == "Sevilla"
    assert len(g[0].markets) == 2           # 主事件 + 附属事件
    books = Clob(FakeHttp([("/books", Resp([{"asset_id": "x", "asks": [{"price": "0.55", "size": "10"},
                                                                         {"price": "0.52", "size": "5"}],
                                             "bids": [{"price": "0.48", "size": "7"}], "tick_size": "0.01"}]))])).books(["x"])
    assert books["x"]["asks"][0] == (0.52, 5.0) and books["x"]["bids"][0] == (0.48, 7.0)


def test_espn_scoreboard_uses_month_queries():
    """ESPN 不再接受 YYYYMMDD-YYYYMMDD 区间：按月取、本地过滤；某月失败时逐日查询。"""
    from datetime import date
    from lpoly.data.espn import ESPN

    def ev(i, d, home, away):
        return {"id": str(i), "date": d, "status": {"type": {"completed": False, "state": "pre"}},
                "competitions": [{"competitors": [{"homeAway": "home", "team": {"displayName": home}, "score": "0"},
                                                  {"homeAway": "away", "team": {"displayName": away}, "score": "0"}]}]}

    def board(params):
        d = params.get("dates", "")
        if "-" in d:
            return Resp(status=400, content=b"{}")
        if d == "202612":
            return Resp({"events": [ev(1, "2026-12-20T20:00Z", "Real Betis", "Sevilla FC"),
                                    ev(2, "2026-12-30T20:00Z", "Getafe CF", "Girona FC")]})
        if d == "202701":
            return Resp(status=500, content=b"")          # 整月失败 → 逐日
        if d == "20270102":
            return Resp({"events": [ev(3, "2027-01-02T18:00Z", "Valencia CF", "Villarreal CF")]})
        return Resp({"events": []})

    http = FakeHttp([("scoreboard", board)])
    df = ESPN(http, REG).events_df("esp.1", date(2026, 12, 28), date(2027, 1, 3))
    assert list(df["event_id"]) == ["2", "3"]                     # 12-20 的比赛在区间外，被过滤
    assert not any("-" in (p or {}).get("dates", "") for _, p in http.calls)


def test_non_json_200_is_not_cached(tmp_path, monkeypatch):
    """返回 200 但内容不是 JSON（验证页、改版页）时不能写进永久缓存。"""
    from lpoly.util.http import Http, HttpError

    class R:
        status_code, content, url = 200, b"<html>please wait</html>", "https://x.test/api"

        def json(self):
            raise ValueError("not json")

    h = Http(tmp_path / "cache")
    monkeypatch.setattr(h.s, "get", lambda *a, **k: R())
    with pytest.raises(HttpError):
        h.get_json("https://x.test/api", ttl=-1)
    assert not list((tmp_path / "cache").glob("*.bin"))


def test_understat_gives_up_after_two_failures():
    from lpoly.data.understat import Understat
    from lpoly.util.http import HttpError

    http = FakeHttp([("understat.com", Resp(content=b"<html>no data here</html>"))])
    us = Understat(http, REG)
    for season in (2025, 2024):
        with pytest.raises(HttpError):
            us.league_data(season)
    n = len(http.calls)
    with pytest.raises(HttpError):
        us.league_data(2023)
    assert us.down and len(http.calls) == n                  # 第三次不再发请求
    assert http.forgotten                                     # 坏页面没有留在缓存里


def test_news_source_breaker():
    """GDELT 连续两次失败后本次运行不再请求（省掉限流重试的等待）。"""
    from lpoly.news.sources import NewsCollector
    http = FakeHttp([("gdeltproject", Resp(status=429, content=b""))])
    nc = NewsCollector(http, REG, {"source_tiers": {"official": 1, "major": 0.8, "other": 0.5}})
    for team in ("Real Betis", "Sevilla", "Getafe", "Girona"):
        assert nc.gdelt(team, 72) == []
    assert "GDELT" in nc.down and sum("gdeltproject" in u for u, _ in http.calls) == 2
