"""新闻采集与“首发公布后覆盖”逻辑的离线测试。"""
import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np

from lpoly.config import DEFAULTS
from lpoly.demo import simulate
from lpoly.news.sources import NewsCollector
from lpoly.pipeline import Pipeline
from lpoly.teams import TeamRegistry
from tests.test_parsers import FakeHttp, Resp
from tests.test_pipeline_offline import make_cfg

UTC = timezone.utc


def test_news_collector_rss_and_google(tmp_path):
    now = datetime.now(UTC)
    pub = (now - timedelta(hours=6)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    old = (now - timedelta(days=9)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss = f"""<rss><channel>
      <item><title>Isco, baja para el derbi</title><link>https://www.marca.com/betis/isco.html</link>
        <description>El Real Betis no podrá contar con Isco.</description><pubDate>{pub}</pubDate></item>
      <item><title>El Betis presenta su nueva camiseta</title><link>https://www.marca.com/betis/camiseta.html</link>
        <description>Real Betis y la moda.</description><pubDate>{pub}</pubDate></item>
      <item><title>Lesión antigua del Betis</title><link>https://www.marca.com/betis/old.html</link>
        <description>Real Betis baja</description><pubDate>{old}</pubDate></item>
    </channel></rss>""".encode()
    gnews = f"""<rss><channel><item><title>El Sevilla, con dudas en defensa - AS</title>
      <link>https://news.google.com/rss/articles/abc</link><description>Sevilla duda</description>
      <pubDate>{pub}</pubDate><source url="https://as.com">AS</source></item></channel></rss>""".encode()
    cfg = copy.deepcopy(DEFAULTS["news"])
    # 2026-12-14 起 google_news 默认关闭（P1-8）；这里测采集逻辑本身，显式打开。
    # 2026-12-15 起默认的 blocked_domains 有 marca.com / as.com：样例用的是它们的地址，这里只留 JornadaPerfecta
    cfg.update(rss_feeds=["https://feed.test/rss"], gdelt=False, fetch_full_text=False, google_news=True,
               blocked_domains=["jornadaperfecta.com"])
    http = FakeHttp([("feed.test", Resp(content=rss)), ("news.google.com", Resp(content=gnews))])
    out = NewsCollector(http, TeamRegistry(), cfg).collect(["Real Betis", "Sevilla"])
    assert [a.title for a in out["Real Betis"]] == ["Isco, baja para el derbi"]   # 无关、过期的被过滤
    assert out["Sevilla"][0].title == "El Sevilla, con dudas en defensa" and out["Sevilla"][0].domain == "as.com"


def test_confirmed_lineup_overrides_news(tmp_path):
    cfg = make_cfg(tmp_path)
    pl = Pipeline(cfg)
    pl._results, _, _ = simulate(np.random.default_rng(5))
    ko = datetime.now(UTC) + timedelta(minutes=45)
    sb = {"events": [{"id": "9002", "date": ko.strftime("%Y-%m-%dT%H:%MZ"),
                      "status": {"type": {"completed": False, "state": "pre"}},
                      "competitions": [{"competitors": [
                          {"homeAway": "home", "team": {"displayName": "Real Betis"}, "score": "0"},
                          {"homeAway": "away", "team": {"displayName": "Sevilla"}, "score": "0"}]}]}]}
    starters = ["Rui Silva", "Bellerín", "Natan", "Bartra", "Perraud", "Johnny", "Fornals", "Lo Celso", "Abde",
                "Bakambu", "Antony"]   # 没有 Isco，但有新闻说“出战成疑”的 Fornals
    summ = {"rosters": [{"homeAway": "home", "team": {"displayName": "Real Betis"},
                         "roster": [{"starter": True, "athlete": {"displayName": n}} for n in starters]}]}
    players = {"dates": [], "players": [
        {"player_name": n, "games": "14", "time": t, "npxG": "1", "xA": "1", "position": pos, "team_title": "Real Betis"}
        for n, t, pos in [("Isco", "1100", "M"), ("Fornals", "1000", "M"), ("Bakambu", "900", "F"), ("Rui Silva", "1260", "GK")]]}
    fake = FakeHttp([("scoreboard", Resp(sb)), ("summary", Resp(summ)), ("getLeagueData", Resp(players))])
    for comp in (pl.fd, pl.us, pl.espn, pl.gamma, pl.clob, pl.rfef, pl.odds):
        comp.http = fake
    fx = pl.fixtures(days=2)
    models = pl.fit(fixtures=fx)
    pl.store.insert("facts", {"team": "Real Betis", "player": "Fornals", "status": "doubtful", "role": "starter",
                              "confidence": 0.8, "verified": 1, "tier": 0.8,
                              "published": (datetime.now(UTC) - timedelta(hours=5)).isoformat(), "evidence": "x"})
    p = pl.predict(fx, models)[0]
    miss = {m["player"]: m for m in p["home_missing"]}
    assert "Fornals" not in miss                       # 首发里有他 → 新闻里的“成疑”被覆盖
    assert miss["Isco"]["source"] == "lineup" and miss["Isco"]["p_out"] == DEFAULTS["adjustments"]["status_p_out"]["benched"]
    assert p["lh"] < p["lh_base"]
