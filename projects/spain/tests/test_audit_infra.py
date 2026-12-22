"""2026-12-14 审核修复：日志脱敏（P1-7）、robots.txt（P1-8）、时间列和 cancel（P1-9）、新闻预筛和分批（P3-1）、
--days / --hours（P3-2）、并发（P3-3）、原子写和缓存清理（P3-4）。全部离线。"""
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lpoly.news.extract import Extractor, prefilter_keep, squad_tokens
from lpoly.news.sources import Article, NewsCollector
from lpoly.pipeline import Pipeline
from lpoly.storage import Store, now_iso
from lpoly.teams import TeamRegistry
from lpoly.util.http import Http, _redact, cache_prune
from lpoly.util.io import atomic_write_bytes
from lpoly.util.robots import RobotsGate
from tests.test_parsers import FakeHttp, Resp
from tests.test_pipeline_offline import make_cfg

UTC = timezone.utc
ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- P1-7
class _R:
    def __init__(self, url, status=401):
        self.url, self.status_code, self.content, self.text, self.headers = url, status, b"", "", {}


def test_http_warning_redacts_api_key(tmp_path, caplog):
    h = Http(tmp_path)
    secret = "SECRETKEY123456789"
    h.s.get = lambda url, params=None, headers=None, timeout=None: _R(
        url + "?apiKey=" + secret + "&markets=h2h%2Ctotals", 401)
    with caplog.at_level(logging.WARNING):
        r = h.get("https://api.the-odds-api.com/v4/sports/x/odds", params={"apiKey": secret}, ttl=60)
    assert r.status_code == 401
    assert secret not in caplog.text and "apiKey=***" in caplog.text
    assert secret not in _redact(f"https://x.test/a?token={secret}&b=1")


# ---------------------------------------------------------------- P1-8
ROBOTS_MD = b"""User-agent: *
Disallow: /buscador/
Allow: /

User-agent: GPTBot
Disallow: /

User-agent: ClaudeBot
Disallow: /
"""
ROBOTS_GN = b"""User-agent: *
Disallow: /
Allow: /topics/
"""


def _robots_http():
    return FakeHttp([("www.mundodeportivo.com/robots.txt", Resp(content=ROBOTS_MD)),
                     ("news.google.com/robots.txt", Resp(content=ROBOTS_GN)),
                     ("feeds.as.com/robots.txt", Resp(status=403, content=b"")),
                     ("nada.test/robots.txt", Resp(status=404, content=b""))])


def test_robots_gate_wildcard_and_ai_policy():
    g = RobotsGate(_robots_http(), "lpoly", "wildcard")
    assert g.allowed("https://www.mundodeportivo.com/rss/futbol")
    assert not g.allowed("https://www.mundodeportivo.com/buscador/x")
    assert not g.allowed("https://news.google.com/rss/search?q=x")
    assert g.allowed("https://feeds.as.com/mrss-s/pages/as/")          # robots.txt 返回 403：按 RFC 9309 视为允许
    assert g.allowed("https://nada.test/a")                            # 没有 robots.txt
    ai = RobotsGate(_robots_http(), "lpoly", "treat_as_ai")
    assert not ai.allowed("https://www.mundodeportivo.com/rss/futbol")  # 点名禁止 GPTBot / ClaudeBot
    assert g.summary() == {"mundodeportivo.com": 1, "news.google.com": 1}
    with pytest.raises(ValueError):
        RobotsGate(_robots_http(), "lpoly", "whatever")


def test_robots_unreachable_without_cache_disallows():
    class Boom:
        def get(self, *a, **k):
            from lpoly.util.http import HttpError
            raise HttpError("down")

        def _cache_path(self, key, ext):
            return Path("/nonexistent/x.bin")

        def _read_cache(self, p, ttl):
            return None
    assert not RobotsGate(Boom(), "lpoly", "wildcard").allowed("https://x.test/a")


def _collector(cfg_patch=None, extra_routes=()):
    from lpoly.config import DEFAULTS
    import copy
    now = datetime.now(UTC)
    pub = (now - timedelta(hours=3)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss = f"""<rss><channel>
      <item><title>Isco, baja para el derbi</title><link>https://www.marca.com/betis/isco.html</link>
        <description>El Real Betis no podrá contar con Isco.</description><pubDate>{pub}</pubDate></item>
      <item><title>Once probable del Betis: Isco duda</title><link>https://www.jornadaperfecta.com/betis/once.html</link>
        <description>Real Betis lesión</description><pubDate>{pub}</pubDate></item>
    </channel></rss>""".encode()
    gnews = f"""<rss><channel><item><title>El Betis, con bajas - JornadaPerfecta</title>
      <link>https://news.google.com/rss/articles/abc</link><description>Real Betis baja</description>
      <pubDate>{pub}</pubDate><source url="https://www.jornadaperfecta.com">JP</source></item></channel></rss>""".encode()
    cfg = copy.deepcopy(DEFAULTS["news"])
    # 2026-12-15 起默认的 blocked_domains 也有 marca.com：这里只测“不管从哪个渠道进来都丢掉”的机制，所以固定成只挡 JornadaPerfecta
    cfg.update(rss_feeds=["https://feed.test/rss"], gdelt=False, fetch_full_text=False, google_news=True,
               blocked_domains=["jornadaperfecta.com"])
    if cfg_patch:
        cfg_patch(cfg)
    http = FakeHttp([("feed.test/rss", Resp(content=rss)), ("news.google.com/rss/search", Resp(content=gnews)),
                     *extra_routes])
    return NewsCollector(http, TeamRegistry(), cfg), http


def test_blocked_domain_dropped_from_any_channel():
    nc, _ = _collector()
    out = nc.collect(["Real Betis"])
    titles = [a.title for a in out["Real Betis"]]
    assert titles == ["Isco, baja para el derbi"] and nc.n_blocked == 2       # RSS 里的和 Google News 进来的都丢掉


def test_blocked_domain_facts_excluded_from_aggregation(tmp_path):
    from lpoly.news.aggregate import player_availability
    st = Store(tmp_path / "t.sqlite")
    now = datetime.now(UTC)
    for aid, dom in (("a1", "marca.com"), ("a2", "jornadaperfecta.com")):
        st.insert("articles", {"id": aid, "domain": dom, "published": now_iso()})
        st.insert("facts", {"article_id": aid, "team": "Real Betis", "player": "Isco" if aid == "a1" else "Fornals",
                            "status": "out", "verified": 1, "tier": 0.8, "confidence": 0.9,
                            "published": (now - timedelta(hours=2)).isoformat()})
    rows = player_availability(st, "Real Betis", now, {"out": 0.95}, raw=True, blocked_domains=["jornadaperfecta.com"])
    assert [r["player"] for r in rows] == ["Isco"]
    assert len(st.query("SELECT * FROM facts")) == 2                           # 已入库的不删


def test_google_news_skipped_when_disallowed():
    nc, http = _collector(extra_routes=(("news.google.com/robots.txt", Resp(content=ROBOTS_GN)),))
    nc.http.robots = RobotsGate(nc.http, "lpoly", "wildcard")
    nc.collect(["Real Betis"])
    assert not any("rss/search" in u for u, _ in http.calls)
    assert "Google News" in nc.down


def test_understat_disabled_makes_no_requests(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["understat"]["enabled"] = False
    pl = Pipeline(cfg)
    calls = []

    class Spy:
        def matches(self, *a, **k):
            calls.append("matches")
            raise AssertionError("不应请求 Understat")

        def players(self, *a, **k):
            calls.append("players")
            raise AssertionError("不应请求 Understat")
        down = False
    pl.us = Spy()
    pl.fd.load_history = lambda divs, seasons, cur: pd.DataFrame(
        {"div": ["SP1"], "season": [2026], "date": [pd.Timestamp("2026-09-01")], "home": ["Real Betis"],
         "away": ["Sevilla"], "hg": [1.0], "ag": [0.0]})
    pl.update_results()
    pl._table_from_espn = lambda *a, **k: None
    pl.importance_table("SP1", "Real Betis")
    assert calls == []


# ---------------------------------------------------------------- P1-9
def test_now_iso_sql_function(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat(timespec="seconds")
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat(timespec="seconds")
    st.insert("bets", {"created": now_iso(), "kickoff": past, "status": "open"})
    st.insert("bets", {"created": now_iso(), "kickoff": future, "status": "open"})
    assert st.query("SELECT COUNT(*) AS n FROM bets WHERE kickoff > now_iso()")[0]["n"] == 1
    with pytest.raises(ValueError):
        st.insert("bets", {"created": "2026-12-14 10:00:00", "kickoff": future})
    assert st.query("PRAGMA journal_mode")[0]["journal_mode"] == "wal"


def test_migrations_are_idempotent_and_keep_rows(tmp_path):
    import sqlite3
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE bets (
      id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, mode TEXT, match_key TEXT, div TEXT, kickoff TEXT,
      home TEXT, away TEXT, market TEXT, token_id TEXT, outcome TEXT, label TEXT, model_q REAL, price REAL,
      eff_price REAL, shares REAL, stake REAL, fee REAL, maker INTEGER, status TEXT, order_id TEXT,
      settled_at TEXT, hg REAL, ag REAL, pnl REAL, close_price REAL, clv REAL, notes TEXT)""")   # 2026-12-07 的原始结构
    con.execute("INSERT INTO bets (created, status, pnl) VALUES ('2026-12-08T18:09:01+00:00', 'lost', -19.73)")
    con.commit()
    con.close()
    st = Store(db)
    cols = {r["name"] for r in st.query("PRAGMA table_info(bets)")}
    assert {"status_v2", "pnl_v2", "condition_id", "payoff_key", "bt_universe", "settle_mismatch"} <= cols
    assert st.migrate() == []                                                  # 再跑一次什么都不加
    assert st.query("SELECT status, pnl FROM bets") == [{"status": "lost", "pnl": -19.73}]
    assert st.query("SELECT COUNT(*) AS n FROM quotes")[0]["n"] == 0


def test_cancel_only_not_started(tmp_path):
    pl = Pipeline(make_cfg(tmp_path))
    now = datetime.now(UTC)
    for ko, status, strat in ((now + timedelta(hours=3), "open", "s1214"), (now - timedelta(hours=1), "pending", "s1214"),
                              (now + timedelta(hours=5), "pending", "s1208"), (now + timedelta(hours=4), "won", "s1214")):
        pl.store.insert("bets", {"created": now_iso(), "mode": "paper", "kickoff": ko.isoformat(timespec="seconds"),
                                 "status": status, "strategy": strat, "match_key": "m", "home": "Real Betis",
                                 "away": "Sevilla", "label": "x", "stake": 1.0, "notes": ""})
    c = pl.cancel_candidates("s1214")
    assert [b["status"] for b in c] == ["open"]
    assert pl.cancel([b["id"] for b in c], "测试") == 1
    rows = {r["id"]: r for r in pl.store.query("SELECT * FROM bets")}
    assert rows[1]["status"] == "cancelled" and rows[1]["pnl"] == 0 and "作废：测试" in rows[1]["notes"]
    assert rows[2]["status"] == "pending" and rows[3]["status"] == "pending"      # 已开球的、别的策略的不动
    assert pl.open_bets("s1214") == 1 and pl.open_bets("s1214,s1208") == 2


# ---------------------------------------------------------------- P3-1
def test_prefilter_keeps_articles_with_squad_names_or_squad_list_keywords():
    toks = squad_tokens(["Isco", "Giovani Lo Celso", "Pablo Fornals", "Juan García"])
    assert {"fornals", "isco", "celso"} <= toks and not {"garcia", "juan", "lo"} & toks   # 太短 / 太常见的不算
    assert prefilter_keep(Article(url="", title="Fornals se retira lesionado"), toks)
    assert prefilter_keep(Article(url="", title="La convocatoria del Betis para el derbi"), toks)
    assert prefilter_keep(Article(url="", title="Parte médico del Betis"), toks)
    assert not prefilter_keep(Article(url="", title="El Betis presenta su nueva camiseta", summary="García habla"), toks)


class _LLM:
    def __init__(self):
        self.prompts = []

    def chat_json(self, system, user):
        self.prompts.append(user)
        return {"facts": [], "team_events": []}, "fake"


def test_prefiltered_articles_marked_and_not_retried(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    ex = Extractor(_LLM(), st, TeamRegistry(), lambda d: 0.8)
    assert ex.mark_skipped([("a1", "Real Betis"), ("a2", "Real Betis")]) == 2
    rows = st.query("SELECT * FROM extracted ORDER BY article_id")
    assert [r["model"] for r in rows] == ["prefilter-skip", "prefilter-skip"]
    assert ex._already("a1", "Real Betis")
    art = Article(url="https://marca.com/a1", title="x")
    art_id = art.id
    ex.mark_skipped([(art_id, "Real Betis")])
    out = ex.run_matches([(["Real Betis", "Sevilla"], "d", {"Real Betis": [art]})])
    assert out["Real Betis vs Sevilla"]["articles"] == 0 and not ex.llm.prompts


def test_batching_by_length():
    heads = [Article(url=f"https://x/{i}", title=f"t{i}") for i in range(25)]
    fulls = [Article(url=f"https://y/{i}", title=f"f{i}", text="x" * 1700) for i in range(6)]
    ex = Extractor(_LLM(), None, TeamRegistry(), lambda d: 0.8, batch_titles=20, batch_fulltext=4, batch_chars=6000)
    sizes = [len(b) for b in ex.batches(heads + fulls)]
    assert sizes == [20, 5, 3, 3]                       # 标题类 20 + 5；正文类按约 6000 字符装（每篇约 1700 字）
    old = Extractor(_LLM(), None, TeamRegistry(), lambda d: 0.8)
    assert [len(b) for b in old.batches(heads + fulls)] == [5] * 6 + [1]     # 默认仍是每批 5 篇（对比没通过）


# ---------------------------------------------------------------- P3-2
def _fx_pipeline(tmp_path, offsets_h):
    pl = Pipeline(make_cfg(tmp_path))
    now = datetime.now(UTC)
    evs = []
    for i, h in enumerate(offsets_h):
        ko = now + timedelta(hours=h)
        evs.append({"id": str(100 + i), "date": ko.strftime("%Y-%m-%dT%H:%MZ"),
                    "status": {"type": {"completed": False, "state": "pre"}},
                    "competitions": [{"competitors": [
                        {"homeAway": "home", "team": {"displayName": "Real Betis"}, "score": "0"},
                        {"homeAway": "away", "team": {"displayName": f"Sevilla FC"}, "score": "0"}]}]})
    pl.espn.http = FakeHttp([("scoreboard", Resp({"events": evs}))])
    return pl


def test_fixtures_days_is_24h_multiples(tmp_path):
    pl = _fx_pipeline(tmp_path, [5, 23, 25, 47, 49, 70])
    assert len(pl.fixtures(days=1)) == 2 and len(pl.fixtures(days=2)) == 4


def test_fixtures_hours(tmp_path):
    pl = _fx_pipeline(tmp_path, [5, 23, 25, 47, 49, 70])
    assert len(pl.fixtures(hours=24)) == 2 and len(pl.fixtures(days=3, hours=40)) == 3


def test_news_hours_cli_rejects_both(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "main.py"), "news", "--days", "3", "--hours", "40"],
                       capture_output=True, text=True, cwd=tmp_path, env={**os.environ, "LPOLY_CONFIG": str(tmp_path / "none.yaml")})
    assert r.returncode != 0 and "只能给一个" in (r.stderr + r.stdout)


# ---------------------------------------------------------------- P3-3
def test_second_writer_waits_or_exits_cleanly(tmp_path):
    sys.path.insert(0, str(ROOT))
    import main as M
    h1 = M.acquire_lock(tmp_path, wait_sec=0)
    assert h1 not in (None, True)
    code = ("import sys; sys.path.insert(0, %r); import main as M; "
            "print('locked' if M.acquire_lock(%r, wait_sec=0.5) is None else 'got')") % (str(ROOT), str(tmp_path))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.stdout.strip() == "locked"
    h1.close()
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.stdout.strip() == "got"


def test_store_transaction_rolls_back(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    with pytest.raises(RuntimeError):
        with st.transaction():
            st.insert("bets", {"created": now_iso()})
            raise RuntimeError("x")
    assert st.query("SELECT COUNT(*) AS n FROM bets")[0]["n"] == 0


# ---------------------------------------------------------------- P3-4
def test_atomic_write_leaves_old_file_on_failure(tmp_path):
    from lpoly.util.io import atomic_write
    p = tmp_path / "f.bin"
    atomic_write_bytes(p, b"old")

    def boom(tmp):
        Path(tmp).write_bytes(b"half")
        raise OSError("disk full")
    with pytest.raises(OSError):
        atomic_write(p, boom)
    assert p.read_bytes() == b"old" and not list(tmp_path.glob("*.tmp"))


def test_corrupt_lineups_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    (Path(cfg["paths"]["data_dir"]) / "lineups.pkl").write_bytes(b"not a pickle")
    (Path(cfg["paths"]["data_dir"]) / "lineups_events.pkl").write_bytes(b"not a pickle")
    pl = Pipeline(cfg)
    with pytest.raises(RuntimeError, match="历史名单"):
        pl.lineup_history()


def test_cache_prune_keeps_permanent_and_recent(tmp_path):
    old = tmp_path / "old.bin"
    old.write_bytes(b"{}")
    pdf = tmp_path / "rfef.bin"
    pdf.write_bytes(b"%PDF-1.4 ...")
    new = tmp_path / "new.bin"
    new.write_bytes(b"{}")
    t = datetime.now().timestamp() - 30 * 86400
    os.utime(old, (t, t))
    os.utime(pdf, (t, t))
    r = cache_prune(tmp_path, 14)
    assert r["deleted"] == 1 and r["moved_permanent"] == 1 and r["kept"] == 1
    assert not old.exists() and (tmp_path / "permanent" / "rfef.bin").exists() and new.exists()


def test_permanent_cache_goes_to_subdir(tmp_path):
    h = Http(tmp_path)
    h.s.get = lambda url, params=None, headers=None, timeout=None: Resp(content=b"%PDF-x")
    h.get("https://rfef.es/a.pdf", ttl=-1)
    assert list((tmp_path / "permanent").glob("*.bin"))


def test_run_news_prefilters_and_orders_by_kickoff(tmp_path, monkeypatch):
    """run_news：先处理先开球的比赛；没提到本队球员、也没有名单关键词的文章不交给大模型（记 prefilter-skip）。"""
    import lpoly.news.llm as LLM
    import lpoly.news.sources as SRC
    from tests.test_availability import _lineups
    cfg = make_cfg(tmp_path)
    L1, E1 = _lineups("Real Betis", "home")
    L2, E2 = _lineups("Sevilla", "away")
    L1.drop(columns=["kickoff"]).pipe(lambda d: pd.concat([d, L2.drop(columns=["kickoff"])])).to_pickle(tmp_path / "data_dir" / "lineups.pkl")
    pd.concat([E1, E2]).to_pickle(tmp_path / "data_dir" / "lineups_events.pkl")
    pl = Pipeline(cfg)
    pl.refresh_status = lambda **k: 0
    prompts = []

    class FakeLLM:
        def __init__(self, cfg, store=None):
            pass

        def available(self):
            return True

        def chat_json(self, system, user):
            prompts.append(user)
            return {"facts": [], "team_events": []}, "fake"
    monkeypatch.setattr(LLM, "LLMClient", FakeLLM)
    now = datetime.now(UTC)
    good = Article(url="https://marca.com/1", title="Fornals, duda para el partido", published=now - timedelta(hours=2),
                   teams=["Real Betis"])
    junk = Article(url="https://marca.com/2", title="El Betis presenta su nueva camiseta", published=now - timedelta(hours=2),
                   teams=["Real Betis"])
    monkeypatch.setattr(SRC.NewsCollector, "collect", lambda self, teams, hours=None, now=None:
                        {t: ([good, junk] if t == "Real Betis" else []) for t in teams})
    fx = pd.DataFrame([{"div": "SP1", "home": "Real Betis", "away": "Sevilla", "kickoff": pd.Timestamp(now + timedelta(days=2)),
                        "match_key": "x|Real Betis|Sevilla", "event_id": None},
                       {"div": "SP1", "home": "Sevilla", "away": "Real Betis", "kickoff": pd.Timestamp(now + timedelta(days=1)),
                        "match_key": "y|Sevilla|Real Betis", "event_id": None}])
    stats = pl.run_news(fx)
    assert list(stats)[0] == "Sevilla vs Real Betis"                     # 先开球的先处理
    assert len(prompts) == 1 and "Fornals" in prompts[0] and "camiseta" not in prompts[0]
    skip = pl.store.query("SELECT * FROM extracted WHERE model='prefilter-skip'")
    assert [(r["article_id"], r["team"]) for r in skip] == [(junk.id, "Real Betis")]
    assert pl.news_prefilter == {"kept": 1, "skipped": 1}
