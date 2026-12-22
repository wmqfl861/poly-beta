"""2026-12-15（/home/claude/audit/decisions_20261215.md 第 2 项第二步、第 7.1 条）：俱乐部官网 RSS（news.team_feeds）、
content:encoded / category / Atom alternate 链接、“标题 + 开头”归队、队名泛词、大名单保险、news --collect-only、
RSS 和结构化来源取不到时进“数据情况”。全部离线；fixture 是 12-15 早上取到的真实 RSS 的裁剪版（tests/fixtures/feeds/）。"""
import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from lpoly.config import DEFAULTS
from lpoly.news.extract import Extractor
from lpoly.news.sources import Article, NewsCollector, parse_feed
from lpoly.pipeline import Pipeline
from lpoly.storage import Store
from lpoly.teams import BUILTIN, ZH, TeamRegistry
from tests.test_parsers import FakeHttp, Resp
from tests.test_pipeline_offline import make_cfg

UTC = timezone.utc
FIX = Path(__file__).resolve().parent / "fixtures"
FEEDS = FIX / "feeds"
NOW = datetime(2026, 12, 15, 0, 0, tzinfo=UTC)          # fixture 是 12-15 早上（北京时间）取的
SP1 = ["Alaves", "Athletic Club", "Atletico Madrid", "Barcelona", "Celta Vigo", "Deportivo La Coruna", "Elche",
       "Espanyol", "Getafe", "Levante", "Malaga", "Osasuna", "Racing Santander", "Rayo Vallecano", "Real Betis",
       "Real Madrid", "Real Sociedad", "Sevilla", "Valencia", "Villarreal"]


def _feed(name: str) -> bytes:
    return (FEEDS / name).read_bytes()


def _collector(routes, team_feeds=None, rss_feeds=(), **patch):
    cfg = copy.deepcopy(DEFAULTS["news"])
    cfg.update(rss_feeds=list(rss_feeds), team_feeds=team_feeds or {}, gdelt=False, google_news=False,
               fetch_full_text=True)
    cfg.update(patch)
    http = FakeHttp(list(routes))
    return NewsCollector(http, TeamRegistry(), cfg), http


# ---------------------------------------------------------------- 官网 RSS
def test_team_feed_items_forced_to_owner_team():
    """标题里只有对手名字的官网文章（埃瓦尔官网：“Ipurua recibe al Sporting”）也归到本队，只归本队；来源等级按官网。"""
    nc, http = _collector([("sdeibar.com/rss", Resp(content=_feed("sdeibar_rss.xml")))],
                          team_feeds={"Eibar": "https://www.sdeibar.com/rss"})
    out = nc.collect(["Eibar", "Sporting Gijon"], now=NOW)
    titles = {a.title: a for a in out["Eibar"]}
    prev = next(a for t, a in titles.items() if "Ipurua recibe al Sporting" in t)
    assert prev.teams == ["Eibar"] and prev.owner == "Eibar"
    assert not out["Sporting Gijon"]                             # 不归到对手
    assert "Parte médico: Sergio Álvarez" in titles
    assert nc.tier(prev.domain) == DEFAULTS["news"]["source_tiers"]["official"]
    assert not any("Areitio" in t or "Última salida liguera" in t for t in titles)     # 埃瓦尔女足、B 队滤掉


def test_team_feed_drops_women_youth_foundation_items():
    """马拉加官网：“Málaga CF Femenino”“La Academia”“Fundación Málaga CF”“Club de Empresas”的条目滤掉，“Primer equipo”留下。"""
    nc, _ = _collector([("malagacf.com/rss", Resp(content=_feed("malagacf_rss.xml")))],
                       team_feeds={"Malaga": "https://www.malagacf.com/rss"})
    kept = nc.team_feed("Malaga", "https://www.malagacf.com/rss", since=NOW - timedelta(hours=96))
    assert [a.title for a in kept] == ["Última sesión antes del partido contra el FC Barcelona",
                                       "Domingo de trabajo para preparar la Copa"]
    why = {t: w.lower() for _, t, w in nc.excluded}
    assert why["Previa y convocatoria del #AlmeríaMálaga"].startswith("femenin")      # 女足的大名单
    assert why["Resultados de La Academia MCF"] == "academia"
    assert any(t.startswith("La segunda edición") and w.startswith("fundaci") for t, w in why.items())
    assert why["El Club de Empresas MCF brinda por la Navidad"] == "empresas"
    st = nc.team_feed_stats["Malaga"]
    assert st["items"] == 6 and st["first_team"] == 2 and st["excluded"] == 4


def test_team_feed_without_categories_uses_title_filter():
    """瓦伦西亚官网（没有分类）：标题里的 “VCF Mestalla”“FEMENINO”“Abonados” 滤掉；单独的 “Mestalla”（主场）不滤。"""
    nc, _ = _collector([("valenciacf.com/rss", Resp(content=_feed("valenciacf_rss.xml")))])
    arts = parse_feed(_feed("valenciacf_rss.xml"))
    assert all(not a.categories for a in arts)
    reason = {a.title[:30]: nc.first_team_reason(a) for a in arts}
    assert reason["CRÓNICA | VICTORIA DEL VCF MES"].lower() == "vcf mestalla"
    assert reason["RESUMEN DEL VALENCIA CF FEMENI"].lower() == "femenin"
    assert reason["Más de 10.000 Socio VCF Abonad"].lower() == "abonad"
    assert reason["Tárrega: “El equipo ha sacado "] is None
    assert reason["PREVIA | ATLÉTICO DE MADRID - "] is None
    for t in ("El Valencia recibe al Betis en Mestalla", "El veterano Gayà renueva", "Parte médico: Lemar"):
        assert nc.first_team_reason(Article(url="", title=t)) is None
    for t in ("El Getafe B gana", "Previa del Cádiz B y Femenino", "Veteranos del Levante", "Fútbol Base: resultados"):
        assert nc.first_team_reason(Article(url="", title=t))


def test_content_encoded_becomes_text_and_no_page_fetch():
    """埃尔切官网 “Parte médico | Thomas Lemar”：content:encoded（去掉 HTML）就是正文，含 “lesión grado 1”，不再去抓文章页。"""
    nc, http = _collector([("elchecf.es/rss", Resp(content=_feed("elchecf_rss.xml")))],
                          team_feeds={"Elche": "https://www.elchecf.es/rss"})
    out = nc.collect(["Elche", "Alaves"], now=NOW)
    lemar = next(a for a in out["Elche"] if a.title == "Parte médico | Thomas Lemar")
    assert "lesión grado 1" in lemar.text and "<" not in lemar.text and lemar.summary == ""
    assert lemar.owner == "Elche"
    assert [u for u, _ in http.calls if "/noticias/" in u] == []          # 有全文的条目一篇文章页都没请求
    assert not any("entradas" in a.title for a in out["Elche"])           # 票务条目滤掉


def test_official_press_conference_relevant_by_full_text_and_excerpt():
    """马洛卡官网 12-08 的发布会：标题和摘要里没有伤停词，正文里有 “Raíllo no viajará por precaución … Otras bajas”，
    要交给大模型；奥维耶多 6,400 字的发布会：第 1,800 字以后的伤病句子也要进提示词。"""
    raillo = parse_feed(_feed("rcdmallorca_rss.xml"))[0]
    assert raillo.title.startswith("Luis García: Buscaremos")
    from lpoly.news.sources import KEYWORDS
    assert not KEYWORDS.search(f"{raillo.title} {raillo.lead()}")
    raillo.owner, raillo.official = "Mallorca", True
    assert NewsCollector.relevant(raillo) and "Raíllo no viajará por precaución" in raillo.body(1800)
    raillo.official = False
    assert not NewsCollector.relevant(raillo)              # 媒体源（含专写一队的）仍只看标题 + 开头
    raul = parse_feed(_feed("realoviedo_rss.xml"))[0]
    assert len(raul.text) > 6000
    body = raul.body(1800)
    assert len(body) <= 1800 and body.startswith(raul.text[:200]) and "…" in body
    assert "lesiones que ha sufrido el equipo" in body and "lesiones que ha sufrido el equipo" not in raul.text[:1800]
    short = Article(url="", title="x", text="Corto. " * 10)
    assert short.body(1800) == short.text


def test_attribution_uses_title_and_lead_only():
    """Estadio Deportivo 把全文放在摘要里：“第 16 轮积分榜”只归到标题和开头 300 字提到的球队（不再归到每支球队）；
    长摘要挪到 text，摘要只留开头。"""
    nc, _ = _collector([("estadiodeportivo.com", Resp(content=_feed("estadiodeportivo_rss.xml")))],
                       rss_feeds=["https://www.estadiodeportivo.com/sitemaps/rss.xml"], fetch_full_text=False)
    out = nc.collect(SP1, now=NOW)
    tabla = [a for a in out["Barcelona"] if a.title.startswith("Así queda LaLiga")]
    assert tabla and set(tabla[0].teams) == {"Barcelona", "Real Madrid", "Espanyol", "Celta Vigo"}
    assert len(tabla[0].summary) <= 300 and len(tabla[0].text) > 2000
    for t in ("Valencia", "Malaga", "Osasuna", "Villarreal", "Real Sociedad", "Getafe", "Sevilla"):
        assert not any(a.title.startswith("Así queda LaLiga") for a in out[t]), t
    derbi = next(a for a in out["Espanyol"] if a.title.startswith("Espanyol 1-1 Celta"))
    assert set(derbi.teams) == {"Espanyol", "Celta Vigo"}


def test_atom_alternate_link():
    """Atom（Blogger 的格式）：文章链接取 rel="alternate"，不取第一个 link（rel="replies" 指向 blogger.com）；
    content 当正文，category@term 收进 categories。"""
    xml = b"""<?xml version='1.0' encoding='UTF-8'?><feed xmlns='http://www.w3.org/2005/Atom'>
    <entry><id>tag:blogger.com,1999:blog-1.post-2</id><published>2026-12-14T19:05:00.001+01:00</published>
    <category scheme='http://www.blogger.com/atom/ns#' term='Sevilla FC'/>
    <title type='text'>Isaac Romero, baja para el duelo de Copa</title>
    <content type='html'>&lt;p&gt;El delantero del Sevilla FC Isaac Romero sufre una lesi\xc3\xb3n muscular y es baja para el partido de Copa ante el Cartagena, seg\xc3\xban el parte m\xc3\xa9dico del club.&lt;/p&gt;</content>
    <link rel='replies' type='application/atom+xml' href='https://www.blogger.com/feeds/1/2/comments/default'/>
    <link rel='edit' type='application/atom+xml' href='https://www.blogger.com/feeds/1/posts/default/2'/>
    <link rel='self' type='application/atom+xml' href='https://www.blogger.com/feeds/1/posts/default/2'/>
    <link rel='alternate' type='text/html' href='https://www.elsevillista.es/2026/12/isaac-romero-baja.html' title='x'/>
    </entry></feed>"""
    a = parse_feed(xml, "elsevillista.es")[0]
    assert a.url == "https://www.elsevillista.es/2026/12/isaac-romero-baja.html" and a.domain == "elsevillista.es"
    assert a.categories == ["Sevilla FC"] and "lesión muscular" in a.text and "<p>" not in a.text
    assert a.published == datetime(2026, 12, 14, 18, 5, 0, 1000, tzinfo=UTC)


def test_team_media_feed_only_owner_team():
    """皇马专题（OKDIARIO Diario Madridista，rss_feeds 里写成 {url, team}）：赛后稿只归皇马，不再占上一个对手（奥萨苏纳）的名额；
    篮球、Castilla、女足的条目滤掉；来源等级按域名（不是官网）；皇马这次没有比赛就不请求。"""
    url = "https://okdiario.com/diariomadridista/feed"
    nc, http = _collector([("diariomadridista/feed", Resp(content=_feed("diariomadridista_rss.xml")))],
                          rss_feeds=[{"url": url, "team": "Real Madrid"}], fetch_full_text=False)
    out = nc.collect(["Real Madrid", "Osasuna", "Deportivo La Coruna"], now=NOW)
    assert not out["Osasuna"] and not out["Deportivo La Coruna"]
    rm = out["Real Madrid"]
    assert rm and all(a.teams == ["Real Madrid"] and a.owner == "Real Madrid" and not a.official for a in rm)
    assert "Convocatoria del Real Madrid contra Osasuna: sin Tchouaméni, Rodrygo ni Asencio" in [a.title for a in rm]
    why = {t[:25]: w for _, t, w in nc.excluded}
    assert why["Pedro Martínez y el ascen"] == "Baloncesto" and why["El Zaragoza conquista Val"] == "Cantera"
    assert why["Huesca será la sede de la"].lower().startswith("femenin")
    assert nc.tier(rm[0].domain) == DEFAULTS["news"]["source_tiers"]["other"]
    nc2, http2 = _collector([("diariomadridista/feed", Resp(content=_feed("diariomadridista_rss.xml")))],
                            rss_feeds=[{"url": url, "team": "Real Madrid"}], fetch_full_text=False)
    nc2.collect(["Osasuna", "Getafe"], now=NOW)
    assert not http2.calls


def test_team_feed_null_disables_and_only_teams_with_fixtures():
    """config.yaml 里 `球队: null` 停用这一家；没有比赛的球队的官网不请求。"""
    routes = [("sdeibar.com/rss", Resp(content=_feed("sdeibar_rss.xml"))),
              ("malagacf.com/rss", Resp(content=_feed("malagacf_rss.xml")))]
    nc, http = _collector(routes, team_feeds={"Eibar": None, "Malaga": "https://www.malagacf.com/rss",
                                              "Elche": "https://www.elchecf.es/rss"})
    nc.collect(["Eibar", "Malaga"], now=NOW)
    asked = [u for u, _ in http.calls]
    assert "https://www.malagacf.com/rss" in asked
    assert not any("sdeibar" in u or "elchecf" in u for u in asked)


def test_rss_failures_go_to_health():
    """RSS 取不到（HTTP 404）、返回的不是 RSS（解析出 0 条）都写进 health，带上是哪家。"""
    nc, _ = _collector([("www.elchecf.es/rss", Resp(status=404, content=b"")),
                        ("feed.test/rss", Resp(content=b"<html><body>Mantenimiento</body></html>"))],
                       team_feeds={"Elche": "https://www.elchecf.es/rss"}, rss_feeds=["https://feed.test/rss"])
    nc.collect(["Elche"], now=NOW)
    assert any("埃尔切官网 RSS 取不到（HTTP 404）" in h for h in nc.health)
    assert any("解析出 0 条" in h and "feed.test/rss" in h for h in nc.health)
    assert nc.feed_counts == {"https://www.elchecf.es/rss": None, "https://feed.test/rss": 0}


# ---------------------------------------------------------------- 第 7.1 条：队名泛词
def test_find_in_text_ignores_generic_words():
    reg = TeamRegistry()
    cand = ["Deportivo La Coruna", "Alaves", "Cadiz", "Espanyol", "Celta Vigo", "Real Sociedad"]
    f = lambda s: set(reg.find_in_text(s, cand, prose=True))             # noqa: E731
    assert "Deportivo La Coruna" not in f("el director deportivo del Cádiz habla de fichajes")
    assert "Deportivo La Coruna" not in f("Así lo cuenta Estadio Deportivo")
    assert "Deportivo La Coruna" not in f("Según Mundo Deportivo, el Barça busca lateral")
    assert f("el Deportivo Alavés recibe al Elche") == {"Alaves"}
    assert "Deportivo La Coruna" not in f("El Deportivo Abanca, líder de Liga F")             # 拉科鲁尼亚女足
    assert "Deportivo La Coruna" in f("El Deportivo recupera a Yeremay para el partido")
    assert "Deportivo La Coruna" in f("Yeremay, la estrella del Dépor")
    assert "Deportivo La Coruna" in f("Deportivo - Real Madrid: horario y dónde ver")
    assert "Deportivo La Coruna" in f("RC Deportivo y Real Madrid cierran el año en Riazor")
    assert "Deportivo La Coruna" in f("Previa del Real Club Deportivo de La Coruña")
    assert "Espanyol" not in f("el técnico español pierde a tres jugadores")
    assert "Espanyol" in f("Espanyol-Celta: Puado deja escapar la victoria")
    assert "Real Sociedad" not in f("La sociedad anónima deportiva aprueba las cuentas")
    assert "Real Sociedad" in f("La Real Sociedad recibe al Getafe")
    # 默认（Polymarket 盘口标题等）行为不变：单独的 “Deportivo” / “Espanol” 照旧认
    assert reg.find_in_text("Deportivo O/U 1.5", ["Deportivo La Coruna", "Real Madrid"]) == ["Deportivo La Coruna"]
    assert reg.find_in_text("Espanol (-1.5)", ["Espanyol", "Celta Vigo"]) == ["Espanyol"]


def test_generic_alias_regression_samples_from_db():
    """库里 12-15 以前按文字归到拉科鲁尼亚（68 篇）和西班牙人（19 篇）的文章（标题 + 摘要开头 300 字）：
    51 篇只因 “Mundo Deportivo / Estadio Deportivo / director deportivo / Deportivo Alavés / Deportivo Abanca” 归到拉科鲁尼亚，
    3 篇只因 “español” 归到西班牙人（人工逐篇核过），修复后都不再归它们；真正写拉科鲁尼亚的 17 篇照旧归它。"""
    reg = TeamRegistry()
    xs = json.loads((FIX / "generic_alias_samples.json").read_text(encoding="utf-8"))
    assert len(xs) == 87
    bad = [(x["team"], x["title"]) for x in xs
           if (x["team"] in reg.find_in_text(f"{x['title']} {x['lead']}", [x["team"]], prose=True)) != x["expect"]]
    assert bad == []
    from collections import Counter
    c = Counter((x["team"], x["expect"]) for x in xs)
    assert c[("Deportivo La Coruna", False)] == 51 and c[("Deportivo La Coruna", True)] == 17
    assert c[("Espanyol", False)] == 4 and c[("Espanyol", True)] == 15


# ---------------------------------------------------------------- 大名单保险
class _GuardLLM:
    def __init__(self, n_first):
        self.n_first = n_first

    def chat_json(self, system, user, cache=True):
        ids = [x.split(" |")[0] for x in user.split("article_id: ")[1:]]
        regs = ["Munir", "Dani Lorenzo", "Carlos Puga", "Einar Galilea", "Dani Sánchez", "Luismi", "Nelson Monte"]
        facts = [{"article_id": ids[0], "team": "Malaga", "player": p, "status": "out", "reason": "not_in_squad",
                  "confidence": 0.9, "evidence": "la lista de convocados", "applies_to_next_match": True}
                 for p in regs[:self.n_first]]
        facts.append({"article_id": ids[0], "team": "Malaga", "player": "Chupete", "status": "doubtful",
                      "reason": "injury", "confidence": 0.8, "evidence": "la lista de convocados", "applies_to_next_match": True})
        facts += [{"article_id": ids[1], "team": "Malaga", "player": p, "status": "out", "reason": "not_in_squad",
                   "confidence": 0.9, "evidence": "convocatoria", "applies_to_next_match": True} for p in regs[:2]]
        return {"facts": facts, "team_events": []}, "fake"


def _guard_run(tmp_path, n_first):
    st = Store(tmp_path / f"g{n_first}.sqlite")
    now = datetime.now(UTC)
    a1 = Article(url="https://www.malagacf.com/noticias/previa-y-convocatoria-almeria-malaga",
                 title="Previa y convocatoria del #AlmeríaMálaga", summary="la lista de convocados", domain="malagacf.com",
                 published=now - timedelta(hours=3))
    a2 = Article(url="https://www.malagacf.com/noticias/convocatoria-24", title="Convocatoria de 24 futbolistas",
                 summary="convocatoria", domain="malagacf.com", published=now - timedelta(hours=2))
    ex = Extractor(_GuardLLM(n_first), st, TeamRegistry(), lambda d: 1.0)
    stats = ex.run_matches([(["Malaga", "Almeria"], "Malaga vs Almeria", {"Malaga": [a1, a2]})])["Malaga vs Almeria"]
    return st, ex, stats, a1


def test_squad_guard_drops_mass_not_in_squad(tmp_path):
    """同一篇文章给同一支球队判了 6 个“不在大名单”→ 这 6 条全部丢弃并记一次；同一篇里的其他事实、别的文章的 2 条照常入库。"""
    st, ex, stats, a1 = _guard_run(tmp_path, 6)
    rows = st.query("SELECT article_id, player, status, reason FROM facts ORDER BY id")
    assert not [r for r in rows if r["article_id"] == a1.id and r["reason"] == "not_in_squad"]
    assert any(r["player"] == "Chupete" for r in rows)                                    # 同一篇的“成疑”留着
    assert sum(r["reason"] == "not_in_squad" for r in rows) == 2                          # 另一篇的 2 条留着
    assert stats["guard_dropped"] == 6 and len(ex.guard_hits) == 1
    assert ex.guard_hits[0]["team"] == "Malaga" and ex.guard_hits[0]["n"] == 6
    assert st.query("SELECT COUNT(*) AS n FROM extracted")[0]["n"] == 4                    # 文章照常记为已处理，不会重试
    st5, ex5, stats5, a15 = _guard_run(tmp_path, 5)                                        # 5 个不触发
    assert sum(r["reason"] == "not_in_squad" for r in st5.query("SELECT reason FROM facts")) == 7
    assert "guard_dropped" not in stats5 and not ex5.guard_hits


# ---------------------------------------------------------------- news --collect-only
def _collect_pipeline(tmp_path, monkeypatch):
    import lpoly.news.llm as LLM
    import lpoly.news.structured as STR

    class NoLLM:
        def __init__(self, *a, **k):
            raise AssertionError("--collect-only 不应创建大模型客户端")
    monkeypatch.setattr(LLM, "LLMClient", NoLLM)
    monkeypatch.setattr(STR, "fetch_all", lambda *a, **k: [])
    cfg = make_cfg(tmp_path)
    cfg["news"]["structured"]["enabled"] = True
    cfg["news"].update(team_feeds={"Eibar": "https://www.sdeibar.com/rss"}, rss_feeds=["https://feed.test/rss"],
                       gdelt=False, google_news=False)
    pl = Pipeline(cfg)
    pl.http = FakeHttp([("sdeibar.com/rss", Resp(content=_feed("sdeibar_rss.xml"))),
                        ("feed.test/rss", Resp(status=503, content=b""))])
    now = datetime.now(UTC)
    fx = pd.DataFrame([{"div": "SP1", "home": "Eibar", "away": "Sporting Gijon", "kickoff": pd.Timestamp(now + timedelta(days=1)),
                        "match_key": "x|Eibar|Sporting Gijon", "event_id": None}])
    return pl, fx


def test_news_collect_only_makes_no_llm_calls_and_no_writes(tmp_path, monkeypatch, capsys):
    import lpoly.news.sources as SRC
    import main as M
    pl, fx = _collect_pipeline(tmp_path, monkeypatch)
    real_collect = SRC.NewsCollector.collect
    monkeypatch.setattr(SRC.NewsCollector, "collect", lambda self, teams, hours=None, now=None:
                        real_collect(self, teams, hours=10 ** 5, now=now))       # fixture 是 12 月中旬的，放宽窗口
    tables = [r["name"] for r in pl.store.query("SELECT name FROM sqlite_master WHERE type='table'")]
    before = {t: pl.store.query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"] for t in tables}
    monkeypatch.setattr(M, "_pipeline", lambda cfg: pl)
    pl.fixtures = lambda **k: fx

    class Args:
        days, hours, collect_only = 3, None, True
    M.cmd_news(pl.cfg, Args())
    after = {t: pl.store.query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"] for t in tables}
    assert after == before                                                     # 一行都没写（extracted 也没有 prefilter-skip）
    assert not (Path(pl.cfg["paths"]["data_dir"]) / Pipeline.NEWS_HEALTH_FILE).exists()
    out = capsys.readouterr().out
    assert "不调大模型、不写库" in out and "埃瓦尔" in out and "[官网]" in out and "Parte médico: Sergio Álvarez" in out
    assert "Previa | El líder visita Areitio（命中“Filial”）" in out                # 滤掉的官网条目列出来
    assert "RSS 取不到（HTTP 503）" in out and "伤停名单 futbolfantasy 西甲这次抓到 0 条" in out


def test_news_collect_only_skips_lock():
    """--collect-only 不写库，不占 data/.lock（夜间任务在跑时也能看）。"""
    import main as M
    src = Path(M.__file__).read_text(encoding="utf-8")
    assert 'args.cmd in WRITE_COMMANDS and not getattr(args, "collect_only", False)' in src


# ---------------------------------------------------------------- 数据情况
def test_empty_structured_source_goes_to_health(tmp_path, monkeypatch):
    import lpoly.news.structured as STR
    from lpoly.news.structured import Status
    cfg = make_cfg(tmp_path)
    cfg["leagues"] = copy.deepcopy(DEFAULTS["leagues"])
    cfg["news"]["structured"].update(enabled=True, sources=["futbolfantasy"])
    pl = Pipeline(cfg)
    monkeypatch.setattr(STR, "fetch_all", lambda *a, **k: [Status("futbolfantasy", "SP1", "Elche", "Lemar", "out")])
    assert pl.refresh_status(force=True) == 1
    assert pl.health == ["伤停名单 futbolfantasy 西乙这次抓到 0 条（取不到、被 robots.txt 跳过或改版）"]
    monkeypatch.setattr(STR, "fetch_all", lambda *a, **k: [])
    pl.health = []
    assert pl.refresh_status(force=True) == 0 and len(pl.health) == 2


def test_news_health_shows_up_in_next_scan_report(tmp_path):
    """news 的数据情况（RSS 取不到、大名单保险……）存进 data/news_health.json，12 小时内的 scan 报告开头一起列出。"""
    pl = Pipeline(make_cfg(tmp_path))
    pl.health = ["埃尔切官网 RSS 取不到（HTTP 404）：elchecf.es/rss"]
    pl._save_news_health()
    pl2 = Pipeline(make_cfg_again(tmp_path))
    h = pl2.report_meta()["health"]
    assert any(x.startswith("上次 news（北京时间 ") and "埃尔切官网 RSS 取不到" in x for x in h)
    p = Path(pl.cfg["paths"]["data_dir"]) / Pipeline.NEWS_HEALTH_FILE
    js = json.loads(p.read_text(encoding="utf-8"))
    js["time"] = (datetime.now(UTC) - timedelta(hours=13)).isoformat(timespec="seconds")
    p.write_text(json.dumps(js), encoding="utf-8")
    assert not any("上次 news" in x for x in pl2.report_meta()["health"])            # 超过 12 小时不再显示


def make_cfg_again(tmp_path):
    """同一个 tmp 目录再建一份配置（make_cfg 会 mkdir，已存在时会报错）。"""
    cfg = copy.deepcopy(DEFAULTS)
    for k in ("data_dir", "cache_dir", "models_dir", "reports_dir"):
        cfg["paths"][k] = str(tmp_path / k)
    cfg["paths"]["db"] = str(tmp_path / "t.sqlite")
    cfg["leagues"] = {"SP1": cfg["leagues"]["SP1"]}
    cfg["rfef"]["enabled"] = False
    cfg["news"]["structured"]["enabled"] = False
    cfg["llm"]["providers"] = []
    for sect in ("odds_api", "football_data_org", "apifootball"):
        cfg[sect]["key_env"] = "LPOLY_TEST_NO_KEY"
    return cfg


# ---------------------------------------------------------------- 默认配置
def test_default_news_sources_follow_decision():
    """默认配置就是 12-15 的口径：不用 Marca / AS / Mundo Deportivo / JornadaPerfecta / Biwenger / GDELT / Google News；
    13 个媒体 RSS、22 家俱乐部官网 RSS（键是规范名、都有中文名），官网域名按官网算。"""
    n = DEFAULTS["news"]
    assert n["google_news"] is False and n["gdelt"] is False and n["structured"]["sources"] == ["futbolfantasy"]
    assert set(n["blocked_domains"]) == {"jornadaperfecta.com", "marca.com", "as.com", "mundodeportivo.com"}
    assert len(n["rss_feeds"]) == 13 and len(n["team_feeds"]) == 22
    from lpoly.news.aggregate import is_blocked
    from urllib.parse import urlparse
    urls = [NewsCollector.feed_spec(e)[0] for e in n["rss_feeds"]] + list(n["team_feeds"].values())
    hosts = [urlparse(u).netloc for u in urls]
    assert all(hosts) and len(set(urls)) == 35
    assert not any(is_blocked(h, n["blocked_domains"]) for h in hosts)
    no_go = ("sevillafc.es", "adceuta.es", "athletic-club.eus", "atleticodemadrid.com", "biwenger", "marca", "feeds.as.com")
    assert not any(x in h for h in hosts for x in no_go)
    assert all(t in BUILTIN and t in ZH for t in n["team_feeds"])
    nc = NewsCollector(None, TeamRegistry(), copy.deepcopy(n))
    assert all(nc.tier(urlparse(u).netloc) == n["source_tiers"]["official"] for u in n["team_feeds"].values())
    assert nc.tier("udlaspalmas.net") == n["source_tiers"]["other"]          # 拉斯帕尔马斯的球迷站不是官网


def test_official_items_do_not_use_media_cap():
    """本队官网的相关条目全要、排在前面，不占每队 max_articles_per_team 篇的媒体名额。"""
    nc, _ = _collector([("sdeibar.com/rss", Resp(content=_feed("sdeibar_rss.xml")))],
                       team_feeds={"Eibar": "https://www.sdeibar.com/rss"}, max_articles_per_team=1,
                       rss_feeds=["https://feed.test/rss"])
    pub = (NOW - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    media = "".join(f"<item><title>El Eibar pierde a Bautista {i} por lesión</title><link>https://feed.test/{i}</link>"
                    f"<pubDate>{pub}</pubDate></item>" for i in range(3))
    nc.http.routes.append(("feed.test/rss", Resp(content=f"<rss><channel>{media}</channel></rss>".encode())))
    out = nc.collect(["Eibar", "Sporting Gijon"], now=NOW)
    own = [a for a in out["Eibar"] if a.official]
    assert len(own) == 2 and out["Eibar"][:2] == own                       # 官网的两条都在、排在前面
    assert len([a for a in out["Eibar"] if not a.official]) == 1           # 媒体只留 1 篇（名额）
