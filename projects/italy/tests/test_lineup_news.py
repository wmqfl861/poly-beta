"""新闻名单：预计首发解析、按场缓存、新闻搜索兜底、名单汇总，全部离线（假的抓取函数）。"""
from collections import Counter
from datetime import date, datetime, timezone

import pandas as pd

from calcio_edge.news import lineup_news as ln

VERONA = "Hellas Verona (4-2-3-1): Perilli; Zappa, Slotsager, Edmundsson, Frese; Iannoni, Bernede; Livramento, Harroui, Sarr; Mosquera. All. Baroni."
MODENA = "Modena (3-5-2): Chichizola; Tonoli, Zaro, Dellavalle; Di Pardo, Gerli, Santoro, Sersanti, Zampano; Mendes, Gliozzi. Allenatore: Sottil"
PADOVA = "Padova (3-5-2): Fortin; Belli, Delli Carri, Sgarbi; Capelli, Varas, Fusi, Crisetig, Barreca; Bortolussi, Lasagna"


def test_parse_lineup_line_formats():
    v = ln.parse_lineup_line(VERONA)
    assert v["team"] == "Hellas Verona" and v["formation"] == "4-2-3-1" and v["coach"] == "Baroni"
    assert len(v["players"]) == 11
    assert v["players"][0] == ("Perilli", "GK") and v["players"][1] == ("Zappa", "DEF")
    assert ("Sarr", "MID") in v["players"] and v["players"][-1] == ("Mosquera", "FWD")
    m = ln.parse_lineup_line(MODENA)
    assert m["coach"] == "Sottil" and m["players"][-1] == ("Gliozzi", "FWD")
    p = ln.parse_lineup_line(PADOVA)
    assert p["coach"] is None and len(p["players"]) == 11
    assert ln.parse_lineup_line("Modena (3-5-2): Chichizola; Tonoli, Zaro") is None  # 人数不对
    assert ln.parse_lineup_line("Il Modena arriva da tre vittorie (2-0) in casa") is None


def test_bench_cut_and_comma_only_lines():
    off = ("MODENA (3-5-2): Chichizola; Tonoli, Zaro, Dellavalle; Di Pardo, Gerli, Santoro, Sersanti, Zampano; "
           "Mendes, Gliozzi. A disposizione: Gagno, Magnino, Defrel, Caso. All. Sottil")
    m = ln.parse_lineup_line(off)
    assert len(m["players"]) == 11 and m["coach"] == "Sottil" and ("Gagno", "GK") not in m["players"]
    m2 = ln.parse_lineup_line("Modena (3-5-2): Chichizola; Tonoli, Zaro, Dellavalle; Di Pardo, Gerli, Santoro, Sersanti, "
                              "Zampano; Mendes, Gliozzi. All. Sottil. A disp.: Gagno, Magnino")
    assert m2["coach"] == "Sottil" and len(m2["players"]) == 11
    # 只用逗号：按阵型 3-5-2 分位置
    c = ln.parse_lineup_line("Padova (3-5-2): Fortin, Belli, Delli Carri, Sgarbi, Capelli, Varas, Fusi, Crisetig, "
                             "Barreca, Bortolussi, Lasagna")
    assert c["players"][0] == ("Fortin", "GK") and c["players"][3] == ("Sgarbi", "DEF")
    assert c["players"][4] == ("Capelli", "MID") and c["players"][-1] == ("Lasagna", "FWD")


def test_multiline_paragraph_and_round_roundup(tmp_path):
    # sportal 常见：标题和两队阵容在同一个 <p> 里用 <br> 分行
    page = f"<p>Modena-Padova, le probabili formazioni<br>{MODENA}<br/>{PADOVA}</p>"
    art = ln.parse_article(page)
    assert len(ln._lineups(art)) == 2
    # 整轮汇总文章（好几场）：只取这两队，对不上就不要
    roundup = {"date": "2026-11-28", "paras": [f"{VERONA}\n{PADOVA.replace('Padova', 'Bari')}\n{MODENA}\n{PADOVA}"]}
    lu = ln.fetch_lineups("serie_b", "Modena", "Padova", date(2026, 11, 29), tmp_path, getter=lambda u: roundup)
    assert lu["home"]["team"] == "Modena" and lu["away"]["team"] == "Padova"
    other = {"date": "2026-11-28", "paras": [f"{VERONA}\n{PADOVA.replace('Padova', 'Bari')}\n{MODENA}"]}
    assert ln.fetch_lineups("serie_b", "Pisa", "Cesena", date(2026, 11, 29), tmp_path, getter=lambda u: other) is None


def test_parse_article_keeps_lineup_paragraphs_and_date():
    page = (f"<html><body><p>Pubblicato il 28 novembre 2026</p><p>{MODENA}</p><p>Testo qualsiasi</p>"
            f"<p>{PADOVA}</p><script>var x = '<p>(4-4-2)</p>';</script></body></html>")
    art = ln.parse_article(page)
    assert art["date"] == "2026-11-28"
    assert len(art["paras"]) == 2 and len(ln._lineups(art)) == 2


def test_fetch_lineups_maps_sides_and_caches(tmp_path):
    calls = []

    def getter(url):
        calls.append(url)
        return {"date": "2026-11-28", "paras": [PADOVA, MODENA]}  # 顺序故意反过来

    lu = ln.fetch_lineups("serie_b", "Modena", "Padova", date(2026, 11, 29), tmp_path, getter=getter)
    assert lu["home"]["team"] == "Modena" and lu["away"]["team"] == "Padova"
    assert lu["official"] is False and "serie-b-2026-2027-modena-padova" in lu["source"]
    ln.fetch_lineups("serie_b", "Modena", "Padova", date(2026, 11, 29), tmp_path, getter=getter)
    assert len(calls) == 1  # 第二次走缓存


def test_corrupt_cache_is_refetched(tmp_path):
    def getter(url):
        return {"date": "2026-11-28", "paras": [MODENA, PADOVA]}

    url = ln.article_url("serie_b", "Modena", "Padova", date(2026, 11, 29))
    import hashlib

    (tmp_path / (hashlib.sha256(url.encode()).hexdigest()[:20] + ".json")).write_text('{"date": "2026-', "utf-8")
    assert ln.fetch_lineups("serie_b", "Modena", "Padova", date(2026, 11, 29), tmp_path, getter=getter) is not None


def test_search_fallback_prefers_official_and_uses_feed_date(tmp_path, monkeypatch):
    monkeypatch.setattr(ln, "SEARCH_GAP", 0.0)
    pub = datetime(2026, 11, 29, 13, 30, tzinfo=timezone.utc)
    items = [
        {"title": "Modena-Padova, le probabili formazioni", "url": "https://x.it/prob", "published_at": pub},
        {"title": "Modena-Padova, le formazioni ufficiali", "url": "https://x.it/uff", "published_at": pub},
        {"title": "Modena-Padova 2-1, gli highlights", "url": "https://x.it/hl", "published_at": pub},
        {"title": "Modena-Padova formazioni (andata 2025)", "url": "https://x.it/old",
         "published_at": datetime(2025, 3, 1, tzinfo=timezone.utc)},
    ]
    opened = []

    def getter(url):
        opened.append(url)
        return f"<p>Il 15 marzo 2025 all'andata</p><p>{MODENA}</p><p>{PADOVA}</p>"

    lu = ln.search_lineups("serie_b", "Modena", "Padova", date(2026, 11, 29), tmp_path, search=lambda q: items, getter=getter)
    assert opened == ["https://x.it/uff"]  # 官方首发先试，解析成功就停
    assert lu["official"] is True and lu["date"] == "2026-11-29"  # 用新闻源时间，不用正文里提到的日期
    assert lu["home"]["team"] == "Modena"
    # 官方首发和比赛日当天的文章都不能在回测里当“赛前预计首发”
    assert ln.pre_match_xi(lu, "home", date(2026, 11, 29)) is None
    early = dict(lu, official=False, date="2026-11-27")
    assert ln.pre_match_xi(early, "away", date(2026, 11, 29)).startswith("Fortin (GK), Belli (DEF)")
    assert ln.pre_match_xi(dict(early, date="2026-11-29"), "away", date(2026, 11, 29)) is None


def test_search_negative_cache_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(ln, "SEARCH_GAP", 0.0)
    day = date(2026, 12, 6)
    hits = {"n": 0}

    def empty(q):
        hits["n"] += 1
        return []

    def broken(q):
        hits["n"] += 1
        raise RuntimeError("429")

    # 搜索出错 / 一条结果都没有（多半是限流）：不缓存，下次再搜
    assert ln.search_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=broken) is None
    assert ln.search_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=empty) is None
    ln.search_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=empty)
    assert hits["n"] == 3 and not list(tmp_path.iterdir())

    def unrelated(q):
        hits["n"] += 1
        return [{"title": "Modena, la conferenza stampa di Sottil", "url": "https://x.it/a", "published_at": None}]

    # 有结果但没有阵容文章：回测里缓存为“没找到”
    assert ln.search_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=unrelated) is None
    ln.search_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=unrelated)
    assert hits["n"] == 4
    ln.search_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=unrelated, retry_missing=True)
    assert hits["n"] == 5  # 实盘：没找到的再搜

    # 旧版缓存（没记结果条数）记成“没找到”的，重搜一次
    import hashlib
    import json

    key = "search|serie_b|Bari|Pisa|2026-12-06"
    (tmp_path / (hashlib.sha256(key.encode()).hexdigest()[:20] + ".json")).write_text(json.dumps({"articles": []}))
    ln.search_lineups("serie_b", "Bari", "Pisa", day, tmp_path, search=unrelated)
    assert hits["n"] == 6


def _history():
    rows = [("2026-10-04", "Modena", "Padova"), ("2026-10-18", "Bari", "Modena"), ("2026-10-25", "Modena", "Pisa"),
            ("2026-11-01", "Padova", "Bari"), ("2026-11-08", "Modena", "Bari")]
    return pd.DataFrame({"league": "serie_b", "date": pd.to_datetime([r[0] for r in rows]),
                         "home": [r[1] for r in rows], "away": [r[2] for r in rows]})


def _fake_getter(url):
    """每场两队的“预计首发”：Modena 第一场门将是 Gagno，后面都是 Chichizola。"""
    other = "Rossi; A1, A2, A3, A4; B1, B2, B3, B4; C1, C2"
    modena = MODENA.replace("Chichizola", "Gagno") if "2026-10-04" in url or "modena-padova" in url else MODENA
    teams = url.split("2026-2027-")[1].replace("-le-probabili-formazioni.html", "").split("-")
    paras = [modena if t == "modena" else f"{t.title()} (4-4-2): {other}" for t in teams]
    return {"date": "2026-10-01", "paras": paras}


def test_news_rosters_counts_and_text(tmp_path):
    h = _history()
    r = ln.news_rosters(h, "serie_b", ["Modena", "Padova"], date(2026, 11, 8), tmp_path, lookback=6, getter=_fake_getter)
    m = r["Modena"]
    assert m["n"] == 3 and m["coach"] == "Sottil"  # 11-08 那场不算（不看当天及以后）
    counts = {n: (p, c) for n, p, c, _ in m["players"]}
    assert counts["Chichizola"] == ("GK", 2) and counts["Gagno"] == ("GK", 1) and counts["Gliozzi"] == ("FWD", 3)
    assert r["Padova"]["n"] == 2
    text = ln.roster_text(m, ["Marco Chichizola", "Riccardo Gagno", "Luca Magnino"])
    assert "Gliozzi FWD 3/3" in text and "Gagno GK 1/3" in text
    assert text[-1] == "Luca Magnino" and "Marco Chichizola" not in text  # 一线队名单里新闻没提到的人补在后面
    assert ln.roster_text(None, None) == []


def test_roster_merges_spelling_variants(tmp_path):
    h = _history()
    lines = {
        "modena-padova": "Modena (4-3-3): F. Stankovic; A1, A2, A3, A4; Kike Pérez, B2, B3; F. Esposito, S. Esposito, C3",
        "bari-modena": "Modena (4-3-3): Stankovic; A1, A2, A3, A4; Kike Perez, B2, B3; Esposito, S. Esposito, C3",
        "modena-pisa": "Modena (4-3-3): Stankovic; A1, A2, A3, A4; Kike Perez, B2, B3; Esposito, C2, C3",
    }

    def getter(url):
        key = next(k for k in lines if k in url)
        other = "Rossi; X1, X2, X3, X4; Y1, Y2, Y3; Z1, Z2, Z3"
        teams = key.split("-")
        return {"date": "2026-10-01", "paras": [lines[key] if t == "modena" else f"{t.title()} (4-3-3): {other}" for t in teams]}

    r = ln.news_rosters(h, "serie_b", ["Modena"], date(2026, 11, 8), tmp_path, getter=getter)["Modena"]
    got = {n: c for n, _, c, _ in r["players"]}
    assert got["Stankovic"] == 3 and "F. Stankovic" not in got  # 只有一种缩写：并进去
    assert got["Kike Perez"] == 3 and "Kike Pérez" not in got  # 重音不同：同一个人，显示最常见的写法
    assert got["Esposito"] == 2 and got["F. Esposito"] == 1 and got["S. Esposito"] == 2  # 同姓两种缩写：不并


def test_needed_matches_and_prefetch(tmp_path, monkeypatch):
    h = _history()
    need = ln.needed_matches(h, "serie_b", [("Modena", "Bari", date(2026, 11, 8))], lookback=2)
    # 本场 + Modena 之前 2 场 + Bari 之前 2 场（有一场重复）
    assert need == [("Bari", "Modena", date(2026, 10, 18)), ("Modena", "Pisa", date(2026, 10, 25)),
                    ("Padova", "Bari", date(2026, 11, 1)), ("Modena", "Bari", date(2026, 11, 8))]
    seen = []
    monkeypatch.setattr(ln, "get_lineups", lambda lg, a, b, d, c, **k: seen.append((a, b, d)) or (None if a == "Padova" else {}))
    stats = ln.prefetch_lineups(h, "serie_b", [("Modena", "Bari", date(2026, 11, 8))], tmp_path, lookback=2, workers=3)
    assert sorted(seen) == sorted(need) and stats["matches"] == 4 and stats["found"] == 3


def test_roster_flags_regulars_missing_recent_matches(tmp_path):
    """首发 3 场后连续 2 场没首发的主力：标出来，别让 AI 当成轮换球员。"""
    h = pd.DataFrame({"league": "serie_b", "date": pd.to_datetime(["2026-10-01", "2026-10-08", "2026-10-15", "2026-10-22", "2026-10-29"]),
                      "home": ["Modena", "Bari", "Modena", "Pisa", "Modena"], "away": ["Bari", "Modena", "Pisa", "Modena", "Cesena"]})
    late = {"2026-10-22", "2026-10-29"}

    def getter(url):
        teams = url.split("2026-2027-")[1].replace("-le-probabili-formazioni.html", "").split("-")
        day = next(str(d.date()) for d, a, b in zip(h.date, h.home, h.away) if (a.lower(), b.lower()) == tuple(teams))
        cb = "Rossi" if day in late else "Zaro"  # Zaro 前三场首发，后两场伤停
        modena = f"Modena (4-3-3): Chichizola; Tonoli, {cb}, A3, A4; B1, B2, B3; C1, C2, C3"
        other = "X (4-3-3): P; Q1, Q2, Q3, Q4; R1, R2, R3; S1, S2, S3"
        return {"date": day, "paras": [modena if t == "modena" else other.replace("X", t.title()) for t in teams]}

    r = ln.news_rosters(h, "serie_b", ["Modena"], date(2026, 11, 5), tmp_path, lookback=10, getter=getter)["Modena"]
    text = ln.roster_text(r)
    assert "Zaro DEF 3/5, not in last 2" in text
    assert "Chichizola GK 5/5" in text and "Rossi DEF 2/5" in text  # 一直首发 / 最近才首发：不加注
    assert text[0].startswith("Chichizola") or text[0].endswith("5/5")


def test_coach_without_period_and_name_variants(tmp_path):
    m = ln.parse_lineup_line("Milan (3-4-2-1): Maignan; Gila, De Winter, Pavlovic; Chukwueze, Modric, Rabiot, Estupinan; "
                             "Pulisic, Saelemaekers; Ramos. All Amorim")
    assert m["coach"] == "Amorim" and m["players"][-1] == ("Ramos", "FWD")
    assert ln.parse_lineup_line("TORINO (3-5-2): Perri; Coco, Comuzzo, Comert; Fortini, Gineitis, Mandragora, Vlasic, "
                                "Cacciamani; Adams, Simeone. ALL. ABATE")["coach"] == "ABATE"
    # 名字里带 “All” 的球员不能被当成教练分隔
    a = ln.parse_lineup_line("Napoli (4-3-3): Meret; Di Lorenzo, Rrahmani, Buongiorno, Olivera; Allan, Lobotka, "
                             "Zielinski; Politano, Osimhen, Kvaratskhelia. All. Spalletti")
    assert ("Allan", "MID") in a["players"] and a["coach"] == "Spalletti"
    starts = {"ramos": [0, 1], "goncalo ramos": [2], "mora": [0], "rodrigo mora": [1], "f esposito": [0], "s esposito": [1], "esposito": [2]}
    pos = {k: Counter({"FWD": len(v)}) for k, v in starts.items()}
    shown = {k: Counter({k.title(): len(v)}) for k, v in starts.items()}
    s, _, _ = ln._merge_initials(dict(starts), pos, shown)
    assert s["ramos"] == [0, 1, 2] and s["mora"] == [0, 1] and "goncalo ramos" not in s
    assert s["esposito"] == [2] and "f esposito" in s and "s esposito" in s


def test_official_lineups_only_trusts_official_articles_and_retries(tmp_path, monkeypatch):
    """开球前一小时内找官方首发：只认标题里有 ufficiali 的文章；没找到不缓存，下一轮再搜。"""
    monkeypatch.setattr(ln, "SEARCH_GAP", 0.0)
    pub = datetime(2026, 11, 29, 13, 30, tzinfo=timezone.utc)
    prob = [{"title": "Modena-Padova, le probabili formazioni", "url": "https://x.it/prob", "published_at": pub}]
    queries = []

    def search(items):
        def f(q):
            queries.append(q)
            return items
        return f

    getter = lambda url: f"<p>{MODENA}</p><p>{PADOVA}</p>"  # noqa: E731
    day = date(2026, 11, 29)
    assert ln.official_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=search(prob), getter=getter) is None
    assert queries[-1].endswith("formazioni ufficiali")  # 专门搜官方首发
    uff = prob + [{"title": "Modena-Padova, le formazioni ufficiali", "url": "https://x.it/uff", "published_at": pub}]
    lu = ln.official_lineups("serie_b", "Modena", "Padova", day, tmp_path, search=search(uff), getter=getter)
    assert lu is not None and lu["official"] is True and len(queries) == 2  # 上一轮没找到：没用缓存，重新搜了
