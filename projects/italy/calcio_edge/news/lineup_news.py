"""从新闻里抓球员名单：赛前“预计首发”文章（sportal.it 每场一篇，意甲、意乙都有）。

文章里每队一行，格式很规整，不用 LLM 就能解析：
    Hellas Verona (4-2-3-1): Perilli; Zappa, Slotsager, Edmundsson, Frese; Iannoni, Bernede; Livramento, Harroui, Sarr; Mosquera. All. Baroni.
把一支球队最近几场的预计首发攒起来，就得到“新闻名单”：谁常在首发里（主力）、谁偶尔出现（轮换）、各自的位置。
意乙没有免费的球员数据接口，这是给 AI 量化新闻用的主要名单来源；意甲同时还有 football-data.org 的一线队名单。

网址按赛程直接拼（2026-12 实测会 301 跳到 /calcio/serie-a/… 或 /calcio/serie-b/…），取不到（404）就跳过。
每篇文章缓存到本地，回测重跑不再请求。
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from ..data.teams import TeamMapper

BASE = "https://www.sportal.it/calcio"
LEAGUE_SLUG = {"serie_a": "serie-a", "serie_b": "serie-b"}
MONTHS = {m: i for i, m in enumerate(["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
                                      "settembre", "ottobre", "novembre", "dicembre"], 1)}
_LINE = re.compile(r"^(?P<team>[^():;\n]{2,40}?)\s*\((?P<formation>\d(?:-\d){1,4})\)\s*:\s*(?P<body>.+)$")
# “All. Baroni”“ALL. ABATE”“All Amorim”“Allenatore: X”（不区分大小写会把 “Allan” 这类名字切开，所以分开写）
_COACH = re.compile(r"\.?\s*(?:[Aa]ll\.|ALL\.|All(?=\s+[A-Z])|[Aa]llenatore\s*:?|ALLENATORE\s*:?)\s*")
# 官方首发常带替补：“… Gliozzi. A disposizione: Gagno, …”，替补不算首发
_BENCH = re.compile(r"\.?\s*(?:A\s*disp(?:osizione|\.)?|In\s+panchina|Panchina)\s*:?\s*", re.I)
_DATE = re.compile(r"\b(\d{1,2}) (gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre) (\d{4})\b", re.I)


def slug(team: str) -> str:
    s = unicodedata.normalize("NFKD", team).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def season_slug(d: date) -> str:
    y = d.year if d.month >= 7 else d.year - 1
    return f"{y}-{y + 1}"


def article_url(league: str, home: str, away: str, match_date: date) -> str:
    lg = LEAGUE_SLUG[league]
    return f"{BASE}/{lg}/{lg}-{season_slug(match_date)}-{slug(home)}-{slug(away)}-le-probabili-formazioni.html"


def parse_lineup_line(line: str) -> dict | None:
    m = _LINE.match(line.strip())
    if not m:
        return None
    # 三种写法都见过：“… Mosquera. All. Baroni.”、“… Moro. Allenatore: Calabro”、没有教练
    parts = _COACH.split(m.group("body"), maxsplit=1)
    body, coach = parts[0], (parts[1].strip(" .") if len(parts) > 1 else None)
    body = _BENCH.split(body, maxsplit=1)[0].strip().rstrip(".")
    if coach:
        coach = _BENCH.split(coach, maxsplit=1)[0].strip(" .") or None
    groups = [[n.strip() for n in g.split(",") if n.strip()] for g in body.split(";") if g.strip()]
    names = [n for g in groups for n in g]
    shape = [int(x) for x in m.group("formation").split("-")]
    if len(names) == 1 + sum(shape) and len(groups) != len(shape) + 1:
        # 只用逗号分隔（没有分号分线）：按阵型数人头——门将 1、后卫第一个数、前锋最后一个数、中间是中场
        players, k = [(names[0], "GK")], 1
        for j, c in enumerate(shape):
            pos = "DEF" if j == 0 else "FWD" if j == len(shape) - 1 else "MID"
            players += [(n, pos) for n in names[k:k + c]]
            k += c
    else:
        players = []
        for k, g in enumerate(groups):
            pos = "GK" if k == 0 else "DEF" if k == 1 else "FWD" if k == len(groups) - 1 else "MID"
            players += [(n, pos) for n in g]
    if not 9 <= len(players) <= 12 or any(len(n) > 40 for n, _ in players):
        return None
    return {"team": m.group("team").strip(), "formation": m.group("formation"), "players": players, "coach": coach}


def parse_article(text_html: str) -> dict:
    """只保留可能是阵容的段落原文（缓存它们，解析规则改了也不用重新下载）。"""
    h = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text_html)
    h = re.sub(r"(?i)<br\s*/?>", "\n", h)  # 好些文章把两队阵容放在同一个 <p> 里用 <br> 分行
    paras = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.findall(r"(?is)<p[^>]*>(.*?)</p>", h)]
    d = _DATE.search(html.unescape(re.sub(r"<[^>]+>", " ", h)))
    pub = date(int(d.group(3)), MONTHS[d.group(2).lower()], int(d.group(1))) if d else None
    return {"date": pub.isoformat() if pub else None, "paras": [p for p in paras if re.search(r"\(\d(?:-\d){1,4}\)", p)]}


def _lineups(data: dict) -> list[dict]:
    """段落里可能有好几行（标题 + 两队阵容），逐行解析。"""
    lines = [ln_ for p in data.get("paras", []) for ln_ in p.split("\n") if ln_.strip()]
    return [x for x in (parse_lineup_line(s) for s in lines) if x]


def _read_cache(path: Path) -> dict | None:
    """缓存读不出来（另一个进程正写到一半、文件坏了）就当没有，重新抓。"""
    try:
        return json.loads(path.read_text("utf-8")) if path.exists() else None
    except (OSError, ValueError):
        return None


def _write_cache(path: Path, data: dict) -> None:
    """先写临时文件再改名：并发抓取时别人不会读到写了一半的文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    os.replace(tmp, path)


def fetch_lineups(league: str, home: str, away: str, match_date: date, cache_dir: str | Path, getter=None,
                  pause: float = 0.5, retry_missing: bool = False) -> dict | None:
    """一场比赛的两队预计首发：{'date': 文章日期, 'home': {...}, 'away': {...}}；取不到返回 None。
    retry_missing：缓存里记着“没找到”的也重新抓（实盘里文章可能后来才发）。"""
    url = article_url(league, home, away, match_date)
    cache = Path(cache_dir) / (hashlib.sha256(url.encode()).hexdigest()[:20] + ".json")
    data = _read_cache(cache)
    if data is not None and retry_missing and len(_lineups(data)) < 2:
        data = None
    if data is None:
        if getter is None:
            import requests

            time.sleep(pause)
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131 Safari/537.36"},
                                 timeout=30)
            except Exception:  # noqa: BLE001
                return None
            data = parse_article(r.text) if r.status_code == 200 else {"date": None, "paras": [], "status": r.status_code}
        else:
            data = getter(url)
        _write_cache(cache, data)
    lineups = _lineups(data)
    if len(lineups) < 2:
        return None
    m = TeamMapper([home, away])
    out = {"date": data.get("date"), "source": url, "official": False}
    for lu in lineups:
        side = m.map(lu["team"])
        key = "home" if side == home else "away" if side == away else None
        if key and key not in out:
            out[key] = lu
    if "home" not in out or "away" not in out:
        if len(lineups) != 2:
            return None  # 一篇里好几场（整轮汇总）又对不上队名，宁可不要
        out["home"], out["away"] = lineups[0], lineups[1]  # 这场专门的文章，队名写法不同：按出现顺序先主后客
    return out


def _get(url: str, pause: float = 0.3):
    import requests

    time.sleep(pause)
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131 Safari/537.36"}, timeout=25)
    except Exception:  # noqa: BLE001
        return None
    return r.text if r.status_code == 200 else None


_SEARCH_LOCK = threading.Lock()
_SEARCH_LAST = [0.0]
SEARCH_GAP = 1.5  # 秒：并发抓取时，新闻搜索本身排队，别把搜索引擎打到限流


def _search_throttle() -> None:
    with _SEARCH_LOCK:
        wait = _SEARCH_LAST[0] + SEARCH_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _SEARCH_LAST[0] = time.time()


def _words(team: str) -> set[str]:
    return {w for w in slug(team).split("-") if len(w) > 2} or {slug(team)}


def search_lineups(league: str, home: str, away: str, match_date: date, cache_dir: str | Path, search=None,
                   max_articles: int = 4, getter=None, retry_missing: bool = False,
                   official_only: bool = False) -> dict | None:
    """sportal 没有这场时，用新闻搜索（Bing News）找“probabili formazioni / formazioni ufficiali”文章，逐篇试着解析。
    官方首发（formazioni ufficiali）优先于预计首发。结果按比赛缓存。
    official_only=True：开球前一小时内专门找官方首发（标题里有 ufficiali 的文章），找到之前每次都重新搜，不用“没找到”的缓存。"""
    key = f"search|{league}|{home}|{away}|{match_date.isoformat()}" + ("|official" if official_only else "")
    cache = Path(cache_dir) / (hashlib.sha256(key.encode()).hexdigest()[:20] + ".json")
    data = _read_cache(cache)
    if official_only and data is not None and not data.get("articles"):
        data = None
    # 旧版缓存没记搜索结果条数：当时搜索出错（被限流）也会记成“没找到”，这种重搜一次
    if data is not None and not data.get("articles") and (retry_missing or "n_items" not in data):
        data = None
    if data is None:
        from .rss import bing_news_search

        try:
            _search_throttle()
            items = (search or bing_news_search)(f"{home} {away} formazioni" + (" ufficiali" if official_only else ""))
        except Exception:  # noqa: BLE001 —— 搜索出错不缓存，下次再试
            return None
        if not items:
            return None  # 一条结果都没有多半是被限流，也不缓存
        hw, aw = _words(home), _words(away)
        cands = []
        for it in items:
            words = set(slug(it.get("title", "")).split("-"))
            if not any(w.startswith("formazion") for w in words) or not (hw & words) or not (aw & words):
                continue
            pub = it.get("published_at")
            if pub is not None and abs((pub.date() - match_date).days) > 3:
                continue  # 别的回合的同名对阵
            is_official = any(w.startswith("ufficial") for w in words)
            if official_only and not is_official:
                continue
            cands.append((0 if is_official else 1, it))
        data = {"articles": [], "n_items": len(items)}
        for _, it in sorted(cands, key=lambda x: x[0])[:max_articles]:
            page = (getter or _get)(it["url"])
            if not page:
                continue
            art = parse_article(page)
            pub = it.get("published_at")
            art.update({"url": it["url"], "title": it.get("title", ""),
                        "published": pub.isoformat() if pub is not None else None,
                        "official": any(w.startswith("ufficial") for w in slug(it.get("title", "")).split("-"))})
            if len(_lineups(art)) >= 2:
                data["articles"].append(art)
                break
        _write_cache(cache, data)
    for art in data.get("articles", []):
        lineups = _lineups(art)
        if len(lineups) < 2:
            continue
        m = TeamMapper([home, away])
        # 发布日期优先用新闻源给的时间（正文里抓到的日期可能是文中提到的别的日子）
        day = (art.get("published") or "")[:10] or art.get("date")
        out = {"date": day, "source": art.get("url"), "official": art.get("official", False)}
        for lu in lineups:
            side = m.map(lu["team"])
            k2 = "home" if side == home else "away" if side == away else None
            if k2 and k2 not in out:
                out[k2] = lu
        if "home" in out and "away" in out:
            return out
    return None


def get_lineups(league: str, home: str, away: str, match_date: date, cache_dir: str | Path,
                retry_missing: bool = False) -> dict | None:
    """先试 sportal（网址可拼），再试新闻搜索。"""
    return (fetch_lineups(league, home, away, match_date, cache_dir, retry_missing=retry_missing)
            or search_lineups(league, home, away, match_date, cache_dir, retry_missing=retry_missing))


def official_lineups(league: str, home: str, away: str, match_date: date, cache_dir: str | Path, search=None,
                     getter=None) -> dict | None:
    """官方首发（开球前约 1 小时公布）：新闻搜索“主队 客队 formazioni ufficiali”，只认标题里有 ufficiali 的文章。"""
    out = search_lineups(league, home, away, match_date, cache_dir, search=search, getter=getter, official_only=True)
    return out if out and out.get("official") else None


def pre_match_xi(lu: dict | None, side: str, match_date: date) -> str | None:
    """本场的预计首发，只在比赛日之前发布、且不是官方首发（官方首发开赛前 1 小时才出）时才给 AI，回测里不能偷看。"""
    if not lu or lu.get("official") or not lu.get("date") or lu["date"] >= match_date.isoformat():
        return None
    return ", ".join(f"{n} ({p})" for n, p in lu[side]["players"])


def needed_matches(history: pd.DataFrame, league: str, fixtures: list[tuple[str, str, date]],
                   lookback: int = 6) -> list[tuple[str, str, date]]:
    """建名单要用到的所有比赛：每场比赛本身（本场预计首发）+ 两队各自之前 lookback 场。"""
    h = history[history["league"] == league].sort_values("date")
    need = set()
    for home, away, day in fixtures:
        need.add((home, away, day))
        before = h[h["date"].dt.date < day]
        for team in (home, away):
            for g in before[(before["home"] == team) | (before["away"] == team)].tail(lookback).itertuples():
                need.add((g.home, g.away, g.date.date()))
    return sorted(need, key=lambda x: (x[2], x[0]))


def prefetch_lineups(history: pd.DataFrame, league: str, fixtures: list[tuple[str, str, date]], cache_dir: str | Path,
                     lookback: int = 6, workers: int = 6, log=None) -> dict:
    """并发把要用的阵容文章先抓进缓存（逐场串行太慢：每场要试 sportal、搜新闻、再开 1～4 篇文章）。"""
    need = needed_matches(history, league, fixtures, lookback)
    t0 = time.time()

    def one(m):
        try:
            return get_lineups(league, m[0], m[1], m[2], cache_dir) is not None
        except Exception:  # noqa: BLE001
            return False

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        found = list(ex.map(one, need))
    stats = {"matches": len(need), "found": int(sum(found)), "secs": round(time.time() - t0)}
    if log:
        log(f"阵容文章：要用 {stats['matches']} 场，找到 {stats['found']} 场（{stats['secs']} 秒）")
    return stats


def news_rosters(history: pd.DataFrame, league: str, teams: list[str], before: date, cache_dir: str | Path,
                 lookback: int = 6, getter=None) -> dict[str, dict]:
    """每队最近 lookback 场（before 之前）的预计首发 → {球队: {'n': 场数, 'players': [(名字, 位置, 次数)], 'coach': …}}。"""
    h = history[(history["league"] == league) & (history["date"].dt.date < before)].sort_values("date")
    out = {}
    for team in teams:
        games = h[(h["home"] == team) | (h["away"] == team)].tail(lookback)
        starts: dict[str, list[int]] = defaultdict(list)  # 在第几篇（按时间先后）里首发
        pos: dict[str, Counter] = defaultdict(Counter)
        shown: dict[str, Counter] = defaultdict(Counter)  # 同一个人在不同文章里的写法（带不带重音、名字缩写）
        n, coach = 0, None
        for g in games.itertuples():
            lu = fetch_lineups(league, g.home, g.away, g.date.date(), cache_dir, getter) if getter else \
                get_lineups(league, g.home, g.away, g.date.date(), cache_dir)
            if not lu:
                continue
            side = lu["home"] if g.home == team else lu["away"]
            coach = side.get("coach") or coach
            for name, p in side["players"]:
                k = _name_key(name)
                starts[k].append(n)
                pos[k][p] += 1
                shown[k][name] += 1
            n += 1
        if n:
            starts, pos, shown = _merge_initials(starts, pos, shown)
            order = sorted(starts, key=lambda k: (-len(starts[k]), -max(starts[k])))
            # (名字, 位置, 首发次数, 最近连续几场没首发)
            out[team] = {"n": n, "coach": coach,
                         "players": [(shown[k].most_common(1)[0][0], pos[k].most_common(1)[0][0], len(starts[k]),
                                      n - 1 - max(starts[k])) for k in order]}
    return out


def _name_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace(".", " ")
    return " ".join(s.split())


def _merge_initials(starts: dict, pos: dict, shown: dict):
    """同一人的几种写法并成一个：“F. Stankovic”并进“Stankovic”，“Gonçalo Ramos”和“Ramos”并在一起。
    只在这个姓只有一种带名写法时合并（同姓的两个人靠名字或缩写区分，不能乱并）。"""
    by_surname: dict[str, list[str]] = defaultdict(list)
    for k in starts:
        parts = k.split()
        if len(parts) >= 2:
            by_surname[parts[-1] if len(parts[0]) > 1 else " ".join(parts[1:])].append(k)
    for surname, variants in by_surname.items():
        if surname in starts and len(variants) == 1:
            v = variants[0]
            starts[surname] = sorted(set(starts[surname]) | set(starts.pop(v)))
            pos[surname].update(pos.pop(v))
            shown[surname].update(shown.pop(v))
    return starts, pos, shown


def roster_text(roster: dict | None, squad: list[str] | None = None) -> list[str]:
    """给 LLM 的名单：新闻里的首发次数，再附上一线队名单里其余的人。
    例如 'Perilli GK 9/10'；'Gabbia DEF 6/10, not in last 3' = 10 场里首发 6 场、但最近 3 场都没首发
    （多半是伤停：只看最近几场会把他误当成轮换球员）。"""
    lines = []
    if roster:
        for name, p, c, *rest in roster["players"]:
            missed = rest[0] if rest else 0
            note = f", not in last {missed}" if missed >= 1 and c >= 2 else ""
            lines.append(f"{name} {p} {c}/{roster['n']}{note}")
    if squad:
        seen = {_name_key(pl[0]).split()[-1] for pl in (roster or {}).get("players", []) if _name_key(pl[0])}
        lines += [n for n in squad if _name_key(n) and _name_key(n).split()[-1] not in seen]
    return lines


ROSTER_LOOKBACK = 10  # 名单回看场数：只看最近 6 场时，刚伤愈或刚受伤的主力会被当成轮换球员


__all__ = ["get_lineups", "search_lineups", "article_url", "parse_lineup_line", "parse_article", "fetch_lineups",
           "news_rosters", "roster_text", "slug", "pre_match_xi", "needed_matches", "prefetch_lineups", "ROSTER_LOOKBACK"]
