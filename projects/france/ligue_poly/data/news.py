"""新闻采集：RSS / Atom（标准库解析，无需 feedparser）+ Google News RSS 检索。

- 只取标题和摘要（很多法媒正文需要订阅，Google News 链接也需要跳转）。
- 预筛：必须提到至少一支关注球队，且命中伤停/阵容类关键词，才送给大模型，节省免费额度。
"""
from __future__ import annotations

import hashlib
import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, quote_plus, urlsplit, urlunsplit

import requests

from ..teams import find_teams_in_text, normalize_text

log = logging.getLogger(__name__)

UA = "Mozilla/5.0 (compatible; ligue-poly/1.0; +https://github.com/)"

KEYWORDS = [
    "bless", "forfait", "incertain", "suspen", "absent", "absence", "indisponible", "infirmerie", "touche", "touché",
    "lesion", "lésion", "entorse", "ischio", "cuisse", "mollet", "genou", "cheville", "adducteur", "commotion",
    "operation", "opéré", "rechute", "reprise", "retour", "groupe", "convoque", "convoqué", "liste", "compo",
    "titulaire", "remplacant", "remplaçant", "rotation", "turnover", "menage", "ménagé", "repos",
    "conference de presse", "conférence de presse", "entraineur", "entraîneur", "limoge", "limogé", "nomme", "nommé",
    "interim", "intérim", "vestiaire", "crise", "tension", "dncg", "sanction", "commission de discipline",
    "carton rouge", "expulse", "expulsé", "avertissement", "huis clos", "intemperie", "intempérie", "neige",
    "terrain gele", "terrain gelé", "report", "reporté", "deplacement", "déplacement",
    "composition", "compos probables", "onze", "equipe probable", "équipe probable",
    # 英文来源（Sports Mole 等赛前"team news"与预测首发）
    "injur", "doubt", "ruled out", "sidelined", "team news", "line-up", "lineup", "predicted", "fitness",
    "suspended", "squad", "will miss", "misses",
]

DEFAULT_FEEDS = [
    "http://rss.maxifoot.com/football-general.xml",
    "http://rss.maxifoot.com/football-psg.xml",
    "http://rss.maxifoot.com/football-om.xml",
    "http://rss.maxifoot.com/football-ol.xml",
]

GOOGLE_NEWS_TERMS = '(blessure OR blessé OR forfait OR incertain OR suspendu OR absent OR groupe OR "conférence de presse")'


@dataclass
class Article:
    url: str
    title: str
    summary: str
    source: str
    published: datetime | None
    teams: set = field(default_factory=set)
    body: str = ""  # 正文（抓取成功时），给大模型读、也用来核对证据

    @property
    def id(self) -> str:
        return hashlib.sha1(normalize_url(self.url).encode()).hexdigest()[:16]

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.summary}\n{self.body}".strip()


def normalize_url(url: str) -> str:
    p = urlsplit(url or "")
    return urlunsplit((p.scheme, p.netloc.lower(), p.path.rstrip("/"), "", ""))


def _strip_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def parse_feed(xml_bytes: bytes, source: str = "") -> list[Article]:
    """解析 RSS 2.0 或 Atom。"""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        log.warning("feed parse error %s: %s", source, e)
        return []
    out = []
    ns_atom = "{http://www.w3.org/2005/Atom}"
    items = root.findall(".//item")
    if items:
        for it in items:
            title = _strip_html(it.findtext("title") or "")
            link = unwrap_link((it.findtext("link") or "").strip())
            desc = _strip_html(it.findtext("description") or "")
            pub = _parse_date(it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date"))
            src_el = it.find("source")
            src = (src_el.text or "").strip() if src_el is not None and src_el.text else source
            if title and link:
                out.append(Article(link, title, desc, src, pub))
    else:
        for en in root.findall(f"{ns_atom}entry"):
            title = _strip_html(en.findtext(f"{ns_atom}title") or "")
            link_el = en.find(f"{ns_atom}link")
            link = link_el.get("href", "") if link_el is not None else ""
            desc = _strip_html(en.findtext(f"{ns_atom}summary") or en.findtext(f"{ns_atom}content") or "")
            pub = _parse_date(en.findtext(f"{ns_atom}updated") or en.findtext(f"{ns_atom}published"))
            if title and link:
                out.append(Article(link, title, desc, source, pub))
    return out


def google_news_url(query: str, hl: str = "fr", gl: str = "FR") -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(query)}&hl={hl}&gl={gl}&ceid={gl}:{hl}"


def bing_news_url(query: str, mkt: str = "fr-FR") -> str:
    """Bing 新闻 RSS（无需 key，国内一般可以访问）。按时间排序：不加的话默认按相关度，常常只给出两周前的旧闻。"""
    return (f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss&setlang=fr&cc=FR&mkt={mkt}"
            "&qft=sortbydate%3d%221%22")


def team_query(team_label: str, lookback_days: int = 2) -> str:
    return f'"{team_label}" {GOOGLE_NEWS_TERMS} when:{lookback_days}d'


BING_TERMS = "(blessure OR blessé OR forfait OR incertain OR suspendu OR absent OR groupe)"
# 每队两条检索：①伤停；②大名单、赛前发布会、首发预测（赛前一两天最及时的三类消息）
BING_TEAM_TERMS = ("(blessure OR blessé OR forfait OR incertain OR suspendu OR absent OR infirmerie)",
                   '(groupe OR convoqués OR "conférence de presse" OR "compo probable" OR "composition probable")')


def bing_team_query(team_label: str, terms: str = BING_TERMS) -> str:
    return f'"{team_label}" {terms}'


def unwrap_link(url: str) -> str:
    """Bing 新闻链接是跳转地址（apiclick.aspx?...&url=真实地址），取出真实地址便于去重和判断来源。"""
    p = urlsplit(url or "")
    if "bing.com" in p.netloc and "apiclick" in p.path:
        real = parse_qs(p.query).get("url")
        if real:
            return real[0]
    return url


class FeedResult(list):
    """fetch_feed 的返回值：就是文章列表；请求失败时为空列表并带 .error（collect 据此统计失败的源）。"""

    error: str | None = None


def fetch_feed(url: str, timeout: int = 20, session=None) -> list[Article]:
    s = session or requests
    try:
        r = s.get(url, timeout=timeout, headers={"User-Agent": UA})
        r.raise_for_status()
    except requests.RequestException as e:
        log.warning("feed failed %s: %s", url, e)
        out = FeedResult()
        out.error = str(e)[:200]
        return out
    host = urlsplit(url).netloc
    return FeedResult(parse_feed(r.content, source=host))


def keyword_hit(text: str) -> bool:
    t = normalize_text(text)
    return any(normalize_text(k) in t for k in KEYWORDS)


def search_urls(team_labels: dict[str, str], engine: str = "bing", lookback_hours: int = 48) -> list[tuple[str, str]]:
    """每队一个检索式 + LFP 纪律类检索。返回 [(url, 对应标准队名或 '')]。"""
    days = max(1, lookback_hours // 24)
    out = []
    if engine == "google":
        out += [(google_news_url(team_query(lbl, days)), canon) for canon, lbl in team_labels.items()]
        out.append((google_news_url(f'"commission de discipline" (Ligue 1 OR Ligue 2) suspension when:{max(days, 3)}d'), ""))
        out.append((google_news_url(f'"menacés de suspension" (Ligue 1 OR Ligue 2) when:{max(days, 7)}d'), ""))
        out.append((google_news_url(f'("compos probables" OR "composition probable") (Ligue 1 OR Ligue 2) when:{max(days, 3)}d'), ""))
    elif engine == "bing":
        out += [(bing_news_url(bing_team_query(lbl, t)), canon) for canon, lbl in team_labels.items()
                for t in BING_TEAM_TERMS]
        out.append((bing_news_url('"commission de discipline" LFP suspension'), ""))
        out.append((bing_news_url('"menacés de suspension" Ligue 1'), ""))
        # 首发预测（各大媒体赛前都会发"compos probables"）
        out.append((bing_news_url('"compos probables" Ligue 1'), ""))
        out.append((bing_news_url('"compos probables" Ligue 2'), ""))
        out.append((bing_news_url('"composition probable" Ligue 1'), ""))
    return out


def collect(feeds: list[str], team_labels: dict[str, str] | None = None, lookback_hours: int = 48,
            watch_teams: set | None = None, google_news: bool = True, session=None,
            search_engine: str | None = None, workers: int = 8, deadline: float | None = None,
            stats: dict | None = None) -> list[Article]:
    """抓取并预筛新闻。team_labels: {标准队名: 用于检索的法语队名}，如 {'Marseille': 'OM'}。

    search_engine：'bing'（默认，国内一般可访问）、'google'（需要能访问 Google）、'none'。
    workers 个源并发抓取；deadline（time.monotonic() 时刻）到了还没返回的源放弃（审计 P1-5：以前约 100 个请求顺序抓、
    各 20 秒超时，而且不计入新闻预算）。stats（可选）填入 feeds / feeds_failed / feeds_timeout / seconds。
    结果仍按源的原顺序合并去重（与顺序抓取时相同）。
    """
    from ..deadline import run_bounded

    since = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    engine = search_engine or ("google" if google_news else "none")
    targets = [(u, "") for u in feeds]
    if team_labels and engine in ("bing", "google"):
        targets += search_urls(team_labels, engine, lookback_hours)
    res = run_bounded(lambda t: fetch_feed(t[0], session=session), targets, workers=workers, deadline=deadline,
                      name="feeds")
    got = {t[0]: (v if e is None else None) for t, v, e in res.results}
    failed = sum(1 for v in got.values() if v is None or getattr(v, "error", None))
    if stats is not None:
        stats.update(feeds=len(targets), feeds_failed=failed, feeds_timeout=len(res.pending) + len(res.abandoned),
                     seconds=res.seconds)
    if res.timed_out:
        log.warning("新闻源：%d 个到截止时间还没返回，本轮放弃", len(res.pending) + len(res.abandoned))
    seen_urls, seen_titles, out = set(), set(), []
    for url, query_team in targets:
        for a in got.get(url) or []:
            if a.published and a.published < since:
                continue
            nu, nt = normalize_url(a.url), normalize_text(a.title)
            if nu in seen_urls or nt in seen_titles:
                continue
            seen_urls.add(nu)
            seen_titles.add(nt)
            a.teams = find_teams_in_text(a.text, watch_teams)
            if not a.teams and query_team:
                # 检索式本身已按球队过滤：文中没识别出时，用检索的球队兜底
                a.teams = {query_team}
            if a.teams and keyword_hit(a.text):
                out.append(a)
    log.info("news: %d relevant articles", len(out))
    return out


# ---------------- 正文抓取 ----------------
ARTICLE_UA = "Mozilla/5.0 (compatible; ligue-poly/1.0; personal research)"


def _ld_article_body(soup) -> str:
    import json as _json

    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = _json.loads(tag.string or tag.get_text() or "")
        except (ValueError, TypeError):
            continue
        stack = [data]
        while stack:
            obj = stack.pop()
            if isinstance(obj, list):
                stack.extend(obj)
            elif isinstance(obj, dict):
                body = obj.get("articleBody")
                if isinstance(body, str) and len(body) > 200:
                    return body
                stack.extend(v for v in obj.values() if isinstance(v, (list, dict)))
    return ""


def extract_main_text(html_text: str, max_chars: int = 8000) -> str:
    """网页 → 正文：优先 JSON-LD 的 articleBody，其次 <article> 里的段落和列表（首发名单常在列表里）。"""
    try:
        from bs4 import BeautifulSoup
    except ImportError:  # 没装 bs4 时退化为正则
        ps = re.findall(r"<p[^>]*>(.*?)</p>", html_text or "", re.S)
        return _strip_html(" ".join(ps))[:max_chars]
    soup = BeautifulSoup(html_text or "", "lxml")
    body = _ld_article_body(soup)
    if len(body) >= 400:
        return re.sub(r"\s+", " ", html.unescape(body)).strip()[:max_chars]
    for t in soup(["script", "style", "nav", "footer", "aside", "form", "noscript", "header"]):
        t.decompose()
    roots = soup.find_all("article") or [soup.find("main") or soup.body or soup]
    root = max(roots, key=lambda r: len(r.get_text(" ", strip=True)))
    parts = [el.get_text(" ", strip=True) for el in root.find_all(["p", "li", "h2", "h3"])]
    text = " ".join(x for x in parts if len(x) > 2)
    if len(text) < len(body):
        text = body
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def fetch_article_text(url: str, session: requests.Session | None = None, timeout: int = 15,
                       max_chars: int = 8000) -> str:
    """抓取文章正文；被拒绝（付费墙、403 等）就返回空串，只用 RSS 摘要。不做任何绕过。"""
    s = session or requests.Session()
    try:
        r = s.get(url, headers={"User-Agent": ARTICLE_UA, "Accept-Language": "fr-FR,fr;q=0.9"}, timeout=timeout)
    except requests.RequestException as e:
        log.debug("article fetch failed %s: %s", url, e)
        return ""
    if r.status_code != 200 or "html" not in (r.headers.get("content-type") or "html"):
        return ""
    return extract_main_text(r.text, max_chars)


def fill_bodies(articles: list, max_articles: int = 150, delay: float = 0.3, workers: int = 1,
                deadline: float | None = None, stats: dict | None = None) -> int:
    """给文章补正文（同一域名的请求串行、之间稍作停顿；不同域名并发 workers 个）。返回成功条数。

    deadline（time.monotonic() 时刻）到了就不再等：没抓到正文的文章只用 RSS 摘要。stats（可选）填入
    tried / timeout / seconds。"""
    import threading

    from ..deadline import run_bounded

    todo = [a for a in articles[:max_articles] if not a.body]
    locks: dict = {}
    last: dict = {}
    guard = threading.Lock()
    local = threading.local()

    def one(a):
        host = urlsplit(a.url).netloc
        with guard:
            lk = locks.setdefault(host, threading.Lock())
        with lk:  # 同一域名串行，保持礼貌间隔
            wait = delay - (time.time() - last.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            if not hasattr(local, "s"):
                local.s = requests.Session()
            body = fetch_article_text(a.url, local.s)
            last[host] = time.time()
        return body

    res = run_bounded(one, todo, workers=workers, deadline=deadline, name="bodies")
    ok = 0
    for a, body, e in res.results:
        if e is None and body:
            a.body = body
            ok += 1
    if stats is not None:
        stats.update(tried=len(todo), timeout=len(res.pending) + len(res.abandoned), seconds=res.seconds)
    return ok
