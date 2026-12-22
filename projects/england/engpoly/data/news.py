"""新闻采集：Google News RSS 搜索、BBC / Sky 足球 RSS、The Guardian Open Platform。

只做采集、清洗、去重、按球队过滤；抽取交给 engpoly.ai。
"""
from __future__ import annotations

import difflib
import hashlib
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus, urlparse, urlunparse

import pandas as pd
from bs4 import BeautifulSoup

from engpoly.storage import DB, utcnow_iso
from engpoly.utils.http import get_json, get_text
from engpoly.utils.teams import TeamResolver, normalize

log = logging.getLogger(__name__)

GOOGLE_NEWS = "https://news.google.com/rss/search?q={q}&hl=en-GB&gl=GB&ceid=GB:en"
BING_NEWS = "https://www.bing.com/news/search?q={q}&format=rss&setlang=en-GB&cc=GB"
GUARDIAN = "https://content.guardianapis.com/search"


@dataclass
class Article:
    source: str
    url: str
    title: str
    summary: str
    published_utc: datetime
    body: str = ""

    def key(self, team: str) -> str:
        """同一篇文章可能同时属于两支球队，所以主键带上球队。"""
        return hashlib.sha1(f"{canonical_url(self.url)}|{team}".encode("utf-8")).hexdigest()[:20]


def canonical_url(url: str) -> str:
    p = urlparse(url)
    return urlunparse((p.scheme, p.netloc.lower(), p.path.rstrip("/"), "", "", ""))


def strip_html(html: str) -> str:
    if not html:
        return ""
    return re.sub(r"\s+", " ", BeautifulSoup(html, "lxml").get_text(" ")).strip()


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = parsedate_to_datetime(s)
    except (TypeError, ValueError):
        try:
            d = pd.Timestamp(s).to_pydatetime()
        except Exception:
            return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc)


def parse_rss(xml_text: str, source: str) -> list[Article]:
    out: list[Article] = []
    try:
        root = ET.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)
    except ET.ParseError as exc:
        log.warning("RSS 解析失败 %s：%s", source, exc)
        return out
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    items = root.findall(".//item") or root.findall(".//atom:entry", ns)
    for it in items:
        title = (it.findtext("title") or it.findtext("atom:title", default="", namespaces=ns) or "").strip()
        link = (it.findtext("link") or "").strip()
        if not link:
            le = it.find("atom:link", ns)
            link = le.get("href") if le is not None else ""
        desc = it.findtext("description") or it.findtext("atom:summary", default="", namespaces=ns) or ""
        pub = _parse_date(it.findtext("pubDate") or it.findtext("atom:updated", default=None, namespaces=ns))
        src = source
        src_el = it.find("source")
        if src_el is not None and src_el.text:
            src = f"{source}:{src_el.text.strip()}"
        if title and link and pub:
            out.append(Article(source=src, url=link, title=title, summary=strip_html(desc), published_utc=pub))
    return out


def google_news(query: str) -> list[Article]:
    return parse_rss(get_text(GOOGLE_NEWS.format(q=quote_plus(query))), "google_news")


def bing_news(query: str) -> list[Article]:
    """Bing 新闻 RSS：链接里带原文地址（url 参数），可以直接抓正文；Google News 的链接是加密跳转，抓不到。"""
    from urllib.parse import parse_qs

    arts = parse_rss(get_text(BING_NEWS.format(q=quote_plus(query))), "bing_news")
    for a in arts:
        real = parse_qs(urlparse(a.url).query).get("url")
        if real:
            a.url = real[0]
        host = urlparse(a.url).netloc.replace("www.", "")
        a.source = f"bing:{host}" if host else a.source
    return arts


def _priority(a: Article, names: list[str]) -> tuple:
    t = f"{a.title} {a.summary}".lower()
    kw = any(k in t for k in ("team news", "injur", "predicted", "preview", "suspend", "fitness", "lineup", "line-up",
                              "ruled out", "doubt", "press conference"))
    both = sum(1 for n in names if n.lower() in t)
    return (kw, both, a.published_utc)


def collect_match_news(home: str, away: str, resolver: TeamResolver, cfg: dict,
                       kickoff: datetime | None = None) -> dict[str, list[Article]]:
    """按场搜新闻（英冠没有结构化伤病数据时的主要来源）：针对这场比赛和两队各自的伤病新闻搜索，
    取最相关的几篇并抓取正文，返回 {球队: 文章列表}（同时提到两队的文章两队都有）。"""
    days = int(cfg.get("lookback_days", 7))
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    end = kickoff or now + timedelta(days=7)

    def long_name(team: str) -> str:
        al = resolver.aliases(team)
        plain = [a for a in al if not re.search(r"\b(A?FC)$", a)] or al
        return max(plain, key=len)

    hn, an = long_name(home), long_name(away)
    queries = [f"{hn} vs {an} team news", f"{hn} injury news", f"{an} injury news"]
    arts: list[Article] = []
    for q in queries:
        try:
            arts += bing_news(q)
        except Exception as exc:
            log.warning("Bing 新闻失败（%s）：%s", q, exc)
    arts = [a for a in arts if cutoff <= a.published_utc <= end]
    arts = dedupe(arts)
    out: dict[str, list[Article]] = {home: [], away: []}
    per_team = int(cfg.get("max_articles_per_match_team", 4))
    for team in (home, away):
        aliases = resolver.aliases(team)
        mine = [a for a in arts if mentions_team(f"{a.title} {a.summary}", aliases)]
        mine.sort(key=lambda a: _priority(a, [hn, an]), reverse=True)
        out[team] = mine[:per_team]
    if not cfg.get("match_fetch_full_text", True):
        return out
    fetched: dict[str, str] = {}
    for team in (home, away):
        for a in out[team]:
            if a.url not in fetched:
                fetched[a.url] = fetch_full_text(a.url)
            a.body = a.body or fetched[a.url]
    return out


def rss_feed(url: str) -> list[Article]:
    host = urlparse(url).netloc.replace("www.", "")
    return parse_rss(get_text(url), host)


def guardian(query: str, api_key: str, days: int = 7) -> list[Article]:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    data = get_json(GUARDIAN, params={"q": query, "section": "football", "from-date": since, "order-by": "newest",
                                      "page-size": 20, "show-fields": "trailText,bodyText", "api-key": api_key})
    out = []
    for r in (data.get("response") or {}).get("results", []):
        f = r.get("fields") or {}
        pub = _parse_date(r.get("webPublicationDate"))
        if pub is None:
            continue
        out.append(Article(source="guardian", url=r.get("webUrl", ""), title=r.get("webTitle", ""),
                           summary=strip_html(f.get("trailText", "")), published_utc=pub,
                           body=(f.get("bodyText") or "")[:12000]))
    return out


def fetch_full_text(url: str) -> str:
    """可选：抓取原文正文（只取 <p>）。请遵守各网站条款；Google News 链接是跳转链接，通常抓不到。"""
    try:
        html = get_text(url, timeout=20)
    except Exception:
        return ""
    soup = BeautifulSoup(html, "lxml")
    paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = " ".join(p for p in paras if len(p) > 40)
    return text[:12000]


def mentions_team(text: str, aliases: list[str]) -> bool:
    t = f" {normalize(text)} "
    return any(f" {normalize(a)} " in t for a in aliases if normalize(a))


def dedupe(articles: list[Article]) -> list[Article]:
    seen_urls: set[str] = set()
    titles: list[str] = []
    out: list[Article] = []
    for a in sorted(articles, key=lambda x: x.published_utc, reverse=True):
        cu = canonical_url(a.url)
        if cu in seen_urls:
            continue
        nt = normalize(a.title)
        if any(difflib.SequenceMatcher(None, nt, t).ratio() > 0.9 for t in titles):
            continue
        seen_urls.add(cu)
        titles.append(nt)
        out.append(a)
    return out


def collect_team_news(team: str, resolver: TeamResolver, cfg: dict, guardian_key: str | None,
                      feed_cache: dict[str, list[Article]] | None = None) -> list[Article]:
    """cfg = config.yaml 的 news 段。feed_cache 让多个球队共用同一批 RSS。"""
    days = int(cfg.get("lookback_days", 7))
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    aliases = resolver.aliases(team)
    plain = [a for a in aliases if not re.search(r"\b(A?FC)$", a)] or aliases
    long_name = max(plain, key=len)  # 搜索用不带 FC 的最长写法，如 "Nottingham Forest"
    arts: list[Article] = []
    if cfg.get("google_news", True):
        q = f'"{long_name}" (injury OR "team news" OR "press conference" OR suspended OR fitness)'
        try:
            arts += google_news(q)
        except Exception as exc:
            log.warning("Google News 失败 %s：%s", team, exc)
    for url in cfg.get("rss_feeds", []) or []:
        if feed_cache is not None and url in feed_cache:
            feed = feed_cache[url]
        else:
            try:
                feed = rss_feed(url)
            except Exception as exc:
                log.warning("RSS 失败 %s：%s", url, exc)
                feed = []
            if feed_cache is not None:
                feed_cache[url] = feed
        arts += [a for a in feed if mentions_team(f"{a.title} {a.summary}", aliases)]
    if cfg.get("guardian", True) and guardian_key:
        try:
            arts += guardian(f'"{long_name}"', guardian_key, days)
        except Exception as exc:
            log.warning("Guardian 失败 %s：%s", team, exc)
    arts = [a for a in arts if a.published_utc >= cutoff]
    arts = [a for a in arts if mentions_team(f"{a.title} {a.summary} {a.body[:3000]}", aliases)]
    arts = dedupe(arts)[: int(cfg.get("max_articles_per_team", 8))]
    if cfg.get("fetch_full_text", False):
        for a in arts:
            if not a.body and "news.google.com" not in a.url:
                a.body = fetch_full_text(a.url)
    return arts


def store_articles(db: DB, team: str, league: str, arts: list[Article]) -> None:
    db.insert_rows("news_items", [{
        "id": a.key(team), "team": team, "league": league, "source": a.source, "url": a.url, "title": a.title,
        "summary": a.summary, "body": a.body, "published_utc": a.published_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fetched_utc": utcnow_iso()} for a in arts])
