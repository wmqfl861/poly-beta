"""新闻采集：RSS / Atom 解析（只用标准库）、关键词预过滤、去重。

默认用 Google News RSS 按球队检索（无需维护各媒体的 RSS 地址），
你也可以把常看的意大利媒体 RSS 地址加进 extra_feeds。
"""
from __future__ import annotations

import difflib
import email.utils
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from urllib.parse import quote_plus

import requests

KEYWORDS = [
    # 意大利语
    "infortun", "lesion", "stiramento", "distorsion", "affaticament", "risentiment", "frattura",
    "squalific", "diffidat", "non convocat", "convocat", "rientr", "recuperat", "a disposizione",
    "in dubbio", "da valutare", "provino", "probabil", "formazion", "titolar", "panchina",
    "ballottaggio", "turnover", "esoner", "nuovo allenatore", "febbre", "influenza", "ko", "out",
    # 英语
    "injur", "suspend", "doubt", "fitness", "line-up", "lineup", "sacked", "ruled out",
]


def google_news_rss_url(query: str, lang: str = "it", country: str = "IT") -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(query)}&hl={lang}&gl={country}&ceid={country}:{lang}"


def team_query(team_aliases: list[str], extra: str = "infortunio OR squalificato OR formazione OR convocati") -> str:
    names = " OR ".join(f'"{a}"' for a in team_aliases)
    return f"({names}) ({extra}) when:2d"


def _parse_date(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


_TAG = re.compile(r"<[^>]+>")


def parse_feed(xml_text: str, source: str = "") -> list[dict]:
    root = ET.fromstring(xml_text)
    items = []
    for it in root.iter("item"):  # RSS 2.0
        items.append(
            {
                "title": (it.findtext("title") or "").strip(),
                "url": (it.findtext("link") or "").strip(),
                "summary": _TAG.sub("", it.findtext("description") or "").strip(),
                "published_at": _parse_date(it.findtext("pubDate")),
                "source": (it.findtext("source") or source).strip(),
            }
        )
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for it in root.iter("{http://www.w3.org/2005/Atom}entry"):  # Atom
        link = it.find("a:link", ns)
        items.append(
            {
                "title": (it.findtext("a:title", default="", namespaces=ns)).strip(),
                "url": link.get("href", "") if link is not None else "",
                "summary": _TAG.sub("", it.findtext("a:summary", default="", namespaces=ns)).strip(),
                "published_at": _parse_date(it.findtext("a:updated", default=None, namespaces=ns)),
                "source": source,
            }
        )
    return items


def fetch_feed(url: str, source: str = "", timeout: float = 15.0) -> list[dict]:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "calcio-edge/0.1"})
    r.raise_for_status()
    return parse_feed(r.text, source)


def match_teams(text: str, team_aliases: dict[str, list[str]]) -> list[str]:
    low = text.lower()
    return [team for team, aliases in team_aliases.items() if any(a.lower() in low for a in aliases)]


def is_candidate(item: dict, team_aliases: dict[str, list[str]]) -> tuple[bool, list[str]]:
    """关键词 + 球队名双重过滤，减少 LLM 调用量。"""
    text = f"{item.get('title', '')} {item.get('summary', '')}"
    teams = match_teams(text, team_aliases)
    low = text.lower()
    return bool(teams) and any(k in low for k in KEYWORDS), teams


def dedupe(items: list[dict], threshold: float = 0.88) -> list[dict]:
    """同一 URL 或标题高度相似视为同一条；保留最早发布的一条并记录转载数（作佐证次数）。"""
    out: list[dict] = []
    seen_urls: set[str] = set()
    for it in sorted(items, key=lambda x: x.get("published_at") or datetime.max.replace(tzinfo=timezone.utc)):
        url = it.get("url", "").split("?")[0]
        if url and url in seen_urls:
            continue
        dup = None
        for kept in out:
            if difflib.SequenceMatcher(None, kept["title"].lower(), it["title"].lower()).ratio() >= threshold:
                dup = kept
                break
        if dup is not None:
            dup["corroboration"] = dup.get("corroboration", 1) + 1
            continue
        seen_urls.add(url)
        out.append({**it, "corroboration": 1})
    return out


def bing_news_rss_url(query: str, lang: str = "it", country: str = "IT") -> str:
    return f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss&setlang={lang}&cc={country}"


def bing_news_search(query: str, timeout: float = 20.0) -> list[dict]:
    """Bing News RSS：和 Google News 不同，链接里直接带原文地址（apiclick 的 url 参数），可以去取正文。"""
    from urllib.parse import parse_qs, urlparse

    items = fetch_feed(bing_news_rss_url(query), "bing-news", timeout)
    for it in items:
        q = parse_qs(urlparse(it.get("url", "")).query)
        if q.get("url"):
            it["url"] = q["url"][0]
    return items
