"""新闻采集：RSS（kicker 联赛和 36 支球队的专属 feed、sportschau、bundesliga.com、transfermarkt、t-online、n-tv、90min、
Sport Bild、几家地方报纸的球队栏目）+ 按队名检索的 Google News RSS。

2026-12-08 从服务器实测：上面这些都能取到，球队 feed 一般几小时内就有新稿；sport1、zeit.de 被拦（403），不用。
只用标准库解析 RSS/Atom；正文抓取默认关闭（只用标题+摘要），开启前请确认目标网站的使用条款。
"""
from __future__ import annotations

import hashlib
import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import pandas as pd
import requests

from ..textutil import person_key, team_key

DEFAULT_FEEDS = {
    "kicker_bl1": "https://newsfeed.kicker.de/news/bundesliga",
    "kicker_bl2": "https://newsfeed.kicker.de/news/2-bundesliga",
    "bundesliga_com": "https://www.bundesliga.com/en/news/rss",
    "bundesliga_de": "https://www.bundesliga.com/de/news/rss",
    "sportbild": "https://sportbild.bild.de/feed/bundesliga.xml",
    "sportschau_bl1": "https://www.sportschau.de/fussball/bundesliga/index~rss2.xml",
    "sportschau_bl2": "https://www.sportschau.de/fussball/bundesliga2/index~rss2.xml",
    "transfermarkt": "https://www.transfermarkt.de/rss/news",
    "tonline_bl": "https://www.t-online.de/sport/fussball/bundesliga/feed.rss",
    "ntv_fussball": "https://www.n-tv.de/sport/fussball/rss",
    "90min_de": "https://www.90min.de/feed",
}

# kicker 球队 feed（newsfeed.kicker.de/team/<slug>），键是 football-data.co.uk 的队名写法；2026-12-08 全部实测可用
KICKER_TEAM_SLUGS = {
    "Bayern Munich": "fc-bayern-muenchen", "Dortmund": "borussia-dortmund", "Leverkusen": "bayer-04-leverkusen",
    "RB Leipzig": "rb-leipzig", "Stuttgart": "vfb-stuttgart", "Ein Frankfurt": "eintracht-frankfurt", "Freiburg": "sc-freiburg",
    "Hoffenheim": "tsg-hoffenheim", "M'gladbach": "bor-moenchengladbach", "FC Koln": "1-fc-koeln", "Hamburg": "hamburger-sv",
    "Schalke 04": "fc-schalke-04", "Werder Bremen": "werder-bremen", "Union Berlin": "1-fc-union-berlin", "Augsburg": "fc-augsburg",
    "Mainz": "1-fsv-mainz-05", "Paderborn": "sc-paderborn-07", "Elversberg": "sv-elversberg", "Bielefeld": "arminia-bielefeld",
    "Kaiserslautern": "1-fc-kaiserslautern", "Magdeburg": "1-fc-magdeburg", "Nurnberg": "1-fc-nuernberg", "Hertha": "hertha-bsc",
    "Darmstadt": "sv-darmstadt-98", "Holstein Kiel": "holstein-kiel", "Hannover": "hannover-96", "Braunschweig": "eintracht-braunschweig",
    "Karlsruhe": "karlsruher-sc", "Dresden": "dynamo-dresden", "Bochum": "vfl-bochum", "Heidenheim": "1-fc-heidenheim",
    "Greuther Furth": "spvgg-greuther-fuerth", "Wolfsburg": "vfl-wolfsburg", "Osnabruck": "vfl-osnabrueck", "St Pauli": "fc-st-pauli",
    "Fortuna Dusseldorf": "fortuna-duesseldorf", "Ulm": "ssv-ulm-1846", "Regensburg": "jahn-regensburg", "Munster": "preussen-muenster",
}

# 地方报纸的球队栏目（只收实测确实只写这支队的）
REGIONAL_FEEDS = {
    "Bayern Munich": [("tz_fcbayern", "https://www.tz.de/sport/fc-bayern/rssfeed.rdf")],
    "Dortmund": [("ruhr24_bvb", "https://www.ruhr24.de/bvb/rssfeed.rdf")],
    "Werder Bremen": [("deichstube", "https://www.deichstube.de/rssfeed.rdf")],
}


def team_feeds(team: str) -> list[tuple[str, str]]:
    """某队的专属 feed：kicker 球队 feed + 地方报纸栏目。队名用 football-data.co.uk 写法，模糊匹配。"""
    from ..textutil import best_match

    out = []
    hit = best_match(team, list(KICKER_TEAM_SLUGS))
    if hit:
        out.append((f"kicker_team", f"https://newsfeed.kicker.de/team/{KICKER_TEAM_SLUGS[hit]}"))
    reg = best_match(team, list(REGIONAL_FEEDS))
    if reg:
        out += REGIONAL_FEEDS[reg]
    return out

# 德语为主、英语为辅的伤停/阵容关键词（小写匹配）
KEYWORDS = [
    "verletz", "fällt aus", "faellt aus", "ausfall", "fraglich", "angeschlagen", "wackelt", "einsatz",
    "sperre", "gesperrt", "gelbsperre", "rote karte", "startelf", "aufstellung", "rotation", "schont",
    "comeback", "rückkehr", "zurück im training", "mannschaftstraining", "kreuzband", "muskel",
    "oberschenkel", "wade", "knie", "sprunggelenk", "adduktoren", "gehirnerschütterung", "grippe",
    "krank", "infekt", "trainer", "entlassen", "freigestellt", "interimstrainer", "pressekonferenz", "kader",
    "injury", "injured", "doubt", "ruled out", "suspended", "suspension", "line-up", "lineup", "sacked",
    "ausfäll", "fehlt", "fehlen", "pausier", "monatelang", "wochenlang", "operation", "operiert", "faserriss", "zerrung",
    "bruch", "blessur", "rückschlag", "muss passen", "personal", "verzichten",
]
_FAELLT_AUS = re.compile(r"f(?:ä|ae)ll(?:t|en)\b[^.!?]{0,40}\baus\b")

# 媒体常用的队名简称/绰号（按队名里的关键字挂上），用来判断文章是否在说这支球队
TEAM_NICKNAMES = {
    "dortmund": ["bvb"], "bayern": ["fcb"], "schalke": ["s04"], "hamburg": ["hsv"], "leverkusen": ["werkself", "bayer 04"],
    "frankfurt": ["sge"], "gladbach": ["fohlen"], "köln": ["effzeh"], "union": ["eisernen"], "stuttgart": ["vfb"],
    "bremen": ["werder"], "hoffenheim": ["tsg"], "kaiserslautern": ["fck", "roten teufel"], "karlsruhe": ["ksc"],
    "nürnberg": ["fcn"], "darmstadt": ["lilien"], "fürth": ["kleeblatt"], "kiel": ["störche"], "pauli": ["kiezkicker"],
    "wolfsburg": ["wölfe"], "bielefeld": ["arminia"], "hannover": ["h96"], "leipzig": ["rbl"], "magdeburg": ["fcm"],
    "heidenheim": ["fch"], "augsburg": ["fca"], "freiburg": ["scf"], "elversberg": ["sve"], "paderborn": ["scp"],
}


def has_keyword(txt: str) -> bool:
    t = txt.lower()
    return any(k in t for k in KEYWORDS) or bool(_FAELLT_AUS.search(t))


def team_aliases(team_names: list[str]) -> list[str]:
    out = [t.lower() for t in team_names]
    for t in team_names:
        for frag, nicks in TEAM_NICKNAMES.items():
            if frag in t.lower():
                out += nicks
    return list(dict.fromkeys(out))


@dataclass
class Article:
    source: str
    url: str
    title: str
    summary: str = ""
    published: pd.Timestamp | None = None
    text: str = ""
    id: str = field(default="")
    publisher: str = ""      # 原始站点（Google News 条目里的 <source url=…>，取域名）；其他 feed 为空（F8，来源分级见 O2）

    def __post_init__(self) -> None:
        if not self.id:
            self.id = "a" + hashlib.md5(self.url.encode()).hexdigest()[:8]

    def body(self, max_chars: int = 3000) -> str:
        return (self.text or self.summary)[:max_chars]


def google_news_url(query: str, lang: str = "de", country: str = "DE") -> str:
    return f"https://news.google.com/rss/search?q={quote(query)}&hl={lang}&gl={country}&ceid={country}:{lang}"


def kicker_team_feed(slug: str) -> str:
    """kicker 球队 RSS，例如 slug='fc-bayern-muenchen'。"""
    return f"https://newsfeed.kicker.de/team/{slug}"


def _clean(s: str | None) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return " ".join(s.split())


def _parse_date(s: str | None) -> pd.Timestamp | None:
    if not s:
        return None
    try:
        return pd.Timestamp(parsedate_to_datetime(s)).tz_convert("UTC")
    except Exception:
        try:
            return pd.Timestamp(s).tz_localize("UTC") if pd.Timestamp(s).tzinfo is None else pd.Timestamp(s).tz_convert("UTC")
        except Exception:
            return None


def _publisher(item) -> str:
    """RSS 条目里的 <source url="https://www.kicker.de">kicker</source>（Google News 用它标原始站点）→ 「kicker.de」；
    没有 url 时用标签文字；没有这个标签返回空串。"""
    el = item.find("source")
    if el is None:
        return ""
    url = (el.get("url") or "").strip()
    if url:
        from urllib.parse import urlsplit

        host = urlsplit(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    return _clean(el.text)


def parse_feed(xml_text: str | bytes, source: str) -> list[Article]:
    """传字节时按 XML 声明里的编码解析（kicker 的响应头不带 charset，用 r.text 会乱码）。"""
    root = ET.fromstring(xml_text)
    out: list[Article] = []
    for item in root.iter("item"):  # RSS 2.0
        out.append(Article(source, (item.findtext("link") or "").strip(), _clean(item.findtext("title")),
                           _clean(item.findtext("description")), _parse_date(item.findtext("pubDate")),
                           publisher=_publisher(item)))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("a:entry", ns):  # Atom
        link = entry.find("a:link", ns)
        out.append(Article(source, link.get("href", "") if link is not None else "", _clean(entry.findtext("a:title", None, ns)),
                           _clean(entry.findtext("a:summary", None, ns)), _parse_date(entry.findtext("a:updated", None, ns))))
    return [a for a in out if a.title]


def fetch_feed(url: str, source: str, session: requests.Session | None = None, timeout: float = 20,
               retries: int = 2) -> list[Article]:
    """取 RSS。Google News 连续请求时偶尔回 503/429：稍等后重试。"""
    import time

    s = session or requests.Session()
    for attempt in range(retries + 1):
        r = s.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (blpoly research)"})
        if r.status_code in (429, 503) and attempt < retries:
            time.sleep(3.0 * (attempt + 1))
            continue
        r.raise_for_status()
        return parse_feed(r.content, source)
    return []


def title_key(title: str) -> str:
    """去重用的标题：去音标、小写、只留字母数字和空格。数字要留着（F8）：「2 Spieler fallen aus」和「3 Spieler fallen aus」是两篇。"""
    from ..textutil import strip_accents

    s = re.sub(r"[^a-z0-9 ]+", " ", strip_accents(title or "").lower())
    return " ".join(s.split())


def relevant(articles: list[Article], team_names: list[str], player_names: list[str] = (), since: pd.Timestamp | None = None,
             require_team: bool = True) -> list[Article]:
    """按队名/绰号/球员名 + 伤停关键词过滤，按标题去重，最新的在前。

    require_team=False：文章本身就是按该队搜来的（如 Google News 队名检索、球队专属 feed），不再要求文中出现队名。
    给了 since（回看窗口）时，没有发布时间的文章：球队专属 feed 和 Google News 的（require_team=False）保留，
    联赛级 feed 的丢弃（F8：以前不受回看窗口限制，几周前的旧闻也能混进来）。
    """
    tkeys = {team_key(t) for t in team_names}
    pats = [re.compile(rf"(?<![\w]){re.escape(n)}(?![\w])") for n in team_aliases(team_names)]
    pkeys = {person_key(p).split()[-1] for p in player_names if person_key(p)}
    seen: set[str] = set()
    out = []
    for a in articles:
        if since is not None and a.published is not None and a.published < since:
            continue
        if since is not None and a.published is None and require_team:
            continue
        txt = f"{a.title} {a.summary} {a.text}".lower()
        loose = person_key(txt)
        mentions_team = any(p.search(txt) for p in pats) or any(k and k in loose.replace(" ", "") for k in tkeys)
        mentions_player = any(f" {k} " in f" {loose} " for k in pkeys)
        if require_team and not (mentions_team or mentions_player):
            continue
        if not has_keyword(txt):
            continue
        tk = title_key(a.title)
        if tk in seen:
            continue
        seen.add(tk)
        out.append(a)
    far_past = pd.Timestamp(0, tz="UTC")
    return sorted(out, key=lambda a: a.published if a.published is not None else far_past, reverse=True)


def fetch_article_text(url: str, session: requests.Session | None = None, max_chars: int = 4000) -> str:
    """可选：抓正文（段落文本）。默认流程不调用，启用前请确认网站条款。"""
    from bs4 import BeautifulSoup

    s = session or requests.Session()
    r = s.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (blpoly research)"})
    r.raise_for_status()
    soup = BeautifulSoup(r.content, "lxml")
    text = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
    return text[:max_chars]
