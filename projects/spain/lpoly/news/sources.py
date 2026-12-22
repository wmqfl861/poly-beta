"""新闻采集：俱乐部官网 RSS（news.team_feeds）、媒体 RSS、Google News RSS 检索、GDELT DOC 2.0；关键词预筛与去重。

2026-12-15（/home/claude/audit/decisions_20261215.md 第 2 项第二步、第 7.1 条）：
- 俱乐部官网 RSS：只取本次有比赛的球队的源；每条先过“是不是一线队”的过滤（分类和标题，news.team_feed_exclude），
  一律归到这家俱乐部（标题里只有对手名字也一样）；来源等级按官网（1.0）；正文里有伤停 / 大名单词也算相关
  （官网发布会的伤停常写在正文中间）。news.rss_feeds 里写成 {url, team} 的“专写一队的媒体源”同样只归这一队、
  同样先过一线队过滤，但来源等级按域名、相关性只看标题 + 开头。
- RSS 的 content:encoded（全文）去掉 HTML 后放进 Article.text，有它就不再抓文章页；<category> 收进 Article.categories；
  Atom 取 rel="alternate" 的链接。摘要超过 600 字符、又没有全文时，把它挪到 text（摘要只留开头 300 字符）。
- 归队和关键词只看“标题 + 开头 300 字符”（Article.lead），不看整段摘要（全文摘要里列了所有球队的文章不再归到每支球队）；
  新闻里不按单词认 deportivo / espanol / sociedad 这三个普通词（TeamRegistry.find_in_text(prose=True)）。
- RSS 取不到、解析出 0 条、因 robots.txt 跳过时写进 self.health（Pipeline 汇总进“本次运行的数据情况”）。
"""
from __future__ import annotations

import hashlib
import html
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus, urlparse

from dateutil import parser as dtparser
from lxml import etree

from ..teams import TeamRegistry, zh
from ..util.http import Http, HttpError
from ..util.robots import robots_allowed
from ..util.text import norm

log = logging.getLogger(__name__)

# 西语媒体常用的队名写法（检索用）
SEARCH_NAMES = {
    "Atletico Madrid": "Atlético de Madrid", "Deportivo La Coruna": "Deportivo de La Coruña",
    "Alaves": "Alavés", "Leganes": "Leganés", "Malaga": "Málaga CF", "Cadiz": "Cádiz CF",
    "Almeria": "UD Almería", "Castellon": "CD Castellón", "Cordoba": "Córdoba CF",
    "Sporting Gijon": "Sporting de Gijón", "Celta Vigo": "Celta de Vigo", "Racing Santander": "Racing de Santander",
    "Celta B": "Celta Fortuna", "Oviedo": "Real Oviedo", "Valladolid": "Real Valladolid",
    "Zaragoza": "Real Zaragoza", "Mirandes": "Mirandés", "Andorra": "FC Andorra", "Ceuta": "AD Ceuta",
    "Sabadell": "CE Sabadell", "Granada": "Granada CF", "Burgos": "Burgos CF", "Tenerife": "CD Tenerife",
    "Las Palmas": "UD Las Palmas", "Athletic Club": "Athletic Club", "Real Betis": "Real Betis",
    "Getafe": "Getafe CF", "Elche": "Elche CF", "Levante": "Levante UD", "Eibar": "SD Eibar",
    "Real Sociedad B": "Real Sociedad B", "Eldense": "CD Eldense", "Albacete": "Albacete Balompié",
}

KEYWORDS = re.compile(
    r"lesi[oó]n|lesionad|\bbaja|\bbajas|\bduda|convocatoria|convocad|sanci[oó]n|sancionad|suspendid|"
    r"expulsad|tarjeta|apercibid|alineaci[oó]n|\bonce\b|titular|rotaci|descans|recuper|alta m[eé]dica|"
    r"\balta\b|molestias|rotura|esguince|operad|quir[oó]fano|enferm|gripe|virus|parte m[eé]dico|"
    r"destitu|cesad|nuevo t[eé]cnico|nuevo entrenador|vestuario|impago|salario|crisis|"
    r"fuera de la lista|no viaja|no estar[aá]|se pierde|vuelve|regresa|reaparece|disponible",
    flags=re.I,
)
# 俱乐部官网的全文里有这些词才算“和伤停、大名单有关”。官网的赛前发布会标题和摘要常常一个关键词都没有，
# 伤停写在正文中间（马洛卡官网 12-08 的发布会：“Raíllo no viajará por precaución … Otras bajas: …”）。
# 比 KEYWORDS 窄：去掉了长文里几乎篇篇都有的 titular / once / vuelve / tarjeta 这类词。
TEXT_KEYWORDS = re.compile(
    r"lesi[oó]n|lesionad|\bbajas?\b|\bduda\b|convocatoria|convocad|lista de|sanci[oó]n|sancionad|suspendid|"
    r"expulsad|molestias|rotura|esguince|operad|quir[oó]fano|enferm|gripe|parte m[eé]dico|no viaja|no estar[aá]|"
    r"se pierde|al margen|descartad|tocado|precauci[oó]n|alta m[eé]dica|apercibid|ciclo de amonestaciones|"
    r"tarjeta roja|roja directa",
    flags=re.I,
)
# 官网条目里“不是一线队”的：女足、梯队、B 队、基金会、球迷会、票务、会员、商务等（对分类和标题做不分大小写的匹配）。
# 和决定文件里的写法相比：Mestalla 只滤 “VCF Mestalla”（单独的 Mestalla 是瓦伦西亚的主场），“veteran” 只滤复数
# （“el veterano X” 可能是一线队球员），另外补了各队 “X B”、Las Palmas Atlético、Atlético Albacete、Penyes（加泰语的球迷会），
# 以及专写一队的媒体源（皇马专题）里的篮球、皇马 B 队（Castilla）。
TEAM_FEED_EXCLUDE = (
    r"femenin|f[eé]minas|\bliga f\b|academia|cantera|juvenil|cadete|infantil|alev[ií]n|filial|f[uú]tbol base|"
    r"veteran[oa]s|fundaci|genuine|e-?sports|peñas|penyes|abonad|abonats|entradas|socios|empresas|business|"
    r"institucional|promesas|mirandilla|vetusta|ilicitano|vcf mestalla|juniors|"
    r"baloncesto|euroliga|liga endesa|\bacb\b|real madrid castilla|\bel castilla\b|"
    r"atl[eé]tico (?:levante|malague[ñn]o|albacete)|sporting atl[eé]tico|las palmas atl[eé]tico|recreativo granada|"
    r"\b(?:getafe|c[aá]diz|tenerife|c[oó]rdoba|andorra|eibar|elche|burgos|albacete|castell[oó]n|girona|levante|"
    r"m[aá]laga|mallorca|oviedo|sporting|valladolid|valencia|rayo|sabadell|granada|las palmas) b\b"
)
LEAD_CHARS = 300          # 归队和关键词只看标题 + 开头这么多字符
LONG_SUMMARY = 600        # 摘要超过这么长、又没有全文：当成全文（挪到 text）
MIN_CONTENT = 80          # content:encoded 去掉 HTML 后不到这么长（视频、图集）不算全文，照常抓文章页
MAX_TEXT = 8000

_CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"
_ATOM = "{http://www.w3.org/2005/Atom}"


@dataclass
class Article:
    url: str
    title: str
    summary: str = ""
    published: datetime | None = None
    source: str = ""
    domain: str = ""
    text: str = ""
    teams: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)   # RSS <category> / Atom category@term
    owner: str = ""        # 只归这一队（规范名）：俱乐部官网（news.team_feeds）和专写一队的媒体源（rss_feeds 里写了 team 的）
    official: bool = False  # 来自 news.team_feeds 的俱乐部官网条目

    @property
    def id(self) -> str:
        key = self.url if self.url and "news.google.com" not in self.url else norm(self.title)
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

    def lead(self, n: int = LEAD_CHARS) -> str:
        """开头 n 个字符：有摘要用摘要，没有摘要用全文。归队和关键词只看标题 + 这一段。"""
        return (self.summary or self.text or "")[:n]

    def body(self, limit: int = 1800) -> str:
        """交给大模型的正文。超过 limit 时：开头约一半 + 后文里含伤停 / 大名单词（TEXT_KEYWORDS）的句子。
        官网发布会的伤停常在正文中后段（12-15 的样本里约一成相关条目第一个伤停词在 1,800 字以后）。"""
        t = self.text or self.summary or ""
        if len(t) <= limit:
            return t
        return excerpt(t, limit)


def excerpt(t: str, limit: int) -> str:
    """长文的摘录：先取开头（约四成），再按原文顺序补上后文里含 TEXT_KEYWORDS 的句子（每句最多 400 字），
    还有余量就接着开头往下取；不连续的地方用 “…” 隔开。后文没有这类句子时就是 t[:limit]。"""
    parts = [p for p in re.split(r"(?<=[.!?»”\"])\s+", t) if p]
    kw = [i for i, s in enumerate(parts) if TEXT_KEYWORDS.search(s)]
    chosen: dict[int, str] = {}
    size, i, head = 0, 0, int(limit * 0.4)
    while i < len(parts):                                 # 开头（第一句太长就截断）
        if size + len(parts[i]) + 1 > head:
            if i == 0:
                chosen[0] = parts[0][:head]
                size, i = len(chosen[0]) + 1, 1
            break
        chosen[i] = parts[i]
        size += len(parts[i]) + 1
        i += 1
    if not any(j >= i for j in kw):
        return t[:limit]
    for j in kw:                                          # 后文里的伤停 / 大名单句
        if j in chosen:
            continue
        s = parts[j][:400]
        if size + len(s) + 3 > limit:
            break
        chosen[j] = s
        size += len(s) + 3
    while i < len(parts):                                 # 还有余量：接着开头往下取
        if i not in chosen:
            if size + len(parts[i]) + 1 > limit:
                break
            chosen[i] = parts[i]
            size += len(parts[i]) + 1
        i += 1
    out, prev = [], None
    for j in sorted(chosen):
        if prev is not None and j != prev + 1:
            out.append("…")
        out.append(chosen[j])
        prev = j
    return " ".join(out)[:limit]


def _strip_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    if "&" in s:              # CDATA 里的实体（&amp; &#8220; &aacute;）解析器不会替换；转义两次的 HTML 再去一次标签
        s = re.sub(r"<[^>]+>", " ", html.unescape(s))
    s = s.replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = parsedate_to_datetime(s)
    except (TypeError, ValueError):
        try:
            d = dtparser.parse(s)
        except (ValueError, OverflowError):
            return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc)


def _texts(summary: str, content: str) -> tuple[str, str]:
    """(摘要, 全文)：content 去掉 HTML 后够长就是全文；没有全文而摘要很长（全文放在摘要里的源）时，摘要挪到全文。"""
    text = content[:MAX_TEXT] if len(content) >= MIN_CONTENT else ""
    if not text and len(summary) > LONG_SUMMARY:
        text, summary = summary[:MAX_TEXT], summary[:LEAD_CHARS]
    return summary, text


def _atom_link(e) -> str:
    """Atom 的文章链接：rel="alternate"（没写 rel 的也是 alternate），优先 text/html；都没有才取第一个 link。
    Blogger 的源第一个 link 常是 rel="replies" / "edit"，指向 blogger.com。"""
    links = e.findall(f"{_ATOM}link")
    alt = [x for x in links if (x.get("rel") or "alternate") == "alternate" and x.get("href")]
    for x in alt:
        if (x.get("type") or "text/html").startswith("text/html"):
            return x.get("href")
    if alt:
        return alt[0].get("href")
    return (links[0].get("href") or "") if links else ""


def parse_feed(content: bytes, source: str = "") -> list[Article]:
    """解析 RSS 2.0 / Atom。"""
    try:
        root = etree.fromstring(content, parser=etree.XMLParser(recover=True, resolve_entities=False))
    except etree.XMLSyntaxError:
        return []
    if root is None:
        return []
    out: list[Article] = []
    for it in root.iter("item"):
        title = _strip_html(it.findtext("title") or "")
        link = (it.findtext("link") or "").strip()
        summary, text = _texts(_strip_html(it.findtext("description") or ""), _strip_html(it.findtext(_CONTENT) or ""))
        pub = _parse_date(it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date"))
        src_el = it.find("source")
        src_url = src_el.get("url") if src_el is not None else None
        src_name = (src_el.text or "").strip() if src_el is not None else source
        domain = urlparse(src_url or link).netloc.replace("www.", "")
        cats = [_strip_html(c.text or "") for c in it.findall("category")]
        out.append(Article(url=link, title=title, summary=summary, published=pub, source=src_name or source,
                           domain=domain, text=text, categories=[c for c in cats if c]))
    for e in root.iter(f"{_ATOM}entry"):
        link = _atom_link(e)
        summary, text = _texts(_strip_html(e.findtext(f"{_ATOM}summary") or ""),
                               _strip_html(e.findtext(f"{_ATOM}content") or ""))
        cats =[(c.get("term") or c.get("label") or "").strip() for c in e.findall(f"{_ATOM}category")]
        out.append(Article(
            url=link, title=_strip_html(e.findtext(f"{_ATOM}title") or ""), summary=summary, text=text,
            published=_parse_date(e.findtext(f"{_ATOM}published") or e.findtext(f"{_ATOM}updated")),
            source=source, domain=urlparse(link).netloc.replace("www.", ""), categories=[c for c in cats if c]))
    return out


def _short(url: str) -> str:
    u = urlparse(url)
    return (u.netloc.replace("www.", "") + u.path).rstrip("/") + (f"?{u.query}" if u.query else "")


class NewsCollector:
    def __init__(self, http: Http, registry: TeamRegistry, cfg: dict):
        self.http = http
        self.reg = registry
        self.cfg = cfg
        self.fails: dict[str, int] = {}     # 检索类来源连续失败次数（限流 / 连不上）
        self.down: set[str] = set()         # 连续失败两次后本次运行不再请求，省掉反复重试的等待
        self.health: list[str] = []         # RSS 取不到 / 解析出 0 条 / 因 robots.txt 跳过（Pipeline 汇总进报告）
        self.feed_counts: dict[str, int | None] = {}    # 每个 RSS 这次解析出的条数（None = 没取到）
        self.team_feed_stats: dict[str, dict] = {}      # 官网 RSS：{球队: {url, items, recent, first_team, excluded}}
        self.excluded: list[tuple[str, str, str]] = []  # 官网条目里被当成非一线队滤掉的（球队, 标题, 命中的词）
        self.n_blocked = 0
        pat = cfg.get("team_feed_exclude") or TEAM_FEED_EXCLUDE
        self.exclude_re = re.compile(pat, re.I)

    def _ok(self, source: str) -> None:
        self.fails[source] = 0

    def _fail(self, source: str, why: str) -> None:
        self.fails[source] = self.fails.get(source, 0) + 1
        if self.fails[source] >= 2 and source not in self.down:
            self.down.add(source)
            log.warning("%s 连续失败（%s），本次运行不再请求它", source, why)

    def blocked(self, a: Article) -> bool:
        """文章来自 news.blocked_domains 里的网站（看来源域名和链接域名，不管从哪个渠道进来）。"""
        from .aggregate import is_blocked
        bl = self.cfg.get("blocked_domains") or []
        if not bl:
            return False
        return is_blocked(a.domain, bl) or is_blocked(urlparse(a.url or "").netloc, bl)

    def team_feeds(self) -> dict[str, str]:
        """news.team_feeds：{规范名: RSS 地址}。值写成 null / 空串的不用（config.yaml 里停用某一家的写法）。"""
        tf = self.cfg.get("team_feeds") or {}
        return {t: u for t, u in tf.items() if isinstance(u, str) and u.strip()}

    def tier(self, domain: str) -> float:
        tiers = self.cfg["source_tiers"]
        d = (domain or "").lower().replace("www.", "")
        official = list(self.cfg.get("official_domains", []))
        official += [urlparse(u).netloc.replace("www.", "") for u in self.team_feeds().values()]   # 俱乐部官网
        if d and any(d.endswith(x) for x in official if x):
            return tiers["official"]
        if any(d.endswith(x) for x in self.cfg.get("major_domains", [])):
            return tiers["major"]
        return tiers["other"]

    # ---------- 来源 ----------
    def _feed(self, url: str, label: str) -> list[Article] | None:
        """取一个 RSS / Atom 源。取不到、解析出 0 条、robots.txt 不允许时写进 health，返回 None 或 []。"""
        if not robots_allowed(self.http, url):        # P1-8
            log.warning("robots.txt 不允许，跳过 %s：%s", label, url)
            self.health.append(f"{label}因 robots.txt 跳过：{_short(url)}")
            self.feed_counts[url] = None
            return None
        why = None
        try:
            r = self.http.get(url, ttl=900)
        except HttpError as e:
            r, why = None, str(e)[-60:]
        if r is None or r.status_code != 200:
            why = why or f"HTTP {None if r is None else r.status_code}"
            log.warning("%s取不到（%s）：%s", label, why, url)
            self.health.append(f"{label}取不到（{why}）：{_short(url)}")
            self.feed_counts[url] = None
            return None
        arts = parse_feed(r.content, urlparse(url).netloc)
        self.feed_counts[url] = len(arts)
        if not arts:
            log.warning("%s解析出 0 条：%s", label, url)
            self.health.append(f"{label}解析出 0 条（可能改版）：{_short(url)}")
            try:
                self.http.forget(url)               # 不能用的响应不留缓存
            except Exception:  # noqa: BLE001
                pass
        return arts

    @staticmethod
    def feed_spec(entry) -> tuple[str, str | None]:
        """news.rss_feeds 的一项：地址字符串，或 {url: 地址, team: 规范名}（专写一支球队的媒体源）。"""
        if isinstance(entry, dict):
            return str(entry.get("url") or ""), (entry.get("team") or None)
        return str(entry or ""), None

    def rss(self, teams: list[str] | None = None, since: datetime | None = None) -> list[Article]:
        """媒体 RSS。写了 team 的源（如 OKDIARIO 的皇马专题 Diario Madridista）：条目先过一线队过滤，只归这一队
        （按标题归队会把它赛后稿里的上一个对手——12-15 是奥萨苏纳——每队 12 篇的名额占满）；这一队本次没有比赛就不取。"""
        arts = []
        for entry in self.cfg.get("rss_feeds") or []:
            url, team = self.feed_spec(entry)
            if not url:
                continue
            if team is None:
                arts += self._feed(url, "RSS ") or []
                continue
            if teams is not None and team not in teams:
                continue
            for a in self._feed(url, f"{zh(team)}专题 RSS ") or []:
                why = self.first_team_reason(a)
                if why:
                    if since is None or a.published is None or a.published >= since:
                        self.excluded.append((team, a.title, why))
                    continue
                a.owner = team
                arts.append(a)
        return arts

    def first_team_reason(self, a: Article) -> str | None:
        """官网条目不是一线队的原因（分类或标题命中 news.team_feed_exclude 的那个词）；是一线队返回 None。"""
        for s in [*a.categories, a.title]:
            m = self.exclude_re.search(s or "")
            if m:
                return m.group(0)
        return None

    def team_feed(self, team: str, url: str, since: datetime | None = None) -> list[Article]:
        """一家俱乐部官网的 RSS：滤掉非一线队的条目，其余归到这家俱乐部（owner，official）。"""
        arts = self._feed(url, f"{zh(team)}官网 RSS ")
        st = {"url": url, "items": None if arts is None else len(arts), "recent": 0, "first_team": 0, "excluded": 0}
        self.team_feed_stats[team] = st
        out = []
        for a in arts or []:
            recent = since is None or a.published is None or a.published >= since
            st["recent"] += recent
            why = self.first_team_reason(a)
            if why:
                st["excluded"] += recent
                if recent:
                    self.excluded.append((team, a.title, why))
                continue
            st["first_team"] += recent
            a.owner, a.official = team, True
            if not a.domain:
                a.domain = urlparse(url).netloc.replace("www.", "")
            # 没带全文的官网条目先抓文章页：发布会的伤停常写在正文里，标题和摘要看不出来（relevant() 要看全文）
            if recent and not a.text and self.cfg.get("fetch_full_text", True):
                a.text = self.full_text(a)
            out.append(a)
        return out

    def google_news(self, team: str, hours: int) -> list[Article]:
        name = SEARCH_NAMES.get(team, team)
        days = max(1, hours // 24)
        q = f'"{name}" {self.cfg.get("google_news_terms", "")} when:{days}d'
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=es&gl=ES&ceid=ES:es"
        if "Google News" in self.down:
            return []
        if not robots_allowed(self.http, url):            # P1-8：news.google.com 对所有访问者都不允许 /rss/search
            self.down.add("Google News")
            log.warning("news.google.com/robots.txt 不允许 /rss/search：本次不用 Google News")
            return []
        try:
            r = self.http.get(url, ttl=900)
        except HttpError as e:
            self._fail("Google News", str(e)[:80])
            return []
        if r is None or r.status_code != 200:
            self._fail("Google News", f"HTTP {None if r is None else r.status_code}")
            return []
        self._ok("Google News")
        arts = parse_feed(r.content, "google_news")
        for a in arts:  # 标题形如 “标题 - 媒体名”
            a.title = re.sub(r"\s+-\s+[^-]+$", "", a.title)
        return arts

    def gdelt(self, team: str, hours: int) -> list[Article]:
        name = SEARCH_NAMES.get(team, team)
        params = {"query": f'"{name}" sourcelang:spanish', "mode": "ArtList", "format": "json",
                  "maxrecords": 50, "timespan": f"{max(1, hours // 24)}d", "sort": "DateDesc"}
        if "GDELT" in self.down:
            return []
        try:
            data = self.http.get_json("https://api.gdeltproject.org/api/v2/doc/doc", params=params, ttl=1800)
        except (HttpError, ValueError) as e:
            self._fail("GDELT", str(e)[:80])
            return []
        self._ok("GDELT")
        out = []
        for a in (data or {}).get("articles", []) or []:
            pub = None
            if a.get("seendate"):
                try:
                    pub = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                except ValueError:
                    pub = None
            out.append(Article(url=a.get("url", ""), title=a.get("title", ""), published=pub,
                               source="gdelt", domain=a.get("domain", "")))
        return out

    def full_text(self, a: Article, max_chars: int = 6000) -> str:
        if not a.url or "news.google.com" in a.url:
            return ""
        if self.blocked(a) or not robots_allowed(self.http, a.url):     # P1-8
            return ""
        try:
            r = self.http.get(a.url, ttl=24 * 3600)
        except Exception:  # noqa: BLE001 - 网络异常时只用摘要
            return ""
        if r is None or r.status_code != 200 or "html" not in r.headers.get("Content-Type", "html"):
            return ""
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.content, "lxml")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
            tag.decompose()
        scope = soup.find("article") or soup.find("main") or soup
        paras = [p.get_text(" ", strip=True) for p in scope.find_all("p")]
        text = " ".join(p for p in paras if len(p) > 40)
        return text[:max_chars]

    @staticmethod
    def relevant(a: Article) -> bool:
        """和伤停 / 大名单 / 换帅有关：标题 + 开头命中 KEYWORDS；俱乐部官网条目的全文命中 TEXT_KEYWORDS 也算。"""
        if KEYWORDS.search(f"{a.title} {a.lead()}"):
            return True
        return bool(a.official and a.text and TEXT_KEYWORDS.search(a.text))

    # ---------- 汇总 ----------
    def collect(self, teams: list[str], hours: int | None = None,
                now: datetime | None = None) -> dict[str, list[Article]]:
        hours = hours or self.cfg.get("lookback_hours", 96)
        now = now or datetime.now(timezone.utc)
        since = now - timedelta(hours=hours)
        pool: dict[str, Article] = {}
        self.n_blocked = 0

        def add(a: Article, forced_team: str | None = None):
            if not a.title or (a.published and (a.published < since or a.published > now + timedelta(minutes=5))):
                return
            if self.blocked(a):                      # P1-8：news.blocked_domains
                self.n_blocked += 1
                return
            if a.owner:              # 俱乐部官网 / 专写一队的媒体源：一律归这一队（标题里只有对手名字也一样），按链接去重
                if a.owner not in teams:
                    return
                found, key = [a.owner], "url:" + (a.url or norm(a.title))
            else:
                # 第 2 项、第 7.1 条：只看标题 + 开头 300 字符；不按单词认 deportivo / espanol / sociedad
                found = self.reg.find_in_text(f"{a.title} {a.lead()}", teams, prose=True)
                # 检索结果标题里没出现任何队名时（常用昵称），才归到被检索的球队；出现的是别的队就不强加
                if forced_team and not found and forced_team in teams:
                    found = [forced_team]
                key = norm(a.title)[:120]
            if not found:
                return
            if key in pool:
                pool[key].teams = sorted(set(pool[key].teams) | set(found))
                return
            a.teams = sorted(set(found))
            pool[key] = a

        tf = self.team_feeds()
        for t in teams:                              # 只取本次有比赛的球队的官网
            if t in tf:
                for a in self.team_feed(t, tf[t], since):
                    add(a)
        for a in self.rss(teams, since):
            add(a)
        for t in teams:
            if self.cfg.get("google_news", True):
                for a in self.google_news(t, hours):
                    add(a, t)
            if self.cfg.get("gdelt", True):
                for a in self.gdelt(t, hours):
                    add(a, t)

        by_team: dict[str, list[Article]] = {t: [] for t in teams}
        for a in pool.values():
            if not self.relevant(a):
                continue
            for t in a.teams:
                by_team[t].append(a)
        cap = self.cfg.get("max_articles_per_team", 12)
        recent_first = lambda x: -(x.published or since).timestamp()       # noqa: E731
        for t in teams:
            # 本队官网的相关条目全要、排在前面（来源等级 1.0，一家官网 96 小时里通常只有几条），不占名额；
            # 媒体文章按发布时间从新到旧，每队最多 cap 篇
            own = sorted((a for a in by_team[t] if a.official and a.owner == t), key=recent_first)
            rest = sorted((a for a in by_team[t] if not (a.official and a.owner == t)), key=recent_first)
            arts = own + rest[:cap]
            if self.cfg.get("fetch_full_text", True):
                for a in arts:
                    if not a.text:
                        a.text = self.full_text(a)
            by_team[t] = arts
        return by_team
