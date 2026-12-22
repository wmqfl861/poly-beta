"""LigaInsider（德甲，免费网页）：编辑维护的每队「下一场缺阵名单」和「预计首发」。

缺阵名单（「Gegen <对手> fehlen」）：球员、原因（停赛 / 伤病……）、最近一条相关新闻、已缺阵多久；
预计首发：每个位置一名球员，带「Angeschlagen」（带伤、可能缺阵）标记。只覆盖德甲，德乙没有。
每次扫描每队取一页、间隔 1 秒，量很小；结构变了就解析不到东西，流程照常跑（不会报错退出）。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import pandas as pd
import requests

from ..features.availability import Absence
from ..textutil import best_match

BASE = "https://www.ligainsider.de"
UA = {"User-Agent": "Mozilla/5.0 (blpoly research)"}
_TEAM_LINK = re.compile(r'href="(?:https://www\.ligainsider\.de)?/([a-z0-9\-]+)/(\d+)/"')


@dataclass
class TeamInfo:
    team: str
    url: str
    opponent: str | None = None
    missing: list[dict] = field(default_factory=list)       # player, kind(suspension/injury/other), reason, news, days_out
    predicted: list[dict] = field(default_factory=list)     # player, doubtful(bool)
    updated: str | None = None


def team_pages(session: requests.Session | None = None) -> dict[str, str]:
    """首页上的 18 个德甲球队页：{球队页里的队名 slug: url}。"""
    s = session or requests.Session()
    r = s.get(BASE + "/", timeout=20, headers=UA)
    r.raise_for_status()
    out = {}
    for slug, tid in _TEAM_LINK.findall(r.text):
        out.setdefault(slug, f"{BASE}/{slug}/{tid}/")
    return out


def match_team(team: str, pages: dict[str, str]) -> str | None:
    """football-data 写法的队名 → LigaInsider 球队页。"""
    names = {slug.replace("-", " "): url for slug, url in pages.items()}
    hit = best_match(team, list(names))
    return names.get(hit) if hit else None


def days_out(text: str | None) -> int | None:
    """「1 Monat und 1 Tag」「2 Wochen und 4 Tagen」「3 Tagen」→ 天数。"""
    if not text:
        return None
    t = text.lower()
    total, found = 0, False
    for num, unit, mult in ((r"(\d+)\s*jahr", "", 365), (r"(\d+)\s*monat", "", 30), (r"(\d+)\s*woche", "", 7), (r"(\d+)\s*tag", "", 1)):
        m = re.search(num, t)
        if m:
            total += int(m.group(1)) * mult
            found = True
    return total if found else None


def parse_team_page(html: str, team: str, url: str = "") -> TeamInfo:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    info = TeamInfo(team, url)
    m = re.search(r"Letzte Aktualisierung:\s*([^<]{3,60})", html)
    info.updated = " ".join(m.group(1).split()) if m else None
    head = next((h for h in soup.find_all("h3") if re.search(r"^\s*Gegen .+ fehlen\s*$", h.get_text(" ", strip=True))), None)
    if head is not None:
        info.opponent = re.sub(r"^\s*Gegen\s+|\s+fehlen\s*$", "", head.get_text(" ", strip=True))
        holder = head.find_next("div", class_="small_table_holder")
        for row in holder.find_all("div", class_="small_table_row") if holder else []:
            name_a = row.select_one(".left_title a")
            if name_a is None:
                continue
            icon = row.select_one(".left_icon img")
            icon_t = (icon.get("title") or icon.get("alt") or "") if icon else ""
            cols = {c: (row.select_one(f".{c}") or None) for c in ("small_table_column2", "small_table_column3", "small_table_column4")}
            reason = cols["small_table_column2"].get_text(" ", strip=True) if cols["small_table_column2"] else ""
            news = cols["small_table_column3"].get_text(" ", strip=True).replace("\xad", "") if cols["small_table_column3"] else ""
            since = cols["small_table_column4"].get_text(" ", strip=True) if cols["small_table_column4"] else ""
            low = f"{icon_t} {reason}".lower()
            kind = "suspension" if ("karte" in low or "sperre" in low) else "injury" if ("verletz" in low or "krank" in low or reason or news) else "other"
            info.missing.append({"player": name_a.get_text(" ", strip=True), "kind": kind, "icon": icon_t, "reason": reason,
                                 "news": news.strip('"'), "days_out": days_out(since), "href": name_a.get("href")})
    for col in soup.find_all("div", class_=re.compile(r"\bplayer_position_column\b")):
        subs = col.find_all("div", class_="sub_child")  # 有候补人选的位置：显示出来的那个是预计首发
        first = next((c for c in subs if "display: none" not in (c.get("style") or "")), None) if subs else col
        if first is None:
            continue
        a = first.select_one(".player_name a")
        if a is None:
            continue
        doubt = first.select_one('.bottom_icon img[alt="Angeschlagen"]') is not None
        slug = (a.get("href") or "").strip("/").split("_")[0].replace("-", " ").title()
        info.predicted.append({"player": slug or a.get_text(" ", strip=True), "short": a.get_text(" ", strip=True), "doubtful": doubt,
                               "href": a.get("href")})
    return info


POS = {"TW": "GK", "IV": "DEF", "AV": "DEF", "LV": "DEF", "RV": "DEF", "DM": "MID", "ZM": "MID", "OM": "MID", "LM": "MID",
       "RM": "MID", "LA": "FWD", "RA": "FWD", "ST": "FWD", "MS": "FWD", "HS": "FWD"}


def parse_player_page(html: str) -> dict:
    """球员页：本赛季首发时间占全队比赛时间的比例（「Startelf: 62%」）、位置代码。"""
    m = re.search(r"Startelf:</h4>\s*<span[^>]*>\s*(\d+(?:[.,]\d+)?)\s*%", html)
    p = re.search(r'player_progress_info">\s*<span>\s*([A-Z]{1,3})\s*</span>', html)
    return {"start_rate": float(m.group(1).replace(",", ".")) / 100 if m else None,
            "position": POS.get(p.group(1)) if p else None}


def fetch_player(href: str, session: requests.Session | None = None, cache_dir=None, max_age_h: float = 20) -> dict:
    """带缓存（默认 20 小时内不重复取）。"""
    import json
    from pathlib import Path

    key = re.sub(r"[^a-z0-9_\-]", "", href.strip("/").lower())
    f = Path(cache_dir) / f"{key}.json" if cache_dir else None
    if f is not None and f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        if (time.time() - d.get("ts", 0)) / 3600 < max_age_h:
            return d
    s = session or requests.Session()
    r = s.get(BASE + "/" + href.strip("/") + "/", timeout=20, headers=UA)
    r.raise_for_status()
    d = parse_player_page(r.text)
    d["ts"] = time.time()
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d), encoding="utf-8")
    return d


def fetch_team(team: str, url: str, session: requests.Session | None = None) -> TeamInfo:
    s = session or requests.Session()
    r = s.get(url, timeout=20, headers=UA)
    r.raise_for_status()
    return parse_team_page(r.text, team, url)


def fetch_teams(teams: list[str], session: requests.Session | None = None, pause: float = 1.0, players: bool = True,
                cache_dir=None) -> dict[str, TeamInfo]:
    """取各队页面；players=True 时再取缺阵球员和带伤首发的球员页（本赛季首发占比、位置）。"""
    s = session or requests.Session()
    pages = team_pages(s)
    out = {}
    for t in teams:
        url = match_team(t, pages)
        if not url:
            continue
        info = fetch_team(t, url, s)
        time.sleep(pause)
        if players:
            for m in info.missing + [p for p in info.predicted if p["doubtful"]]:
                if not m.get("href"):
                    continue
                try:
                    m.update({k: v for k, v in fetch_player(m["href"], s, cache_dir).items() if k != "ts"})
                except Exception:  # noqa: BLE001 — 单个球员页取不到不影响其他
                    pass
                time.sleep(pause / 2)
        out[t] = info
    return out


# 回测校准（德甲 2012/13–2025/26，Transfermarkt 首发名单）：常规首发缺阵的影响按近 10 场首发率算；
# 缺阵越久，近期首发率越低（模型的近期状态也已部分反映），按约 10 周线性衰减到 0.2。
def recency_weight(days: int | None) -> float:
    return 1.0 if days is None else max(0.2, 1.0 - days / 70.0)


def to_absences(info: TeamInfo, asof: pd.Timestamp | None = None, p_injury: float = 0.95, p_doubt: float = 0.25) -> list[Absence]:
    """缺阵名单 → Absence。取到了本赛季首发占比的，重要性交给首发率（见 start_rates）；取不到的按缺阵天数打折。"""
    out = []
    for m in info.missing:
        base = 1.0 if m["kind"] == "suspension" else p_injury
        known = m.get("start_rate") is not None
        w = 1.0 if known else recency_weight(m["days_out"])
        why = m["reason"] or m["news"] or m["icon"] or "缺阵"
        extra = f"，本季首发 {m['start_rate']:.0%}" if known else (f"，已缺 {m['days_out']} 天，按 {w:.2f} 计" if m["days_out"] else "")
        out.append(Absence(m["player"], info.team, base * w, f"LigaInsider：{why}{extra}", "ligainsider", asof,
                           position=m.get("position")))
    for p in info.predicted:
        if p["doubtful"]:
            out.append(Absence(p["player"], info.team, p_doubt, "LigaInsider：预计首发但带伤（Angeschlagen）", "ligainsider", asof,
                               position=p.get("position"), importance=None if p.get("start_rate") is not None else "regular"))
    return out


def start_rates(info: TeamInfo) -> dict[str, tuple[float, str | None]]:
    """{球员: (本赛季首发占比, 位置)}，用来补全名单里的首发率（缺阵损失按首发率加权，和回测校准一致）。"""
    out = {}
    for m in info.missing + info.predicted:
        if m.get("start_rate") is not None:
            out[m["player"]] = (float(m["start_rate"]), m.get("position"))
    return out
