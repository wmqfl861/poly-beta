"""DFB 官方停赛公告页：德甲 / 德乙（男足）当前停赛名单与场数。

页面上每个联赛一张表（Spieler / Verein / Urteil / Grund），表前的小标题写明联赛。
只保留男足德甲、德乙的表；只认「Meisterschaftsspiel(e)」（联赛场次），杯赛停赛忽略。
"""
from __future__ import annotations

import re

import pandas as pd
import requests
from bs4 import BeautifulSoup

from ..features.availability import Absence
from ..features.discipline import suspensions_from_dfb_text

DFB_URL = "https://www.dfb.de/ueber-uns/verbandsrecht/sperren"


def _league_of(table) -> str | None:
    """根据表格前最近的标题判断联赛；不是男足德甲/德乙则返回 None。"""
    for prev in table.find_all_previous(["h1", "h2", "h3", "h4", "h5", "strong", "p"], limit=8):
        txt = prev.get_text(" ", strip=True)
        if not txt or txt.lower().startswith("stand"):
            continue
        low = txt.lower()
        if "sperren" not in low and "bundesliga" not in low and "liga" not in low and "pokal" not in low:
            continue
        if any(k in low for k in ("frauen", "futsal", "3. liga", "pokal", "junior", "regionalliga")):
            return None
        if "2. bundesliga" in low:
            return "BL2"
        if "bundesliga" in low:
            return "BL1"
        return None
    return None


def parse_dfb_tables(html_text: str) -> pd.DataFrame:
    soup = BeautifulSoup(html_text, "lxml")
    rows = []
    for t in soup.find_all("table"):
        trs = t.find_all("tr")
        if not trs:
            continue
        head = [c.get_text(" ", strip=True).lower() for c in trs[0].find_all(["th", "td"])]
        if not head or head[0] != "spieler" or "urteil" not in head:
            continue
        league = _league_of(t)
        if league is None:
            continue
        iv, iu = head.index("verein"), head.index("urteil")
        ig = head.index("grund") if "grund" in head else None
        for tr in trs[1:]:
            cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
            if len(cells) <= iu or not cells[0]:
                continue
            n = suspensions_from_dfb_text(cells[iu])
            if n:
                rows.append({"league": league, "player": cells[0], "team": cells[iv], "matches": n,
                             "verdict": cells[iu], "reason": cells[ig] if ig is not None and ig < len(cells) else ""})
    return pd.DataFrame(rows, columns=["league", "player", "team", "matches", "verdict", "reason"])


def dfb_suspensions(session: requests.Session | None = None) -> pd.DataFrame:
    s = session or requests.Session()
    r = s.get(DFB_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0 (blpoly research)"})
    r.raise_for_status()
    r.encoding = "utf-8"
    return parse_dfb_tables(r.text)


def to_absences(df: pd.DataFrame) -> list[Absence]:
    return [Absence(r.player, r.team, 1.0, f"DFB 停赛：{r.verdict}（{r.reason}）", "dfb") for r in df.itertuples()]
