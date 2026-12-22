"""结构化的伤停来源（不用大模型）：每名球员一条状态，按球队整理。

- Biwenger（AS 旗下的 fantasy 游戏）公开的联赛数据：西甲 la-liga、西乙 segunda-division 每名球员的
  status（ok / injured / doubt / sanctioned / warned）和西语说明（伤情、预计回归）。编辑全天更新。
- FútbolFantasy 的“Lesionados / Sancionados”页面：西甲、西乙每队伤病名单（“Baja / Duda para la jornada N”、
  首发概率、伤情、恢复阶段）和停赛名单。页面写明每天更新。

两个网站的 robots.txt 都允许这些地址；每次运行每个联赛各请求一次。
JornadaPerfecta 也有同类页面，但它的 robots.txt 明确禁止 AI 爬虫，所以不用。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from ..teams import TeamRegistry
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)

BIWENGER = "https://cf.biwenger.com/api/v2/competitions/{slug}/data"
BIWENGER_SLUG = {"SP1": ("la-liga", 5), "SP2": ("segunda-division", 1)}   # (slug, score 参数：该联赛支持的计分方式)
FF_BASE = {"SP1": "https://www.futbolfantasy.com/laliga", "SP2": "https://www.futbolfantasy.com/laliga2"}
# 各来源自己的队名写法里，规范名表认不出的
TEAM_FIX = {"Atlético": "Atletico Madrid", "R. Sociedad B": "Real Sociedad B"}


@dataclass
class Status:
    source: str            # biwenger / futbolfantasy
    div: str
    team: str
    player: str
    status: str            # out / doubtful / suspended / warned / available
    detail: str = ""
    start_pct: float | None = None   # FútbolFantasy 给的首发概率（0–100）
    updated: str = ""                 # 来源标注的更新时间（ISO，UTC）

    def as_row(self, fetched: str) -> dict:
        return {"source": self.source, "div": self.div, "team": self.team, "player": self.player,
                "status": self.status, "detail": self.detail[:300], "start_pct": self.start_pct,
                "updated": self.updated, "fetched": fetched}


def _team(reg: TeamRegistry, name: str) -> str | None:
    name = (name or "").strip()
    return TEAM_FIX.get(name) or reg.canon(name, strict=False, quiet=True)


# ---------------------------------------------------------------- Biwenger
BW_STATUS = {"injured": "out", "doubt": "doubtful", "sanctioned": "suspended", "warned": "warned", "ok": "available"}


def parse_biwenger(data: dict, div: str, reg: TeamRegistry) -> list[Status]:
    d = data.get("data", data)
    teams = {str(k): v.get("name", "") for k, v in (d.get("teams") or {}).items()}
    updated = ""          # 接口里的 update 字段是市场刷新时间，不是伤停更新时间；用抓取时间
    out = []
    for p in (d.get("players") or {}).values():
        st = BW_STATUS.get(str(p.get("status", "ok")))
        if st is None or st == "available":
            continue
        team = _team(reg, teams.get(str(p.get("teamID")), ""))
        if not team:
            continue
        out.append(Status("biwenger", div, team, str(p.get("name", "")).strip(), st,
                          str(p.get("statusInfo") or ""), None, updated))
    return out


def fetch_biwenger(http: Http, div: str, reg: TeamRegistry, ttl: float = 1800) -> list[Status]:
    from ..util.robots import robots_allowed
    slug, score = BIWENGER_SLUG[div]
    if not robots_allowed(http, BIWENGER.format(slug=slug)):      # P1-8
        log.warning("robots.txt 不允许，跳过 Biwenger %s", div)
        return []
    try:
        js = http.get_json(BIWENGER.format(slug=slug), params={"lang": "es", "score": score}, ttl=ttl)
    except (HttpError, ValueError) as e:
        log.warning("Biwenger %s 获取失败：%s", div, e)
        return []
    return parse_biwenger(js or {}, div, reg)


# ---------------------------------------------------------------- FútbolFantasy
_PCT = re.compile(r"(\d{1,3})\s*%")
_UPDATED = re.compile(r"Actualizado el (\d{2})/(\d{2})/(\d{4})")


def parse_ff_injuries(html: str | bytes, div: str, reg: TeamRegistry) -> list[Status]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    text = soup.get_text(" ", strip=True)
    m = _UPDATED.search(text)
    updated = f"{m.group(3)}-{m.group(2)}-{m.group(1)}T00:00:00+00:00" if m else ""
    out = []
    for sec in soup.select("section.mod.lesionados, section.mod"):
        head = sec.select_one("header a")
        team = _team(reg, head.get_text(strip=True)) if head else None
        if not team:
            continue
        for el in sec.select("div.elemento.lesionado"):
            name_el = el.select_one("a.jugador")
            if not name_el:
                continue
            status_txt = (el.select_one(".rounded-card__status") or el).get_text(" ", strip=True)
            low = status_txt.lower()
            if low.startswith("baja"):
                st = "out"
            elif low.startswith("duda"):
                st = "doubtful"
            elif "alta" in low or "disponible" in low:
                st = "available"
            else:
                st = "doubtful"
            pct_el = el.select_one(".probabilidad-widget")
            pm = _PCT.search(pct_el.get_text(" ", strip=True)) if pct_el else None
            inj_el = el.select_one(".comentario span.lesion") or el.select_one(".comentario")
            injury = inj_el.get_text(" ", strip=True) if inj_el else ""
            phase = el.select_one(".is-current")
            detail = "; ".join(x for x in (injury, status_txt) if x) + (f"; fase: {phase.get_text(' ', strip=True)}" if phase else "")
            out.append(Status("futbolfantasy", div, team, name_el.get_text(strip=True), st, detail,
                              float(pm.group(1)) if pm else None, updated))
    return out


def parse_ff_sanctions(html: str | bytes, div: str, reg: TeamRegistry) -> list[Status]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    out = []
    for sec in soup.select("section.mod"):
        head = sec.select_one("header a")
        team = _team(reg, head.get_text(strip=True)) if head else None
        if not team:
            continue
        for el in sec.select("div.elemento.sancionado"):
            name_el = el.select_one("a.jugador")
            if not name_el:
                continue
            why = (el.select_one("span.sancion") or el).get_text(" ", strip=True)
            out.append(Status("futbolfantasy", div, team, name_el.get_text(strip=True), "suspended", why))
    return out


def fetch_futbolfantasy(http: Http, div: str, reg: TeamRegistry, ttl: float = 1800) -> list[Status]:
    from ..util.robots import robots_allowed
    base = FF_BASE[div]
    out: list[Status] = []
    for path, parser in (("/lesionados", parse_ff_injuries), ("/sancionados", parse_ff_sanctions)):
        if not robots_allowed(http, base + path):                   # P1-8
            log.warning("robots.txt 不允许，跳过 FútbolFantasy %s%s", div, path)
            continue
        try:
            r = http.get(base + path, ttl=ttl)
        except HttpError as e:
            log.warning("FútbolFantasy %s%s 获取失败：%s", div, path, e)
            continue
        if r is None or r.status_code != 200:
            log.warning("FútbolFantasy %s%s 返回 %s", div, path, None if r is None else r.status_code)
            continue
        out += parser(r.content, div, reg)
    return out


def fetch_all(http: Http, reg: TeamRegistry, divs=("SP1", "SP2"), sources=("biwenger", "futbolfantasy"),
              ttl: float = 1800) -> list[Status]:
    out: list[Status] = []
    for div in divs:
        if "biwenger" in sources:
            out += fetch_biwenger(http, div, reg, ttl)
        if "futbolfantasy" in sources:
            out += fetch_futbolfantasy(http, div, reg, ttl)
    return out
