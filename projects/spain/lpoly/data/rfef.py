"""RFEF 纪律委员会每轮公告（PDF）：解析停赛名单。

公告里每条停赛形如：
  GUDELJ, NEMANJA "GUDELJ" (Getafe CF ) 1 partido de suspensión por Acumulación de amonestaciones ...
第 J 轮的公告对应第 J 轮比赛中的红黄牌，停赛从该队下一场联赛开始执行。
URL 模板可在 config.yaml 的 rfef.url_templates 修改（西乙文件名若不同，改这里即可）。

2026-12-14 起（P0-3）：只解析“I JUGADORES”一节（教练、代表、俱乐部另起一节，不是球员）；每条带公告页眉的
round_date；同一球员同一份公告里的多条处罚场数相加；停赛是否还在执行按“日期顺序”判断（active_suspensions）：
吃牌的那场 = 该队开球时间不晚于 round_date 次日 23:59 的最后一场，之后每踢一场服完一场。
以前用“已踢场数 + 1”推轮次，球队有延期比赛时会把停赛算到错的一场。
"""
from __future__ import annotations

import io
import logging
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from ..teams import TeamRegistry
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)

_ENTRY = re.compile(
    r"([A-ZÁÉÍÓÚÜÑÇ][A-ZÁÉÍÓÚÜÑÇ'´`\-\. ]+,\s*[A-ZÁÉÍÓÚÜÑÇ][A-ZÁÉÍÓÚÜÑÇ'´`\-\. ]*)\s*[\"“”]([^\"“”]+)[\"“”]\s*"
    r"\(([^)]+?)\s*\)\s*(\d+)\s+partidos?\s+de\s+suspensi[oó]n\s+por\s+([^.,(]+)",
    flags=re.I,
)


def pdf_text(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover
        log.warning("未安装 pypdf，无法解析 RFEF 公告（pip install pypdf）")
        return ""
    reader = PdfReader(io.BytesIO(content))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


_HEADER = re.compile(r"JORNADA:\s*(\d+)\s*\((\d{2})-(\d{2})-(\d{4})\)")
_PLAYERS = re.compile(r"\bI\s*[-.]*\s*JUGADORES\b", flags=re.I)
_NEXT_SECTION = re.compile(r"\b(?:II|III|IV|V|VI|VII)\s*[-.]+\s*[A-ZÁÉÍÓÚ]{4,}")


def players_section(text: str) -> str:
    """只保留“I JUGADORES”一节（到下一个罗马数字节标题为止，如 “II-CLUBES”“III-DELEGADOS”）。"""
    flat = re.sub(r"\s+", " ", text or "")
    m = _PLAYERS.search(flat)
    start = m.end() if m else 0
    m2 = _NEXT_SECTION.search(flat, start)
    return flat[start: m2.start()] if m2 else flat[start:]


def round_date(text: str) -> pd.Timestamp | None:
    """页眉 “JORNADA:16 (29-11-2026)” → 2026-11-29（解析不出返回 None）。"""
    m = _HEADER.search(re.sub(r"\s+", " ", text or ""))
    if not m:
        return None
    try:
        return pd.Timestamp(year=int(m.group(4)), month=int(m.group(3)), day=int(m.group(2)))
    except ValueError:
        return None


def _parse_entries(flat: str, registry: TeamRegistry | None) -> list[dict]:
    out = []
    for m in _ENTRY.finditer(flat):
        full, nick, team_raw, n, reason = m.groups()
        # 去掉粘在名字前面的小节标题（如 “POR DOBLE AMONESTACIÓN Y CONSIGUIENTE EXPULSIÓN MARCHAL GARCIA, ALEX”）
        full = re.sub(r"^.*\b(AMONESTACI[OÓ]N(?:ES)?|SUSPENSI[OÓ]N|PARTIDOS?|EXPULSI[OÓ]N|SANCI[OÓ]N(?:ES)?)\b\s*",
                      "", full, flags=re.I)
        reason_l = reason.lower()
        kind = ("accumulation" if "acumulaci" in reason_l else
                "red" if ("expulsi" in reason_l or "roja" in reason_l) else "other")
        out.append({
            "player_full": full.strip(), "player": nick.strip(),
            "team_raw": team_raw.strip(),
            "team": registry.canon_or_raw(team_raw.strip()) if registry else team_raw.strip(),
            "matches": int(n), "kind": kind, "reason": reason.strip(),
        })
    return out


def parse_sanctions(text: str, registry: TeamRegistry | None = None, players_only: bool = True) -> list[dict]:
    """公告文字 → 球员停赛列表。同一球员同一份公告里的多条处罚（如累计黄牌 1 场 + 另一条 1 场）场数相加。
    每条带 round_date（公告页眉的日期，解析不出为 None）。"""
    flat = players_section(text) if players_only else re.sub(r"\s+", " ", text)
    rd = round_date(text)
    agg: dict[tuple[str, str], dict] = {}
    for it in _parse_entries(flat, registry):
        k = (it["team"], it["player_full"].upper())
        if k in agg:
            agg[k]["matches"] += it["matches"]
            agg[k]["reason"] = agg[k]["reason"] + "；" + it["reason"]
            if it["kind"] != agg[k]["kind"]:
                agg[k]["kind"] = "multiple"
        else:
            agg[k] = {**it, "round_date": rd}
    return list(agg.values())


class RFEF:
    def __init__(self, http: Http, registry: TeamRegistry, url_templates: dict[str, str]):
        self.http = http
        self.reg = registry
        self.tpl = url_templates

    def round_sanctions(self, div: str, jornada: int) -> list[dict]:
        tpl = self.tpl.get(div)
        if not tpl:
            return []
        url = tpl.format(j=jornada)
        from ..util.robots import robots_allowed
        if not robots_allowed(self.http, url):                        # P1-8
            return []
        try:
            r = self.http.get(url, ttl=-1, allow_status=(404, 403))
        except HttpError:
            return []
        if r is None or r.status_code != 200 or not r.content.startswith(b"%PDF"):
            return []
        items = parse_sanctions(pdf_text(r.content), self.reg)
        for it in items:
            it["jornada"] = jornada
            it["div"] = div
        return items

    def active_suspensions(self, div: str, team_matches: dict[str, list], lookback: int = 6,
                           tz: str = "Europe/Madrid", as_of=None) -> dict[str, list[dict]]:
        """team_matches[球队] = 该队本赛季已完赛联赛的开球时间（UTC，升序）。返回还没服完的停赛：
        {球队: [{player, player_full, matches, served, remaining, round_date, jornada, reason}]}。
        要抓的轮次：从“各队已踢场数的最大值 − lookback”到“最大值 + 1”（404 跳过）；解析不出页眉日期的公告整份跳过。"""
        if not team_matches:
            return {}
        played = max((len(v) for v in team_matches.values()), default=0)
        out: dict[str, list[dict]] = {}
        zone = ZoneInfo(tz)
        now = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        for j in range(max(1, played - lookback), played + 2):
            items = self.round_sanctions(div, j)
            if not items:
                continue
            if any(it.get("round_date") is None for it in items):
                log.info("RFEF %s 第 %d 轮公告解析不出页眉日期，整份跳过", div, j)
                continue
            rd0 = pd.Timestamp(items[0]["round_date"])
            if pd.Timestamp(datetime(rd0.year, rd0.month, rd0.day, 23, 59, tzinfo=zone) + timedelta(days=1)) > now:
                continue          # 这一轮（含周一）还没踢完：公告不会早于这个时间发布，有的话也不用
            for s in items:
                kos = sorted(pd.Timestamp(k) for k in team_matches.get(s["team"], []))
                if not kos:
                    continue
                rd = pd.Timestamp(s["round_date"])
                cutoff = pd.Timestamp(datetime(rd.year, rd.month, rd.day, 23, 59, tzinfo=zone) + timedelta(days=1))
                before = [k for k in kos if k <= cutoff]
                if not before:
                    continue
                t0 = before[-1]                                   # 吃牌的那一场
                served = sum(1 for k in kos if k > t0)
                remaining = int(s["matches"]) - served
                if remaining > 0:
                    out.setdefault(s["team"], []).append({**s, "served": served, "remaining": remaining,
                                                          "card_match": t0.isoformat()})
        return out

    def suspended(self, div: str, team_next_round: dict[str, int], lookback: int = 6) -> dict[str, list[dict]]:
        """旧接口（按“下一轮”推算，有补赛时会错；2026-12-14 起 pipeline 不再用它，保留给旧脚本）。"""
        if not team_next_round:
            return {}
        latest = max(team_next_round.values()) - 1
        out: dict[str, list[dict]] = {}
        for j in range(max(1, latest - lookback + 1), latest + 1):
            for s in self.round_sanctions(div, j):
                nxt = team_next_round.get(s["team"])
                if nxt is not None and j < nxt <= j + s["matches"]:
                    out.setdefault(s["team"], []).append(s)
        return out
