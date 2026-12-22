"""The Odds API（免费 500 credits/月）：法甲 soccer_france_ligue_one、法乙 soccer_france_ligue_two。

单次花费 = 盘口数 × 地区数。默认 h2h + totals、eu 地区 → 每次 2 credits。
博彩赔率只作参考（分歧标注、赛后评估），所以用磁盘缓存控制频率：离最近开球越近缓存越短
（odds_api.cache_minutes：>30 小时 far、2–30 小时 day、<2 小时 near）；scan --offline 只用缓存；
剩余额度低于 odds_api.min_remaining 时也只用缓存。
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..model.market_blend import devig_power
from ..teams import canonical_team

log = logging.getLogger(__name__)

DEFAULT_PRIORITY = ["pinnacle", "betfair_ex_eu", "betfair_ex_uk", "matchbook", "smarkets"]
DEFAULT_CACHE_MINUTES = {"far": 360, "day": 120, "near": 30}
STATUS_ORDER = ("ok", "cache", "stale", "missing")  # 由好到差：本次请求 / 未过期缓存 / 过期缓存 / 没有数据


def cache_ttl_minutes(cache_minutes: dict | None, hours_to_kickoff: float | None) -> float:
    """缓存时限（分钟）：离最近开球 >30 小时用 far，2–30 小时用 day，<2 小时用 near。"""
    cm = {**DEFAULT_CACHE_MINUTES, **(cache_minutes or {})}
    if hours_to_kickoff is None:
        return float(cm["far"])
    return float(cm["near"] if hours_to_kickoff < 2 else cm["day"] if hours_to_kickoff <= 30 else cm["far"])


def _to_int(x) -> int | None:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class OddsApi:
    """cache_dir：每个联赛一个缓存文件 <sport_key>.json（响应、抓取时间、剩余额度）+ _quota.json（最近一次的剩余额度）。
    cache_only=True：一律不联网（scan --offline）；没有 key 时也只读缓存。min_remaining：已知剩余额度低于它时只用缓存。
    每次 odds() 的结果来源记在 self.status[sport_key]：{"status": ok|cache|stale|missing, "age_min", "remaining", "error"}。"""

    def __init__(self, key: str, base_url: str = "https://api.the-odds-api.com/v4", session=None,
                 cache_dir: str | Path | None = None, cache_only: bool = False, min_remaining: int = 0):
        if not key and not cache_dir:
            raise ValueError("The Odds API key 未配置（config.yaml → odds_api.key）")
        self.key = key
        self.base = base_url.rstrip("/")
        self.s = session or requests.Session()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_only = bool(cache_only or not key)
        self.min_remaining = int(min_remaining or 0)
        self.remaining = None
        self.calls = 0
        self.status: dict[str, dict] = {}

    # ---- 缓存 ----
    def _read(self, name: str) -> dict | None:
        if self.cache_dir is None or not (self.cache_dir / name).exists():
            return None
        try:
            return json.loads((self.cache_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def known_remaining(self) -> int | None:
        """最近一次请求返回的剩余额度（账户级，跨联赛共用）。"""
        if self.remaining is not None:
            return _to_int(self.remaining)
        return _to_int((self._read("_quota.json") or {}).get("remaining"))

    @staticmethod
    def _age_min(cached: dict | None) -> float | None:
        try:
            t = datetime.fromisoformat(cached["fetched_at"])
            t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        except (KeyError, TypeError, ValueError):
            return None
        return (datetime.now(timezone.utc) - t).total_seconds() / 60

    def _note(self, sport_key: str, status: str, cached: dict | None, error: str | None = None) -> None:
        age = self._age_min(cached)
        self.status[sport_key] = {"status": status, "age_min": None if age is None else round(age, 1),
                                  "remaining": self.known_remaining(), "error": error}

    def _offline_reason(self) -> str | None:
        """不能联网的原因（None = 可以请求）。"""
        if self.cache_only:
            return "离线模式只用缓存" if self.key else "没有配置 key，只用缓存"
        rem = self.known_remaining()
        if self.min_remaining and rem is not None and rem < self.min_remaining:
            return f"剩余额度 {rem} 低于 {self.min_remaining}，只用缓存"
        return None

    def odds(self, sport_key: str, regions: str = "eu", markets: str = "h2h,totals",
             max_age_minutes: float | None = None) -> list:
        """该联赛所有比赛的赔率。缓存未超过 max_age_minutes 直接用（status = cache）；不能联网（cache_only、额度不够）
        时用缓存，哪怕已过期（stale；没有缓存 = missing，返回 []）；请求失败时退回旧缓存，没有缓存才抛出异常。"""
        name = f"{sport_key}.json"
        cached = self._read(name)
        if cached is not None and (cached.get("regions"), cached.get("markets")) != (regions, markets):
            cached = {**cached, "fetched_at": None}  # 参数变了：只能当过期缓存用
        age = self._age_min(cached)
        if age is not None and max_age_minutes is not None and age <= max_age_minutes:
            self._note(sport_key, "cache", cached)
            return cached.get("data") or []
        why = self._offline_reason()
        if why:
            self._note(sport_key, "stale" if cached else "missing", cached, why)
            return (cached.get("data") or []) if cached else []
        try:
            r = self.s.get(f"{self.base}/sports/{sport_key}/odds",
                           params={"apiKey": self.key, "regions": regions, "markets": markets,
                                   "oddsFormat": "decimal"}, timeout=30)
            self.calls += 1
            r.raise_for_status()
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            msg = f"{type(e).__name__}: {str(e)[:200]}".replace(self.key, "***")  # 错误信息里的 URL 带 apiKey
            self._note(sport_key, "stale" if cached else "missing", cached, msg)
            if cached:
                log.warning("The Odds API %s 请求失败，改用旧缓存：%s", sport_key, msg)
                return cached.get("data") or []
            raise RuntimeError(msg) from None
        self.remaining = r.headers.get("x-requests-remaining")
        log.info("The Odds API remaining credits: %s", self.remaining)
        now = datetime.now(timezone.utc).isoformat()
        if self.cache_dir is not None:
            try:
                _write_json(self.cache_dir / name, {"fetched_at": now, "regions": regions, "markets": markets,
                                                    "remaining": self.remaining, "data": data})
                _write_json(self.cache_dir / "_quota.json", {"remaining": self.remaining, "at": now})
            except OSError as e:
                log.warning("The Odds API 缓存写入失败：%s", e)
        self._note(sport_key, "ok", {"fetched_at": now})
        return data


def _h2h_from_book(book: dict, home: str, away: str):
    for m in book.get("markets") or []:
        if m.get("key") != "h2h":
            continue
        prices = {o.get("name"): o.get("price") for o in m.get("outcomes") or []}
        h, d, a = prices.get(home), prices.get("Draw"), prices.get(away)
        if h and d and a:
            return float(h), float(d), float(a)
    return None


def _totals_from_book(book: dict):
    """该庄家的主盘大小球：(盘口线, 大赔率, 小赔率)。有多条线时取大小赔率最接近的一条。"""
    best = None
    for m in book.get("markets") or []:
        if m.get("key") != "totals":
            continue
        by_line: dict = {}
        for x in m.get("outcomes") or []:
            try:
                by_line.setdefault(float(x.get("point")), {})[x.get("name")] = float(x.get("price"))
            except (TypeError, ValueError):
                continue
        for line, o in by_line.items():
            if o.get("Over") and o.get("Under") and o["Over"] > 1 and o["Under"] > 1:
                cand = (abs(o["Over"] - o["Under"]), line, o["Over"], o["Under"])
                if best is None or cand < best:
                    best = cand
    return None if best is None else best[1:]


def _ou25_from_book(book: dict):
    t = _totals_from_book(book)
    return (t[1], t[2]) if t and t[0] == 2.5 else None


def consensus(events: list, priority=None) -> dict:
    """每场比赛给出一组"市场概率"：优先尖锐庄家，否则取所有庄家去水概率的中位数。

    返回 {(home, away, 'YYYY-MM-DD'): {'home','draw','away','over25'?, 'source', 'snapshot'}}
    """
    priority = priority or DEFAULT_PRIORITY
    out = {}
    for ev in events:
        try:
            home_raw, away_raw = ev.get("home_team", ""), ev.get("away_team", "")
            home, away = canonical_team(home_raw) or home_raw, canonical_team(away_raw) or away_raw
            day = (ev.get("commence_time") or "")[:10]
            books = {b.get("key"): b for b in ev.get("bookmakers") or []}
            chosen = next((books[k] for k in priority if k in books and _h2h_from_book(books[k], home_raw, away_raw)), None)
            if chosen:
                x12 = _h2h_from_book(chosen, home_raw, away_raw)
                p = devig_power(x12)
                rec = {"home": p[0], "draw": p[1], "away": p[2], "source": chosen.get("key")}
                tot = _totals_from_book(chosen)
                if tot is None:  # 尖锐庄家没有大小球：用其余庄家最常见那条线的去水中位数
                    tot_src = [t for t in (_totals_from_book(b) for b in books.values()) if t]
                    if tot_src:
                        lines = pd.Series([t[0] for t in tot_src])
                        common = float(lines.mode().iloc[0])
                        ps_o = [devig_power((t[1], t[2]))[0] for t in tot_src if t[0] == common]
                        rec.update({"total_line": common, "over_fair": float(np.median(ps_o)),
                                    "total_source": f"median of {len(ps_o)} books"})
                else:
                    rec.update({"total_line": tot[0], "over_fair": float(devig_power((tot[1], tot[2]))[0]),
                                "total_source": chosen.get("key")})
                snap = chosen.get("last_update")
            else:
                ps, tots = [], []
                for b in books.values():
                    x12 = _h2h_from_book(b, home_raw, away_raw)
                    if x12:
                        ps.append(devig_power(x12))
                    t = _totals_from_book(b)
                    if t:
                        tots.append(t)
                if not ps:
                    continue
                med = np.median(np.array(ps), axis=0)
                med = med / med.sum()
                rec = {"home": med[0], "draw": med[1], "away": med[2], "source": f"median of {len(ps)} books"}
                if tots:
                    common = float(pd.Series([t[0] for t in tots]).mode().iloc[0])
                    ps_o = [devig_power((t[1], t[2]))[0] for t in tots if t[0] == common]
                    rec.update({"total_line": common, "over_fair": float(np.median(ps_o)),
                                "total_source": f"median of {len(ps_o)} books"})
                snap = max((b.get("last_update") or "" for b in books.values()), default="")
            rec["snapshot"] = snap or datetime.now(timezone.utc).isoformat()
            if rec.get("total_line") == 2.5:
                rec["over25"] = rec["over_fair"]  # 兼容旧字段
            out[(home, away, day)] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()}
        except (ValueError, ZeroDivisionError) as e:  # 某家庄家给出异常赔率（如 1.0 / 100，比赛进行中或停盘）：跳过这场，不影响其他场次
            log.warning("The Odds API：%s vs %s 赔率异常，跳过这场：%s", ev.get("home_team"), ev.get("away_team"), e)
    return out
