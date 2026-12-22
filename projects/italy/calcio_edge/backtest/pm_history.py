"""Polymarket 历史数据：已结束的意甲 / 意乙比赛（Gamma）+ 每个盘口开赛前的小时级价格（data-api v2 prices-history；
CLOB 的 prices-history 2026-12 停用，之前取的缓存照用）。

用来做“自己的模型 vs Polymarket 当时的价格”回测，全程不用博彩公司赔率。
价格历史里同一盘口 YES、NO 两边的价格相加等于 1（是中间价），真实买入价要再加半个买卖价差。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from ..data.polymarket import GAMMA, event_kickoff, is_side_event, parse_event, price_points

HISTORY_HOURS_BEFORE = 72  # 取开赛前 3 天的价格


def _get(url: str, params: dict, tries: int = 4, timeout: float = 30.0):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "calcio-edge/0.1"})
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"retryable {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2.0 * (k + 1))


def _closed_window(series_id: str, lo: pd.Timestamp, hi: pd.Timestamp) -> list[dict]:
    """一个时间窗内的已结束赛事。Gamma 的 offset 有上限（约 2000）：超了就把窗口对半分再取。"""
    out = []
    for off in range(0, 10000, 100):
        try:
            batch = _get(f"{GAMMA}/events", {"series_id": series_id, "closed": "true", "limit": 100, "offset": off,
                                             "end_date_min": lo.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                             "end_date_max": hi.strftime("%Y-%m-%dT%H:%M:%SZ")})
        except requests.HTTPError:
            if off == 0 or hi - lo < pd.Timedelta(hours=12):
                raise
            mid = lo + (hi - lo) / 2
            return _closed_window(series_id, lo, mid) + _closed_window(series_id, mid, hi)
        out.extend(batch)
        if len(batch) < 100:
            break
    return out


def closed_events(series_id: str, start, end, cache: str | Path | None = None, window_days: int = 31) -> list[dict]:
    """某个联赛在 [start, end] 之间已结束的全部赛事（主赛事 + More Markets；角球、球员道具等附属赛事不保留）。
    按月分窗口抓（Gamma 的翻页有上限），按赛事 id 去重。"""
    p = Path(cache) if cache else None
    if p and p.exists():
        return json.loads(p.read_text("utf-8"))
    out, seen = [], set()
    lo, end_ = pd.Timestamp(start), pd.Timestamp(end)
    while lo < end_:
        hi = min(lo + pd.Timedelta(days=window_days), end_)
        for ev in _closed_window(series_id, lo, hi):
            key = ev.get("id") or ev.get("slug") or json.dumps(ev, sort_keys=True)[:200]
            if key in seen:
                continue
            seen.add(key)
            # 角球、球员道具等附属赛事不是进球盘，体积却占九成：不保留
            if not is_side_event(ev):
                out.append(ev)
        lo = hi
    if p:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False), "utf-8")
        tmp.replace(p)
    return out


def market_tokens(events: list[dict]) -> list[dict]:
    """每个能定价的全场盘口：YES token、开赛时间、Polymarket 的结算结果（YES 赢 = 1）。"""
    rows = []
    for ev in events:
        ko = event_kickoff(ev)
        home, away, parsed = parse_event(ev)
        if ko is None or not parsed:
            continue
        raw = {}
        for m in ev.get("markets", []):
            toks = [str(t) for t in json.loads(m["clobTokenIds"])] if isinstance(m.get("clobTokenIds"), str) else m.get("clobTokenIds") or []
            prices = json.loads(m["outcomePrices"]) if isinstance(m.get("outcomePrices"), str) else m.get("outcomePrices") or []
            for t, pr in zip(toks, prices):
                raw[str(t)] = float(pr)
        for p in parsed:
            rows.append({"yes_token": p["yes_token"], "no_token": p["no_token"], "kickoff": ko, "home_pm": home,
                         "away_pm": away, "question": p["question"], "yes_result": raw.get(p["yes_token"])})
    return rows


def fetch_histories(tokens: list[tuple[str, pd.Timestamp]], cache_dir: str | Path, workers: int = 8, log=print,
                    hours_before: float = HISTORY_HOURS_BEFORE, hours_after: float = 1.0, fidelity: int = 60) -> dict:
    """每个 YES token 开赛前 72 小时到开赛后 1 小时的价格（按 token 缓存）。返回 {token: [(时间戳秒, 价格), ...]}。
    hours_before / hours_after / fidelity（分钟）可以改，例如开球前 3 小时、10 分钟一个点（换一个缓存目录）。"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(item):
        tok, ko = item
        f = cache_dir / f"{tok[-24:]}.json"
        if f.exists():
            try:
                return tok, json.loads(f.read_text("utf-8"))
            except ValueError:
                pass
        ts = int(pd.Timestamp(ko).tz_localize("UTC").timestamp())
        try:
            pts = price_points(tok, int(ts - hours_before * 3600), int(ts + hours_after * 3600),
                               int(fidelity * 60), get=_get)
        except Exception:  # noqa: BLE001
            return tok, None
        f.write_text(json.dumps(pts), "utf-8")
        return tok, pts

    out, t0 = {}, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, (tok, pts) in enumerate(ex.map(one, tokens), 1):
            out[tok] = pts
            if log and k % 500 == 0:
                log(f"  价格历史 {k}/{len(tokens)}（{time.time() - t0:.0f} 秒）")
    return out


def price_at(points: list | None, ts: int, max_age_hours: float = 3.0) -> float | None:
    """ts 之前（含）最近的一个价格；太旧（超过 max_age_hours）就当没有。"""
    if not points:
        return None
    best = None
    for t, p in points:
        if t <= ts:
            best = (t, p)
        else:
            break
    if best is None or ts - best[0] > max_age_hours * 3600:
        return None
    return best[1]


def trade_cache_file(cache_dir: Path, cid: str) -> Path:
    """成交缓存文件。以前只用 condition_id 的后 24 位当文件名；2026-12 起 Polymarket 新盘口的 id 后半截全是 0，
    会撞名（148 个意乙盘口共用一个文件），所以改用完整 id。旧文件只在后 24 位像随机串时才沿用。"""
    full = cache_dir / f"{cid.removeprefix('0x')}.json"
    legacy = cache_dir / f"{cid[-24:]}.json"
    if not full.exists() and legacy.exists() and cid[-24:].count("0") < 12:
        return legacy
    return full


def _shape(rows: list, with_side: bool) -> list:
    """缓存里每行 4 个元素（旧：时间、token、价格、数量）或 5 个（2026-12-14 起多存买卖方向 BUY / SELL）。
    with_side=False 时统一给 4 个元素（回测等老代码按 4 个解包）；True 时给 5 个，旧缓存的方向是 None。"""
    if with_side:
        return [list(x[:4]) + [x[4] if len(x) > 4 else None] for x in rows]
    return [list(x[:4]) for x in rows]


def fetch_trades(condition_ids: list[str], cache_dir: str | Path, workers: int = 8, refresh: bool = False,
                 with_side: bool = False, get=None) -> dict:
    """每个盘口的全部成交（data-api v2）：{condition_id: [(时间戳秒, token, 价格, 数量[, 买卖方向]), ...]}，按盘口缓存。
    refresh=True 时不用缓存、重新抓（盘口还在交易时缓存会过时）。新写的缓存每行多存一个买卖方向（with_side 见 _shape）。"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    get = get or _get

    def one(cid):
        f = trade_cache_file(cache_dir, cid)
        if f.exists() and not refresh:
            try:
                return cid, _shape(json.loads(f.read_text("utf-8")), with_side)
            except ValueError:
                pass
        f = cache_dir / f"{cid.removeprefix('0x')}.json"
        out, params = [], {"conditionId": cid, "limit": 500}
        for _ in range(40):
            try:
                j = get("https://data-api.polymarket.com/v2/trades", params)
            except Exception:  # noqa: BLE001
                return cid, None
            out += [(int(x["timestamp"]), str(x["token_id"]), float(x["price"]), float(x["size"]),
                     (str(x.get("side") or "").upper() or None)) for x in j.get("data", [])]
            pg = j.get("pagination", {})
            if not pg.get("has_more"):
                break
            params = {"conditionId": cid, "limit": 500,
                      **({"cursor": pg["next_cursor"]} if pg.get("next_cursor") else {"offset": pg.get("offset", 0) + 500})}
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps(out), "utf-8")
        tmp.replace(f)
        return cid, _shape(out, with_side)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(one, condition_ids))


__all__ = ["closed_events", "market_tokens", "fetch_histories", "fetch_trades", "price_at"]
