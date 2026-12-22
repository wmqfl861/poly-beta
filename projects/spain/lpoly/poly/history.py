"""Polymarket 历史：已结束比赛的全场盘口和开球前成交价，用来检验模型能不能赢 Polymarket 的真实价格。

每个二元盘口只取第一个代币（是 / 大球 / 主队方向），另一边的价格 = 1 − 它。
价格取开球前 24 / 3 / 1 小时那一刻之前最近的一个价格点（最多往前找 24 小时），来自 data-api v2 prices-history
（买卖中间价，5 分钟一档；旧的 CLOB /prices-history 已下线）。
结果存 data/pm_hist.pkl，重复运行只补新结束的比赛。
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..util.io import atomic_to_pickle
from .gamma import Gamma, _ts, base_slug_of
from .mapping import check_unique_payoffs, map_market, market_family

log = logging.getLogger(__name__)

CODES = {"SP1": "lal", "SP2": "es2"}
from .mapping import BT_LINES as LINES  # noqa: E402  回测覆盖的盘口线（和 bets.bt_universe 同一口径）
HORIZONS = (24, 3, 1)


def closed_markets(gamma: Gamma, divs=("SP1", "SP2"), pages: int = 80) -> pd.DataFrame:
    """已结束比赛的全场盘口（每个二元盘口只取第一个代币）。2026-12-14 起：同一场比赛的事件按 base_slug 合并（P0-2），
    盘口归属用原名 / 缩写 / slug 判断并去掉重复兑付（P0-1），保留全部盘口线（加 line 列，研究时再筛，P0-5）。"""
    rows = []
    sports = gamma.sports()
    for div in divs:
        code = CODES[div]
        entry = next((s for s in sports if str(s.get("sport", "")).lower() == code), None)
        if not entry or not entry.get("series"):
            log.warning("Gamma /sports 里没找到 %s", code)
            continue
        evs = []
        for sid in str(entry["series"]).split(","):
            evs += gamma._events_keyset(pages=pages, series_id=int(sid), closed="true")
        games: dict[str, dict] = {}
        for e in evs:
            slug = str(e.get("slug", ""))
            if not slug.startswith(code + "-") or not re.search(r"\d{4}-\d{2}-\d{2}", slug):
                continue
            base = base_slug_of(slug)
            g = games.setdefault(base, {"markets": [], "main": None, "teams_ev": None})
            if slug == base:
                g["main"] = e
            if g["teams_ev"] is None and Gamma._has_teams(e):
                g["teams_ev"] = e
            g["markets"] += e.get("markets") or []
        for base, g in games.items():
            e = g["main"] or g["teams_ev"]
            if e is None:
                continue
            te = g["teams_ev"] or e
            hr, ar = gamma._teams_from_event(te, str(te.get("title", "")))
            if not ar:
                continue
            h_ab, a_ab = Gamma._abbrs(te)
            home, away = gamma.reg.canon_or_raw(hr, quiet=True), gamma.reg.canon_or_raw(ar, quiet=True)
            ko = next((k for k in (_ts(m.get("gameStartTime")) or _ts(m.get("eventStartTime")) for m in g["markets"]) if k), None)
            if ko is None:
                continue
            seen = set()
            game_outs = []
            for m in g["markets"]:
                mid = str(m.get("id") or m.get("conditionId"))
                if mid in seen:
                    continue
                seen.add(mid)
                outs, why = map_market({**m, "closed": False, "active": True}, home, away, gamma.reg, 0.05,
                                       hr, ar, h_ab, a_ab)
                if why or not outs:
                    continue
                o = outs[0]
                fam = market_family(o.outcome)
                if fam not in ("moneyline", "totals", "btts", "spreads", "team_totals"):
                    continue
                game_outs.append((o, m))
            keep, drop = check_unique_payoffs([o for o, _ in game_outs])
            keep_ids = {o.token_id for o in keep}
            for o, m in game_outs:
                if o.token_id not in keep_ids:
                    continue
                fam = market_family(o.outcome)
                rows.append({"div": div, "slug": base, "home": home, "away": away, "kickoff": ko,
                             "market_id": str(m.get("id") or m.get("conditionId")),
                             "family": fam, "token": o.token_id, "outcome": json.dumps(o.outcome.to_dict()),
                             "label": o.outcome.label(home, away), "line": o.outcome.line,
                             "volume": float(m.get("volume") or m.get("volumeNum") or 0), "fee_rate": o.fee_rate})
    return pd.DataFrame(rows)


def in_bt_lines(df: pd.DataFrame) -> pd.Series:
    """回测覆盖的盘口线（总进球 2.5、让球 ±1.5、单队进球 1.5；胜平负、双方进球不分线）。没有 line 列的旧数据全部算在内。"""
    if "line" not in df:
        return pd.Series(True, index=df.index)
    ok = ~df["family"].isin(list(LINES))
    for fam, xs in LINES.items():
        ok |= (df["family"] == fam) & df["line"].abs().isin(list(xs))
    return ok


def price_at(hist: list[tuple[int, float]] | None, ts: int, max_age: float = 24 * 3600) -> float:
    if not hist:
        return np.nan
    before = [(t, v) for t, v in hist if t <= ts]
    if not before or ts - before[-1][0] > max_age:
        return np.nan
    return before[-1][1]


def _needs_refetch(df: pd.DataFrame) -> pd.Series:
    """已有行里没有价格的（n_pts == 0 或三档价格全空），下次重取（P0-5）。"""
    cols = [f"p_{h}h" for h in HORIZONS if f"p_{h}h" in df]
    empty = df[cols].isna().all(axis=1) if cols else pd.Series(True, index=df.index)
    if "n_pts" in df:
        empty |= df["n_pts"].fillna(0) <= 0
    return empty


def update_history(gamma: Gamma, clob, path: str | Path, workers: int = 8,
                   min_interval: float = 0.05) -> pd.DataFrame:
    """补新结束的比赛。价格用 data-api v2 prices-history（clob.price_history，旧的 CLOB 接口已下线 410）。
    取不到价格的代币不写入（下次再试）；已有行里没价格的也重取。结果的 attrs 里有 n_new / n_missing。"""
    path = Path(path)
    old = pd.read_pickle(path) if path.exists() else pd.DataFrame()
    if not old.empty:
        redo = _needs_refetch(old)
        if redo.any():
            log.info("已有 %d 个代币没有价格，重取", int(redo.sum()))
            old = old[~redo].reset_index(drop=True)
    have = set(old["token"]) if not old.empty else set()
    mk = closed_markets(gamma)
    new = mk[~mk["token"].isin(have)] if not mk.empty else mk
    log.info("Polymarket 已结束盘口 %d 个，新增 %d 个，开始取价格历史", len(mk), len(new))
    n_new, n_missing = len(new), 0
    if not new.empty:
        http = clob.http
        http.set_min_interval(re.sub(r"^https?://", "", clob.data_base).split("/")[0], min_interval)

        def fetch(r):
            ko = int(pd.Timestamp(r.kickoff).timestamp())
            return clob.price_history(r.token, int(ko - 4 * 86400), ko - 60, ttl=None)
        hist = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch, r): r.token for r in new.itertuples()}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    hist[futs[f]] = f.result()
                except Exception as e:  # noqa: BLE001
                    log.debug("价格历史失败 %s：%s", futs[f], e)
                    hist[futs[f]] = []
                if i % 1000 == 0:
                    log.info("价格历史 %d/%d", i, len(futs))
        new = new.copy()
        for h in HORIZONS:
            new[f"p_{h}h"] = [price_at(hist.get(r.token), int(r.kickoff.timestamp()) - h * 3600) for r in new.itertuples()]
        new["n_pts"] = [len(hist.get(t) or []) for t in new["token"]]
        ko_ts = [int(r.kickoff.timestamp()) for r in new.itertuples()]
        new["min_after_24h"] = [min([v for t, v in (hist.get(tok) or []) if t >= k - 24 * 3600], default=np.nan)
                                for tok, k in zip(new["token"], ko_ts)]
        new["p_close"] = [float(np.median(v)) if (v := [x for t, x in (hist.get(tok) or []) if t >= k - 1800]) else np.nan
                          for tok, k in zip(new["token"], ko_ts)]
        got = _needs_refetch(new)
        n_missing = int(got.sum())
        new = new[~got]
        log.info("新增 %d 个代币，取不到价格 %d 个（不写入，下次再试）", n_new, n_missing)
        if not new.empty:
            old = pd.concat([old, new], ignore_index=True) if not old.empty else new.reset_index(drop=True)
            atomic_to_pickle(old, path)
    old.attrs["n_new"], old.attrs["n_missing"] = n_new, n_missing
    return old
