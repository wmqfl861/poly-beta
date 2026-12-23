"""前向账本（ledger 命令，审计 P3-1、P2-4、P2-5、P2-6）：取代手工账本。

1. 记录：开球后，把 signals 表里的扫描记录按三种入场口径各变成"一注一行"（UNIQUE(policy, match_key, token_id)，幂等）：
   last     = 每场比赛开球前（≥ min_lead 分钟）最后一次扫描里被接受的份额（与现行手工口径一致，作连续性对照）；
   first    = 每个份额第一次被接受即入场并持有；
   confirm2 = 连续两次扫描都通过才入场；开球前 confirm_within 分钟（默认 90）内一次通过即可。
2. 归档：这些比赛全部份额开球前的 Polymarket 分钟价（polymarket/history.py，只读、限速），写进 price_archive；
   close_mid = 开球前最后一个点（close_src = pm_1m）；取不到时退回 signals 表开球前最后一次扫描的中间价（last_scan）。
   归档失败从不影响结算。
3. 结算：赛果来自 load_history（CSV + football-data.org + ESPN），win_mask 判定；pnl 按金额，pnl_flat 按 1 单位。
4. 报表：按入场口径 × flag 视图（raw / flag_skip / flag_brief）、按日与累计、按联赛 / tier / 盘口 / 首发状态 /
   边际分桶 / 是否对照过博彩参考；平注 ROI 与区间、金额 ROI、clv_mid（收盘中间价 − 入场卖一价）、
   clv_eff（收盘中间价 − 含费价）与区间、挂单（maker）纸面模拟。

flag 视图只是记账：flag_skip = 跳过所有 flagged；flag_brief = 法甲 flagged 跳过、法乙 flagged 半注（简报现行的手工规则）。
flag 由博彩参考算出，代码不按它改变任何信号（硬约束 1）；ref_status = missing（没有参考价）的信号单独列一组，
它们的 flag=False 只表示"未对照"。
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ..betting.staking import tier_of, win_mask  # noqa: F401 — tier_of 以前定义在这里，保留这个名字
from .calibrate import _paris_day, _signal_rows

log = logging.getLogger(__name__)

POLICIES = ("last", "first", "confirm2")
VIEWS = ("raw", "flag_skip", "flag_brief")
EDGE_BUCKETS = ((-9.9, 0.03, "<3pp"), (0.03, 0.05, "3-5pp"), (0.05, 0.08, "5-8pp"), (0.08, 0.12, "8-12pp"),
                (0.12, 9.9, ">=12pp"))
LEDGER_COLS = ["policy", "match_key", "token_id", "market", "kind", "selection", "tier", "league", "kickoff",
               "entry_run_id", "entry_at", "lead_min", "p_model", "p_ref", "flag", "ref_status", "best_bid", "best_ask",
               "eff_price", "edge", "stake", "lineup_status", "maker_price", "shadow", "reason", "sample", "engine"]


def ledger_cfg(cfg: dict) -> dict:
    d = {"data_api_url": "https://data-api.polymarket.com", "max_rps": 3.0, "window_hours": 6.0,
         "archive_max_age_days": 3.0, "max_requests": 600, "min_lead_minutes": 5.0, "confirm_within_minutes": 90.0}
    d.update(cfg.get("ledger") or {})
    return d


# ---------------------------------------------------------------- 分类
def maker_price(p_used: float, best_ask: float | None, min_edge: float, tick: float = 0.01) -> float | None:
    """与 staking.evaluate_candidate 相同的挂单建议价：公平价 − 优势门槛，且不高于卖一 − 一个 tick，向下取 tick。"""
    if p_used is None or not np.isfinite(p_used):
        return None
    m = math.floor((p_used - min_edge) / tick + 1e-9) * tick
    if best_ask is not None and np.isfinite(best_ask):
        m = min(m, math.floor((best_ask - tick) / tick + 1e-9) * tick)
    return round(m, 6) if m > 0 else None


def lineup_status_from_payload(payload: str | dict | None) -> str | None:
    """预测里的首发状态 "主队/客队"（official / official_partial / media / expected / none）。
    新记录读 details.lineup_status 或 details.lineup.<side>.source；旧记录从首发身价的说明文字推断，推断不了为 unknown。"""
    try:
        d = json.loads(payload) if isinstance(payload, str) else (payload or {})
    except ValueError:
        return None
    det = d.get("details") or {}
    ls = det.get("lineup_status")
    if isinstance(ls, dict) and (ls.get("home") or ls.get("away")):
        return f"{ls.get('home') or 'unknown'}/{ls.get('away') or 'unknown'}"
    lu = det.get("lineup") or {}
    if not lu:
        return None
    out = []
    for side in ("home", "away"):
        x = lu.get(side) or {}
        s = x.get("source")
        if not s:
            notes = [str(m.get("player") or "") for m in x.get("missing") or []]
            s = ("official" if any(n.startswith("首发身价（官方首发") for n in notes) else
                 "media" if any(n.startswith("媒体首发预测") for n in notes) else
                 "expected" if any(n.startswith("首发身价（预计首发") for n in notes) else "unknown")
        out.append(s)
    return "/".join(out)


def lineup_group(status: str | None) -> str:
    """报表用的简化首发状态：两队官方 / 一队官方 / 官方首发前 / 未知。"""
    if not isinstance(status, str) or not status:      # 有的行有、有的没有时，空值读出来是 NaN
        return "unknown"
    parts = status.split("/")
    off = sum(p.startswith("official") for p in parts)
    if off == 2:
        return "both_official"
    if off == 1:
        return "one_official"
    return "unknown" if all(p == "unknown" for p in parts) else "pre_lineup"


# ---------------------------------------------------------------- 1. 记录
def _signals(conn) -> pd.DataFrame:
    df = _signal_rows(conn)
    if df.empty:
        return df
    oc = df["outcome"].map(lambda x: json.loads(x) if isinstance(x, str) and x else {})
    df["kind"] = oc.map(lambda o: o.get("kind"))
    df["selection"] = oc.map(lambda o: o.get("selection") or {})
    df = df[df["kind"].notna() & (df["kind"] != "")].copy()
    df["lead_min"] = (df["kickoff"] - df["created_at"]).dt.total_seconds() / 60
    # 旧记录没有 ref_status（第 1 批之前）：参考模式下有参考矩阵就一定有 p_ref，所以 p_ref 为空 = 没有对照
    rs = df["ref_status"] if "ref_status" in df else pd.Series(None, index=df.index)
    df["ref_status"] = rs.where(rs.notna(), np.where(df["p_ref"].isna(), "missing", "ok"))
    df["acc"] = (df["accepted"] == 1) & (df["stake"] > 0)
    # 影子：只因策略开关（白名单 / max_edge / flag_policy）不推荐、但通过了模型全部筛选的份额（旧记录没有这一列 = 否）
    sh = df["shadow"] if "shadow" in df else pd.Series(0, index=df.index)
    df["shadow"] = (sh.fillna(0).astype(float) == 1) & ~df["acc"]
    ss = df["shadow_stake"] if "shadow_stake" in df else pd.Series(np.nan, index=df.index)
    df["shadow_stake"] = ss.astype(float)
    df["bet"] = df["acc"] | df["shadow"]
    return df


def entries(df: pd.DataFrame, policy: str, min_lead: float = 5.0, confirm_within: float = 90.0) -> pd.DataFrame:
    """按入场口径挑出"一注"对应的那一行 signals（df：_signals 的输出）。只用开球前 ≥ min_lead 分钟的扫描。

    "通过"= 被推荐（acc）或影子（shadow：只因策略开关不推荐）。影子按同样的口径入场，记成假想下注，
    这样白名单开启后仍能前向比较"推荐组 vs 影子组"（审计 P2-2、E3）。没有影子的旧数据结果与以前相同。"""
    d = df[df["lead_min"] >= min_lead].sort_values(["created_at", "id"])
    if d.empty:
        return d
    ok_col = d["bet"] if "bet" in d else d["acc"]
    if policy == "last":
        last_run = d.groupby("match_key")["run_id"].last()
        return d[(d["run_id"] == d["match_key"].map(last_run)) & ok_col]
    if policy == "first":
        return d[ok_col].groupby(["match_key", "token_id"]).head(1)
    if policy == "confirm2":
        g = ok_col.groupby([d["match_key"], d["token_id"]])
        prev = g.shift(1, fill_value=False).astype(bool)
        ok = ok_col & (prev | (d["lead_min"] <= confirm_within))
        return d[ok].groupby(["match_key", "token_id"]).head(1)
    raise ValueError(f"policy 只能是 {POLICIES}：{policy}")


def _lineup_status_map(conn) -> dict:
    rows = conn.execute("SELECT run_id, match_key, payload FROM predictions WHERE variant='full'").fetchall()
    return {(r[0], r[1]): lineup_status_from_payload(r[2]) for r in rows}


def record(conn, cfg: dict, now: datetime | None = None) -> dict:
    """开球已过的比赛：三种口径各生成入场行（已有的跳过）。返回 {口径: 新增行数}。"""
    lc = ledger_cfg(cfg)
    now = now or datetime.now(timezone.utc)
    df = _signals(conn)
    out = {p: 0 for p in POLICIES}
    if df.empty:
        return out
    df = df[df["kickoff"] <= pd.Timestamp(now)]
    if df.empty:
        return out
    lmap = _lineup_status_map(conn)
    min_edge = float(cfg["risk"]["min_edge"])
    for policy in POLICIES:
        e = entries(df, policy, float(lc["min_lead_minutes"]), float(lc["confirm_within_minutes"]))
        for r in e.itertuples(index=False):
            sel = r.selection or {}
            p_used = r.p_used if r.p_used is not None and np.isfinite(r.p_used) else r.p_model
            shadow = bool(r.shadow) and not bool(r.acc)
            stake = (float(r.shadow_stake) if np.isfinite(r.shadow_stake) else 0.0) if shadow else r.stake
            vals = (policy, r.match_key, r.token_id, r.market, r.kind, json.dumps(sel, ensure_ascii=False),
                    tier_of(r.kind, sel), r.league, r.kickoff.isoformat(), r.run_id, r.created_at.isoformat(),
                    round(float(r.lead_min), 1), r.p_model, None if pd.isna(r.p_ref) else float(r.p_ref),
                    int(bool(r.flag)) if r.flag is not None and not pd.isna(r.flag) else 0, r.ref_status,
                    r.best_bid, r.best_ask, r.eff_price, float(p_used) - float(r.eff_price), stake,
                    lmap.get((r.run_id, r.match_key)), maker_price(float(p_used), r.best_ask, min_edge),
                    int(shadow), r.reason, getattr(r, "sample", None), getattr(r, "engine", None))
            cur = conn.execute(f"INSERT OR IGNORE INTO ledger ({', '.join(LEDGER_COLS)}) VALUES "
                               f"({', '.join('?' * len(LEDGER_COLS))})", vals)
            out[policy] += cur.rowcount
    conn.commit()
    return out


# ---------------------------------------------------------------- 2. 归档
def archive_prices(conn, cfg: dict, client=None, now: datetime | None = None, max_requests: int | None = None) -> dict:
    """开球已过 5 分钟、不超过 archive_max_age_days 天的比赛：全部份额开球前 window_hours 小时的分钟价
    （已入场的份额从最早入场时刻开始，供挂单成交代理）。已归档过的跳过；入场份额优先；每次最多 max_requests 个请求。
    任何失败只计数（结算会退回扫描中间价）。"""
    from ..polymarket.history import PriceHistory, change_points

    lc = ledger_cfg(cfg)
    now = now or datetime.now(timezone.utc)
    client = client or PriceHistory(lc["data_api_url"], max_rps=float(lc["max_rps"]))
    limit = int(max_requests if max_requests is not None else lc["max_requests"])
    stats = {"requested": 0, "ok": 0, "empty": 0, "failed": 0, "skipped_old": 0, "pending": 0, "points": 0}
    df = _signal_rows(conn)
    if df.empty:
        return stats
    toks = df.groupby("token_id").agg(kickoff=("kickoff", "max"), match_key=("match_key", "first")).reset_index()
    ko_now = pd.Timestamp(now)
    toks = toks[toks["kickoff"] <= ko_now - pd.Timedelta(minutes=5)]
    old = toks["kickoff"] < ko_now - pd.Timedelta(days=float(lc["archive_max_age_days"]))
    stats["skipped_old"] = int(old.sum())
    toks = toks[~old]
    done = {r[0] for r in conn.execute("SELECT token_id FROM price_archive_log")}
    toks = toks[~toks["token_id"].isin(done)]
    first_entry = dict(conn.execute("SELECT token_id, MIN(entry_at) FROM ledger GROUP BY token_id").fetchall())
    toks["entered"] = toks["token_id"].isin(first_entry)
    toks = toks.sort_values(["entered", "kickoff"], ascending=[False, True])
    stats["pending"] = max(0, len(toks) - limit)
    for r in toks.head(limit).itertuples(index=False):
        ko = int(r.kickoff.timestamp())
        start = ko - int(float(lc["window_hours"]) * 3600)
        if r.token_id in first_entry:
            start = min(start, int(pd.Timestamp(first_entry[r.token_id]).timestamp()))
        stats["requested"] += 1
        try:
            pts = client.prices(r.token_id, start, ko + 300)
        except Exception as e:  # noqa: BLE001 — 归档失败不影响结算，下次再试
            stats["failed"] += 1
            log.info("价格历史 %s… 失败：%s", str(r.token_id)[:12], e)
            continue
        pts = change_points(pts, keep_after=ko - 900)
        conn.executemany("INSERT OR IGNORE INTO price_archive (token_id, ts, price) VALUES (?,?,?)",
                         [(r.token_id, t, p) for t, p in pts])
        conn.execute("INSERT OR REPLACE INTO price_archive_log (token_id, kickoff, fetched_at, points, status)"
                     " VALUES (?,?,?,?,?)", (r.token_id, r.kickoff.isoformat(), now.isoformat(), len(pts),
                                             "ok" if pts else "empty"))
        stats["ok" if pts else "empty"] += 1
        stats["points"] += len(pts)
        conn.commit()
    return stats


def _archive_close(conn, token_id: str, kickoff: pd.Timestamp, window_hours: float) -> tuple | None:
    ko = int(kickoff.timestamp())
    r = conn.execute("SELECT ts, price FROM price_archive WHERE token_id=? AND ts<? AND ts>=? ORDER BY ts DESC LIMIT 1",
                     (token_id, ko, ko - int(window_hours * 3600))).fetchone()
    return r


def maker_fill(conn, token_id: str, entry_at, kickoff, price: float | None) -> int | None:
    """挂单成交代理：入场后到开球前，归档价是否触及挂单价（忽略排队位置：乐观上界）。没有归档数据为 None。"""
    if price is None:
        return None
    a, b = int(pd.Timestamp(entry_at).timestamp()), int(pd.Timestamp(kickoff).timestamp())
    n, lo = conn.execute("SELECT COUNT(*), MIN(price) FROM price_archive WHERE token_id=? AND ts>=? AND ts<?",
                         (token_id, a, b)).fetchone()
    if not n:
        # 入场之后没有价格变化点：沿用入场前最后一个点（阶梯函数）
        r = conn.execute("SELECT price FROM price_archive WHERE token_id=? AND ts<? ORDER BY ts DESC LIMIT 1",
                         (token_id, a)).fetchone()
        has = conn.execute("SELECT COUNT(*) FROM price_archive WHERE token_id=? AND ts>=?", (token_id, b)).fetchone()[0]
        if r is None or not has:
            return None
        lo = r[0]
    return int(lo <= price + 1e-9)


# ---------------------------------------------------------------- 3. 结算
RESULT_DAYS = 3        # 延到几天之内踢的，还算同一场
PAYOUT_AFTER_H = 36.0  # 开球这么久还没有赛果，就问 Polymarket 结算了没有


def _score_of(res: dict, league: str, day, home, away):
    """这场比赛的赛果：先看开球那天，再看之后几天（临时改期）。日期对不上以前会永远不结算。"""
    for k in range(RESULT_DAYS + 1):
        s = res.get((league, day + pd.Timedelta(days=k), home, away))
        if s is not None:
            return s
    return None


def settle(conn, cfg: dict, history: pd.DataFrame | None, now: datetime | None = None, payouts=None) -> dict:
    """收盘价（归档的分钟价，否则扫描中间价）、挂单成交代理、赛果与盈亏。已用分钟价结算过的行不再改动。
    payouts(代币列表) → {代币: 每份付多少}：很久没有赛果的，按 Polymarket 自己的结算（取消是 50-50，每份 0.5）。"""
    lc = ledger_cfg(cfg)
    now = now or datetime.now(timezone.utc)
    led = pd.read_sql("SELECT * FROM ledger WHERE settled_at IS NULL OR close_src IS NULL OR close_src != 'pm_1m'", conn)
    stats = {"rows": int(len(led)), "settled": 0, "close_pm_1m": 0, "close_last_scan": 0, "no_result": 0}
    if led.empty:
        return stats
    led["kickoff_ts"] = pd.to_datetime(led["kickoff"], utc=True, format="ISO8601")
    sig = _signal_rows(conn)
    pre = sig[sig["created_at"] < sig["kickoff"]].dropna(subset=["best_bid", "best_ask"])
    last = pre.sort_values("created_at").groupby("token_id").tail(1).set_index("token_id")
    res = {}
    if history is not None and len(history):
        h = history.dropna(subset=["hg", "ag"]).copy()
        h["day"] = pd.to_datetime(h["date"]).dt.normalize()
        res = {(r.league, r.day, r.home, r.away): (int(r.hg), int(r.ag)) for r in h.itertuples()}
    teams = {k: (h_, a_) for k, h_, a_ in conn.execute(
        "SELECT match_key, MAX(home), MAX(away) FROM predictions GROUP BY match_key").fetchall()}
    paid = {}
    if payouts is not None:
        late = led[led["settled_at"].isna() & (led["kickoff_ts"] < pd.Timestamp(now) - pd.Timedelta(hours=PAYOUT_AFTER_H))]
        ask = [r.token_id for r in late.itertuples()
               if _score_of(res, r.league, _paris_day(r.kickoff_ts), *teams.get(r.match_key, (None, None))) is None]
        try:
            paid = payouts(ask) if ask else {}
        except Exception as e:  # noqa: BLE001 — 查不到就下次再结
            log.warning("查 Polymarket 结算失败（%d 个份额下次再试）：%s", len(ask), e)
    for r in led.itertuples(index=False):
        upd = {}
        c = _archive_close(conn, r.token_id, r.kickoff_ts, float(lc["window_hours"]))
        if c is not None:
            upd.update(close_mid=float(c[1]), close_at=datetime.fromtimestamp(c[0], timezone.utc).isoformat(),
                       close_src="pm_1m")
            stats["close_pm_1m"] += 1
        elif r.token_id in last.index:
            row = last.loc[r.token_id]
            upd.update(close_mid=(float(row["best_bid"]) + float(row["best_ask"])) / 2,
                       close_at=row["created_at"].isoformat(), close_src="last_scan")
            stats["close_last_scan"] += 1
        if "close_mid" in upd:
            upd["clv_mid"] = upd["close_mid"] - float(r.best_ask) if r.best_ask is not None else None
            upd["clv_eff"] = upd["close_mid"] - float(r.eff_price)
        upd["maker_filled"] = maker_fill(conn, r.token_id, r.entry_at, r.kickoff_ts, r.maker_price)
        home, away = teams.get(r.match_key, (None, None))
        score = _score_of(res, r.league, _paris_day(r.kickoff_ts), home, away)
        # 列里日期和空值混在一起时，pandas 3 读出来的空值是 NaN 而不是 None，所以用 isna
        settled = not pd.isna(r.settled_at)
        if settled and pd.isna(r.hg):
            pass        # 已经按 Polymarket 的结算付过：之后才出现的比分不改它，只补收盘价
        elif score is None and not settled and str(r.token_id) in paid:
            share = paid[str(r.token_id)]          # 每份付多少：取消的比赛 0.5，won 也照记 0.5
            flat = share / float(r.eff_price) - 1.0
            upd.update(won=share, pnl_flat=flat, pnl=flat * float(r.stake), settled_at=now.isoformat())
            stats["settled"] += 1
            stats["by_polymarket"] = stats.get("by_polymarket", 0) + 1
        elif score is None:
            stats["no_result"] += 1
        else:
            sel = json.loads(r.selection) if isinstance(r.selection, str) else {}
            won = bool(win_mask(11, r.kind, **sel)[min(score[0], 10), min(score[1], 10)])
            flat = (1.0 / float(r.eff_price) - 1.0) if won else -1.0
            upd.update(hg=score[0], ag=score[1], won=int(won), pnl_flat=flat, pnl=flat * float(r.stake),
                       settled_at=r.settled_at if settled else now.isoformat())
            stats["settled"] += 1
        sets = ", ".join(f"{k}=?" for k in upd)
        conn.execute(f"UPDATE ledger SET {sets} WHERE policy=? AND match_key=? AND token_id=?",
                     (*upd.values(), r.policy, r.match_key, r.token_id))
    conn.commit()
    return stats


def update(conn, cfg: dict, history: pd.DataFrame | None, offline: bool = False, client=None,
           now: datetime | None = None, max_requests: int | None = None, payouts=None) -> dict:
    """记录 → 归档（offline 时跳过）→ 结算。calibrate 与 ledger --settle 都调它。"""
    out = {"recorded": record(conn, cfg, now)}
    if offline:
        out["archive"] = {"skipped": "offline：收盘价只用扫描中间价"}
    else:
        try:
            out["archive"] = archive_prices(conn, cfg, client, now, max_requests)
        except Exception as e:  # noqa: BLE001 — 归档失败不影响结算
            log.warning("价格归档失败（结算照常，收盘价用扫描中间价）：%s", e)
            out["archive"] = {"error": str(e)[:200]}
    if payouts is None and client is None and not offline:
        from polybeta.core import Client

        payouts = Client().payouts
    out["settle"] = settle(conn, cfg, history, now, None if offline else payouts)
    return out


# ---------------------------------------------------------------- 4. 报表
def load(conn, since: str | None = None, policy: str | None = None, sample: str | None = None) -> pd.DataFrame:
    """sample：默认 None = 全部；给编号就只留这份样本。没有编号的是 2026-12-23 以前的旧记录：模型和白名单换过几次，
    而且没有“影子”标记的旧行会被当成推荐，混在一起算不出任何一个版本的成绩。"""
    df = pd.read_sql("SELECT * FROM ledger", conn)
    if sample is not None and len(df):
        df = df[df["sample"] == sample]
    if df.empty:
        return df
    df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True, format="ISO8601")
    df["day"] = df["kickoff"].map(lambda t: _paris_day(t).date().isoformat())
    if since:
        df = df[df["day"] >= str(since)]
    if policy:
        df = df[df["policy"] == policy]
    df["edge_bucket"] = pd.cut(df["edge"], [b[0] for b in EDGE_BUCKETS] + [EDGE_BUCKETS[-1][1]],
                               labels=[b[2] for b in EDGE_BUCKETS], right=False).astype(str)
    df["lineup"] = df["lineup_status"].map(lineup_group)
    df["flag"] = df["flag"].fillna(0).astype(bool)
    df["shadow"] = (df["shadow"] if "shadow" in df else pd.Series(0, index=df.index)).fillna(0).astype(bool)
    return df


def view_weights(df: pd.DataFrame, view: str) -> np.ndarray:
    """flag 视图的权重：raw = 1；flag_skip = flagged 记 0；flag_brief = 法甲 flagged 0、法乙 flagged 0.5（简报现行规则）。"""
    if view == "raw":
        return np.ones(len(df))
    fl = df["flag"].to_numpy(bool)
    if view == "flag_skip":
        return np.where(fl, 0.0, 1.0)
    if view == "flag_brief":
        f2 = (df["league"] == "F2").to_numpy()
        return np.where(fl & ~f2, 0.0, np.where(fl & f2, 0.5, 1.0))
    raise ValueError(view)


def _wci(x, w, cluster, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """加权均值 Σwx/Σw 与按比赛聚类的 bootstrap 95% 区间。"""
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    g = pd.DataFrame({"wx": w[ok] * x[ok], "w": w[ok], "c": np.asarray(cluster)[ok]}).groupby("c")[["wx", "w"]].sum()
    s, c = g["wx"].to_numpy(), g["w"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n_boot, len(s)))
    m = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1e-12)
    return float(s.sum() / c.sum()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def group_stats(d: pd.DataFrame, w: np.ndarray, n_boot: int = 2000) -> dict:
    """一组注的汇总（w = 视图权重；半注按 0.5 计）。未结算的注只计入注数与金额。"""
    w = np.asarray(w, float)
    keep = w > 0
    d, w = d[keep], w[keep]
    if d.empty:
        return {"bets": 0}
    st = d["settled_at"].notna().to_numpy()
    out = {"bets": int(len(d)), "units": round(float(w.sum()), 2), "stake_usdc": round(float((w * d["stake"]).sum()), 2),
           "settled": int(st.sum()), "matches": int(d["match_key"].nunique())}
    if st.any():
        s, ws = d[st], w[st]
        won = s["won"].to_numpy(float)
        staked = float((ws * s["stake"].fillna(0)).sum())
        out.update(wins=int((won == 1).sum()), hit_rate=round(float((ws * won).sum() / ws.sum()), 3),
                   p_model=round(float((ws * s["p_model"]).sum() / ws.sum()), 3),
                   avg_price=round(float((ws * s["eff_price"]).sum() / ws.sum()), 3),
                   pnl_usdc=round(float((ws * s["pnl"].fillna(0)).sum()), 2),
                   # 没有金额（例如没定额的影子）时金额 ROI 为空，只看平注
                   roi=round(float((ws * s["pnl"].fillna(0)).sum()) / staked, 4) if staked > 0 else None)
        v = _wci(s["pnl_flat"], ws, s["match_key"], n_boot)
        out.update(roi_flat=round(v[0], 4), roi_flat_ci=[round(v[1], 4), round(v[2], 4)])
    for col in ("clv_mid", "clv_eff"):
        c = d[col].to_numpy(float)
        if np.isfinite(c).any():
            v = _wci(c, w, d["match_key"], n_boot)
            out[f"{col}_pp"] = round(100 * v[0], 2)
            out[f"{col}_ci"] = [round(100 * v[1], 2), round(100 * v[2], 2)]
    out["close_src"] = {str(k): int(v) for k, v in d["close_src"].fillna("none").value_counts().items()}
    return out


def maker_stats(d: pd.DataFrame, w: np.ndarray, n_boot: int = 2000) -> dict:
    """挂单纸面模拟（只看有归档价、能判断是否成交的注）：成交率、成交注按挂单价零手续费的平注 ROI 与命中差、
    未成交注若按吃单的平注 ROI（逆向选择的度量）。成交判断忽略排队位置，是乐观上界。"""
    keep = (np.asarray(w) > 0) & d["maker_filled"].notna().to_numpy() & d["maker_price"].notna().to_numpy()
    m, wm = d[keep], np.asarray(w, float)[keep]
    if m.empty:
        return {"orders": 0, "note": "没有可判断成交的挂单（需要分钟价归档）"}
    filled = m["maker_filled"].to_numpy(float) == 1
    out = {"orders": int(len(m)), "fill_rate": round(float((wm * filled).sum() / wm.sum()), 3),
           "note": "成交 = 入场后到开球前归档价触及挂单价（忽略排队位置，乐观上界）；成交按挂单价、零手续费"}
    s = m["settled_at"].notna().to_numpy()
    fs = filled & s
    if fs.any():
        f = m[fs]
        won = f["won"].to_numpy(float)
        flat = won / f["maker_price"].to_numpy(float) - 1.0      # won = 每份付多少（1 / 0，取消的 0.5）
        v = _wci(flat, wm[fs], f["match_key"], n_boot)
        out.update(filled_settled=int(fs.sum()), filled_roi_flat=round(v[0], 4), filled_roi_ci=[round(v[1], 4),
                   round(v[2], 4)], filled_hit_minus_price_pp=round(100 * float(
                       (wm[fs] * (won - f["maker_price"].to_numpy(float))).sum() / wm[fs].sum()), 2))
    us = ~filled & s
    if us.any():
        u = m[us]
        v = _wci(u["pnl_flat"], wm[us], u["match_key"], n_boot)
        out.update(unfilled_settled=int(us.sum()), unfilled_taker_roi_flat=round(v[0], 4))
    return out


def split_stats(d: pd.DataFrame, n_boot: int = 2000) -> dict:
    """推荐组 vs 影子组（审计 P2-2、E3）：两组的总计、按 tier 与按盘口，影子按被拦下的原因；
    以及 clv_eff / 平注 ROI 的组间差（推荐 − 影子，按比赛一起重抽样的区间）。影子是假想下注（不推荐、没下）。"""
    rec, sh = d[~d["shadow"]], d[d["shadow"]]
    out = {"recommended": group_stats(rec, np.ones(len(rec)), n_boot),
           "shadow": group_stats(sh, np.ones(len(sh)), n_boot), "by_tier": {}, "by_kind": {}}
    for key, col in (("by_tier", "tier"), ("by_kind", "kind")):
        for k in sorted(d[col].dropna().unique()):
            out[key][str(k)] = {g: group_stats(x[x[col] == k], np.ones(int((x[col] == k).sum())), n_boot)
                                for g, x in (("recommended", rec), ("shadow", sh))}
    if len(sh):
        why = sh["reason"].fillna("").map(lambda r: r.split("（")[0] or "?")
        out["shadow_by_reason"] = {str(k): group_stats(sh[why == k], np.ones(int((why == k).sum())), n_boot)
                                   for k in sorted(why.unique())}
    if len(rec) and len(sh):
        from .harness import paired_cluster_diff

        for col in ("clv_eff", "pnl_flat"):
            v = paired_cluster_diff(rec[col].to_numpy(float), rec["match_key"].to_numpy(),
                                    sh[col].to_numpy(float), sh["match_key"].to_numpy(), n_boot=n_boot)
            scale = 100 if col == "clv_eff" else 1
            if np.isfinite(v[0]):
                out[f"diff_{col}"] = {"value": round(scale * v[0], 4),
                                      "ci": [round(scale * v[1], 4), round(scale * v[2], 4)],
                                      "unit": "pp" if col == "clv_eff" else "平注 ROI"}
    return out


def report(conn, since: str | None = None, policy: str | None = None, n_boot: int = 2000,
           sample: str | None = None) -> dict:
    """账本报表：{口径: {视图: {总计、按日、累计、按联赛/tier/盘口/首发状态/边际分桶/参考状态、挂单模拟}}}。

    各视图（raw / flag_skip / flag_brief）只含推荐组（与白名单开启之前的口径一致）；影子组在 split 里，
    与推荐组并列比较（split.recommended / shadow / by_tier / by_kind / shadow_by_reason / diff_*）。"""
    df = load(conn, since, policy, sample)
    out = {"rows": int(len(df)), "policies": {}}
    if sample is not None:
        other = int(conn.execute("SELECT COUNT(*) FROM ledger WHERE sample IS NOT ?", (sample,)).fetchone()[0])
        out.update(sample=sample, other_samples_rows=other)
    if df.empty:
        return out
    for pol, d_all in df.groupby("policy"):
        d = d_all[~d_all["shadow"]]
        pv = {}
        for view in VIEWS:
            w = view_weights(d, view)
            r = {"total": group_stats(d, w, n_boot)}
            days, cum = {}, []
            for day in sorted(d["day"].unique()):
                sel = (d["day"] == day).to_numpy()
                days[day] = group_stats(d[sel], w[sel], n_boot)
            r["by_day"] = days
            for day in sorted(days):  # 累计：截至当日
                sel = (d["day"] <= day).to_numpy()
                g = group_stats(d[sel], w[sel], 200)
                cum.append({"day": day, **{k: g.get(k) for k in ("bets", "units", "stake_usdc", "settled",
                                                                  "pnl_usdc", "roi", "roi_flat", "clv_eff_pp")}})
            r["cumulative"] = cum
            for key, col in (("by_league", "league"), ("by_tier", "tier"), ("by_kind", "kind"),
                             ("by_lineup", "lineup"), ("by_edge", "edge_bucket"), ("by_ref_status", "ref_status")):
                r[key] = {str(k): group_stats(d[(d[col] == k).to_numpy()], w[(d[col] == k).to_numpy()], n_boot)
                          for k in sorted(d[col].dropna().unique())}
            r["maker"] = maker_stats(d, w, n_boot)
            pv[view] = r
        # 没有和博彩参考对照过的信号单独一组（它们的 flag=False 只是"未对照"）
        miss = (d["ref_status"] == "missing").to_numpy()
        pv["ref_missing"] = group_stats(d[miss], np.ones(int(miss.sum())), n_boot)
        pv["split"] = split_stats(d_all, n_boot)
        out["policies"][str(pol)] = pv
    return out


def calibrate_summary(rep: dict) -> dict:
    """并进 calibrate 输出的精简版：每个口径 × 视图的总计 + 挂单模拟。"""
    out = {"rows": rep.get("rows", 0)}
    for pol, pv in (rep.get("policies") or {}).items():
        out[pol] = {v: pv[v]["total"] for v in VIEWS if v in pv}
        out[pol]["maker"] = (pv.get("raw") or {}).get("maker")
        out[pol]["ref_missing"] = pv.get("ref_missing")
        sp = pv.get("split") or {}
        out[pol]["split"] = {k: sp.get(k) for k in ("recommended", "shadow", "diff_clv_eff", "diff_pnl_flat") if k in sp}
    return out


def print_report(rep: dict, out=print) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    if not rep.get("rows"):
        out("账本为空：开球后运行 ledger --settle 生成入场记录。")
        return
    cols = ["bets", "units", "stake_usdc", "settled", "wins", "hit_rate", "p_model", "avg_price", "pnl_usdc", "roi",
            "roi_flat", "roi_flat_ci", "clv_mid_pp", "clv_eff_pp", "clv_eff_ci"]
    for pol, pv in rep["policies"].items():
        out(f"===== 入场口径 {pol}")
        tot = pd.DataFrame({v: pv[v]["total"] for v in VIEWS if v in pv}).T
        out(tot.reindex(columns=[c for c in cols if c in tot.columns]).to_string())
        raw = pv["raw"]
        for key, title in (("by_day", "按开球日（raw）"), ("by_league", "按联赛（raw）"), ("by_tier", "按 tier（raw）"),
                           ("by_kind", "按盘口（raw）"), ("by_lineup", "按首发状态（raw）"),
                           ("by_edge", "按边际分桶（raw）"), ("by_ref_status", "按博彩参考状态（raw）")):
            t = pd.DataFrame(raw[key]).T
            if len(t):
                out(f"--- {title}")
                out(t.reindex(columns=[c for c in cols if c in t.columns]).to_string())
        brief = pd.DataFrame(pv["flag_brief"]["by_day"]).T
        if len(brief):
            out("--- 按开球日（flag_brief：法甲 flagged 跳过、法乙 flagged 半注；简报口径，只作对照）")
            out(brief.reindex(columns=[c for c in cols if c in brief.columns]).to_string())
        out(f"--- 挂单纸面模拟（raw）：{raw['maker']}")
        out(f"--- 没有对照博彩参考的信号：{pv.get('ref_missing')}")
        sp = pv.get("split") or {}
        if sp and not (sp.get("shadow") or {}).get("bets"):
            out(f"--- 推荐 vs 影子：推荐 {(sp.get('recommended') or {}).get('bets', 0)} 注、影子 0 注"
                "（没有启用 risk.markets_allow / max_edge / flag_policy，或开关还没拦下过任何份额）")
        if (sp.get("shadow") or {}).get("bets"):
            out("--- 推荐 vs 影子（影子 = 只因白名单等策略开关不推荐的假想下注）")
            t = pd.DataFrame({"recommended": sp["recommended"], "shadow": sp["shadow"]}).T
            out(t.reindex(columns=[c for c in cols if c in t.columns]).to_string())
            rows = {f"{g} {k}": v[g] for k, v in (sp.get("by_tier") or {}).items() for g in ("recommended", "shadow")
                    if (v.get(g) or {}).get("bets")}
            if rows:
                t = pd.DataFrame(rows).T
                out(t.reindex(columns=[c for c in cols if c in t.columns]).to_string())
            for k in ("diff_clv_eff", "diff_pnl_flat"):
                if sp.get(k):
                    out(f"    {k}（推荐 − 影子）：{sp[k]['value']} {sp[k]['unit']}，95% 区间 {sp[k]['ci']}")
