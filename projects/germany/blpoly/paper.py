"""试验性清单的纸面记录：只记账，不下单。

规则：双方都进球、单队进球数里模型 EV ≥ 8%、卖一在 0.05–0.95 的结果，
在开球前 16–34 小时（「约 24 小时」）第一次出现时，按当时卖一加吃单手续费记 1 个单位；
之后每次扫描更新这个结果的买一/卖一，开球前最后一次的中间价当作收盘价算 CLV；
比赛结束后用 OpenLigaDB 的比分结算。
正式规则另要求模型概率在 q_band（默认 35%–65%，用户 12-08 决定）内；区间外的也记下来（in_band=False），只作对照。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .iosafe import atomic_to_csv, file_lock, rolling_backup
from .model.markets import MarketSpec
from .settle import SettleCount, pm_mismatch, resolve_row, src_lines, stale_lines

FOCUS_TYPES = ("both_teams_to_score", "soccer_team_totals")
MIN_EV = 0.08
WINDOW_H = (16.0, 34.0)
COLS = ["recorded_at", "hrs", "league", "home", "away", "home_label", "away_label", "kickoff_utc", "market", "pm_type",
        "outcome", "token_id", "kind", "line", "team", "negate", "q_model", "q_ref", "gap_big", "in_band", "best_ask", "cost", "ev",
        "last_bid", "last_ask", "last_hrs", "status", "hg", "ag", "win", "push", "pnl", "clv"]
# 12-14 审核之后追加的列（只加在末尾，已有列的顺序不动；旧行为空）
COLS += ["scan_time"]                     # F3：扫描开始时间（recorded_at 是报价时间）；和 news_moves.csv 的 scan_time 一致
COLS += ["entry_bid", "close_bid", "close_ask", "close_hrs"]   # F1：入场时的买一；最后一次有效的收盘报价及其距开球小时数
COLS += ["ref_book"]                      # F5：参考赔率来自哪家（pinnacle / fdcouk_avg …）；没有参考时为空
COLS += ["model_kind"]                    # F11：这注用的进球模型（正常情况下恒为 glm）
COLS += ["inputs"]                        # F18：当时的输入状态 odds=…;li=…;news=…;book=…
COLS += ["ruleset"]                       # 规则版本（blpoly.RULESET）；12-14 及以前的记录是 1
COLS += ["settle_src", "pm_payout"]       # F2：按什么结算的（oldb / pm_5050 / pm）；Polymarket 自己的兑付（0 / 0.5 / 1，核对用）
COLS += ["quote_src", "ask_size", "depth_usd"]   # F14：入场报价来自订单簿（book）还是 Gamma 摘要（gamma）；卖一档份数；可成交美元
COLS += ["q_base", "ev_base"]             # O1：不带任何调整层的特征模型概率（回测里验证过的那个模型）和按它算的 EV
TEXT_COLS = ("settle_src", "quote_src")
# O1：影子账本 data/paper/shadow.csv = 这些列 + variant。q_model / ev / in_band 是这个变体自己的概率、EV、是否在区间内
SHADOW_FILE = "shadow.csv"
SHADOW_VARIANTS = {"base": "q_base", "ref": "q_ref"}   # base：不带调整层的特征模型；ref：参考赔率推算的概率

# F1：收盘报价有效 = 双边都有、0 < 买一 < 卖一 < 1、价差不超过 CLOSE_MAX_SPREAD，并且是开球前 CLOSE_MAX_HRS 小时以内取到的
CLOSE_MAX_SPREAD = 0.10
CLOSE_MAX_HRS = 3.0


def _valid_quote(bid, ask, max_spread: float = CLOSE_MAX_SPREAD) -> bool:
    try:
        bid, ask = float(bid), float(ask)
    except (TypeError, ValueError):
        return False
    return bid == bid and ask == ask and 0 < bid < ask < 1 and ask - bid <= max_spread + 1e-9


def _na(x) -> bool:
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def _num(x) -> bool:
    """x 是不是一个有限的数（O1 的 q_base 可能没有）。"""
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# F5：按参考赔率分三组。没有参考时 gap_big 为空，不能算进「差距不大」
REF_GROUPS = ("和参考差距大（⚠）", "差距不大", "没有参考赔率")


def _truthy(x) -> bool:
    if x is None:
        return False
    if isinstance(x, str):
        return x.strip().lower() == "true"
    try:
        return bool(x) and x == x
    except (TypeError, ValueError):
        return False


def ref_group(d: pd.DataFrame) -> pd.Series:
    """每行属于哪一组：q_ref 为空 → 没有参考赔率；否则看 gap_big。"""
    noref = pd.to_numeric(d["q_ref"], errors="coerce").isna()
    big = d["gap_big"].map(_truthy)
    return pd.Series(np.where(noref, REF_GROUPS[2], np.where(big, REF_GROUPS[0], REF_GROUPS[1])), index=d.index)


def ruleset_label(d: pd.DataFrame) -> pd.Series:
    """「ruleset 1」「ruleset 2」…；没有标注的旧行写「未标注」。"""
    rs = pd.to_numeric(d["ruleset"], errors="coerce") if "ruleset" in d else pd.Series(np.nan, index=d.index)
    return rs.map(lambda v: f"ruleset {int(v)}" if v == v else "ruleset 未标注")


def ref_source(d: pd.DataFrame) -> pd.Series:
    """参考来源的显示名：Pinnacle / 市场平均 / 其他博彩公司的名字；12-14 及以前的旧记录没有记来源。"""
    from .pipeline import ref_name

    rb = d["ref_book"] if "ref_book" in d else pd.Series(np.nan, index=d.index)
    return rb.map(lambda b: ref_name(b) or "来源未记录（12-14 及以前，The Odds API）")


def load(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    d = pd.read_csv(p, dtype={"token_id": str})
    for c in COLS:
        if c not in d.columns:
            d[c] = np.nan
    for c in TEXT_COLS:      # 全空的列读进来是 float64，pandas 3 不许再往里写字符串（settle 会写 settle_src）
        d[c] = d[c].astype(object)
    return d[_cols(d)]


def _cols(d: pd.DataFrame) -> list[str]:
    """纸面记录的列；影子账本多一列 variant（O1）。"""
    return COLS + (["variant"] if "variant" in d.columns else [])


def _save(d: pd.DataFrame, path: str | Path) -> None:
    """先滚动备份旧文件（backup/ 下，间隔 ≥ 6 小时），再原子写。调用方应持有 file_lock(path)。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rolling_backup(p)
    atomic_to_csv(d[_cols(d)], p, index=False, float_format="%.4f")


def _hours(kickoff, now: pd.Timestamp) -> float:
    k = pd.Timestamp(kickoff)
    k = k.tz_localize("UTC") if k.tzinfo is None else k
    return (k - now).total_seconds() / 3600


def record(cands: pd.DataFrame, now: pd.Timestamp, path: str | Path, min_ev: float = MIN_EV,
           window: tuple[float, float] = WINDOW_H, q_band: tuple[float, float] = (0.0, 1.0),
           scan_time: pd.Timestamp | None = None, allow_new: bool = True, q_col: str = "q_model",
           variant: str | None = None) -> int:
    """记录本次扫描里新进入窗口的试验性单，并更新已记录单的最新报价。返回新记录的注数。

    now 是报价的时间（读完新闻后重取订单簿的时刻，F3），用来算距开球小时数并写进 recorded_at；
    scan_time 是扫描开始时间（不给就等于 now）。allow_new=False 时只更新报价、不新记（重取订单簿失败时）。
    O1：variant 给了时是影子账本（path 应指向 shadow.csv）：用 q_col 这一列的概率按同一条规则选单
    （EV = q / 含费成本 − 1），去重键是 (variant, token_id)，新行带 variant 列；主记录 experimental.csv 不受影响。"""
    if cands is None or cands.empty or "pm_type" not in cands:
        return 0
    c = cands[cands["pm_type"].isin(FOCUS_TYPES)].copy()
    if c.empty:
        return 0
    c["token_id"] = c["token_id"].astype(str)
    c["hrs"] = [_hours(k, now) for k in c["kickoff_utc"]]
    if variant is not None:
        if q_col not in c:
            return 0
        c["q_model"] = pd.to_numeric(c[q_col], errors="coerce")
        c["ev"] = c["q_model"] / c["cost"] - 1.0
    with file_lock(path):  # load → 改 → 保存 整段加锁：两次扫描重叠时不丢记录
        return _record_locked(c, now, path, min_ev, window, q_band, scan_time if scan_time is not None else now, allow_new,
                              variant)


def _update_quote(d: pd.DataFrame, i, bid, ask, hrs: float) -> bool:
    """已记录、还没开球的一行，报价比上次记下的更接近开球时：
    - last_bid / last_ask / last_hrs：最后一次看到的原始报价；两边都为空时不覆盖（F1）。
    - close_bid / close_ask / close_hrs：最后一次「有效」的报价（双边、价差 ≤ 0.10），算 CLV 用（F1）。"""
    r = d.loc[i]
    changed = False
    if not (_na(bid) and _na(ask)) and (pd.isna(r["last_hrs"]) or hrs < r["last_hrs"]):
        d.loc[i, ["last_bid", "last_ask", "last_hrs"]] = [bid, ask, hrs]
        changed = True
    if _valid_quote(bid, ask) and (pd.isna(r["close_hrs"]) or hrs < r["close_hrs"]):
        d.loc[i, ["close_bid", "close_ask", "close_hrs"]] = [bid, ask, hrs]
        changed = True
    return changed


def close_quote(r) -> tuple[float, float, float] | None:
    """一行的收盘报价：有效的 close_*；旧行没有 close_* 时退回 last_*，同样要过有效性检查；
    还要是开球前 CLOSE_MAX_HRS 小时以内的。取不到返回 None（F1）。"""
    cb, ca, ch = r.get("close_bid"), r.get("close_ask"), r.get("close_hrs")
    if not _valid_quote(cb, ca):
        cb, ca, ch = r.get("last_bid"), r.get("last_ask"), r.get("last_hrs")
    if not _valid_quote(cb, ca) or _na(ch) or float(ch) > CLOSE_MAX_HRS:
        return None
    return float(cb), float(ca), float(ch)


def clv_table(d: pd.DataFrame) -> pd.DataFrame:
    """已结算的行现算三个 CLV（不依赖存下来的 clv 列，F1 第 4 步）：
    - clv_net：收盘中间价 / 含费成本 − 1（第一关看的口径；只在收盘报价有效时有值）
    - clv_gross：收盘中间价 / 入场卖一 − 1（不含成本，只作对照）
    - clv_mid：收盘中间价 − 入场中间价（有 entry_bid 时）"""
    out = []
    for i, r in d.iterrows():
        q = close_quote(r)
        mid = (q[0] + q[1]) / 2 if q else np.nan
        cost, ask = float(r["cost"]), float(r["best_ask"])
        eb = r.get("entry_bid")
        entry_mid = (float(eb) + ask) / 2 if not _na(eb) and 0 < float(eb) < ask else np.nan
        out.append({"index": i, "close_mid": mid, "clv_net": mid / cost - 1.0 if q else np.nan,
                    "clv_gross": mid / ask - 1.0 if q else np.nan, "clv_mid": mid - entry_mid if q else np.nan})
    return pd.DataFrame(out, columns=["index", "close_mid", "clv_net", "clv_gross", "clv_mid"]).set_index("index")


def refresh_quotes(quotes: dict, now: pd.Timestamp, path: str | Path) -> int:
    """读新闻之前先更新已有 open 记录的报价（F9）：不依赖模型和新闻，后面即使被杀，收盘报价也已经落盘。
    quotes：token_id → (买一, 卖一)。只动 open 且还没开球的行，不新增行。返回更新了几行。"""
    if not quotes or not Path(path).exists():
        return 0
    with file_lock(path):
        d = load(path)
        n = 0
        for i, r in d.iterrows():
            q = quotes.get(str(r["token_id"]))
            if r["status"] != "open" or q is None:
                continue
            hrs = _hours(r["kickoff_utc"], now)
            if hrs > 0 and _update_quote(d, i, q[0], q[1], hrs):
                n += 1
        if n:
            _save(d, path)
    return n


def _record_locked(c: pd.DataFrame, now: pd.Timestamp, path, min_ev, window, q_band, scan_time, allow_new,
                   variant: str | None = None) -> int:
    from . import RULESET

    d = load(path)
    if variant is not None and "variant" not in d.columns:
        d["variant"] = pd.Series(dtype=object)
    mine = (d["variant"].astype(str) == variant) if variant is not None and not d.empty else pd.Series(True, index=d.index)
    # 1) 已记录、还没开球的：更新最新买一/卖一（开球前最后一次就是收盘价近似）
    if not d.empty:
        live = c[c["hrs"] > 0].set_index("token_id")
        for i, r in d[mine].iterrows():
            t = str(r["token_id"])
            if r["status"] == "open" and t in live.index:
                q = live.loc[t]
                q = q.iloc[0] if isinstance(q, pd.DataFrame) else q
                _update_quote(d, i, q.get("best_bid"), q.get("best_ask"), q["hrs"])
    # 2) 新进入窗口、符合规则、以前没记过的（影子账本按 (variant, token_id) 去重）
    seen = set(d.loc[mine, "token_id"].astype(str)) if not d.empty else set()
    ev_ok = pd.to_numeric(c["ev"], errors="coerce") >= min_ev
    new = c[ev_ok & c["best_ask"].between(0.05, 0.95) & c["hrs"].between(*window) & ~c["token_id"].isin(seen)]
    if not allow_new:
        new = new.iloc[0:0]
    elif "no_new" in new:                  # F11：特征模型退回 DC 的比赛不新记（报价照常更新）
        new = new[~new["no_new"].map(_truthy)]
    rows = []
    for r in new.itertuples(index=False):
        spec: MarketSpec = r.spec
        rows.append({"recorded_at": now.isoformat(), "hrs": r.hrs, "league": r.league, "home": r.home, "away": r.away,
                     "home_label": r.home_label, "away_label": r.away_label, "kickoff_utc": str(r.kickoff_utc),
                     "market": r.market, "pm_type": r.pm_type, "outcome": r.outcome, "token_id": r.token_id,
                     "kind": spec.kind, "line": spec.line, "team": spec.team, "negate": spec.negate,
                     "q_model": r.q_model, "q_ref": r.q_ref,
                     "gap_big": None if pd.isna(r.q_ref) else _truthy(r.gap_big),       # 没有参考：空，不是 False
                     "in_band": bool(q_band[0] <= r.q_model <= q_band[1]),
                     "best_ask": r.best_ask, "cost": r.cost, "ev": r.ev,
                     "last_bid": r.best_bid, "last_ask": r.best_ask, "last_hrs": r.hrs, "status": "open",
                     "entry_bid": r.best_bid,                                            # F1：入场报价有效时，收盘报价先填入场报价
                     **({"close_bid": r.best_bid, "close_ask": r.best_ask, "close_hrs": r.hrs}
                        if _valid_quote(r.best_bid, r.best_ask) else {}),
                     "ref_book": (getattr(r, "ref_book", None) or None) if not pd.isna(r.q_ref) else None,
                     "inputs": getattr(r, "inputs", None), "scan_time": scan_time.isoformat(), "ruleset": RULESET,
                     "model_kind": getattr(r, "model_kind", None),
                     "quote_src": getattr(r, "quote_src", None), "ask_size": getattr(r, "ask_size", np.nan),
                     "depth_usd": getattr(r, "depth_usd", np.nan),
                     "q_base": getattr(r, "q_base", np.nan),
                     "ev_base": (float(r.q_base) / float(r.cost) - 1.0) if _num(getattr(r, "q_base", None)) else np.nan,
                     **({"variant": variant} if variant is not None else {})})
    if rows:
        d = pd.concat([d, pd.DataFrame(rows)], ignore_index=True) if not d.empty else pd.DataFrame(rows, columns=_cols(pd.DataFrame(rows)))
    if rows or not d.empty:
        _save(d, path)
    return len(rows)


def settle(path: str | Path, results: pd.DataFrame, now: pd.Timestamp | None = None,
           pm_payouts: dict | None = None, pm_fallback: bool = False) -> int:
    """用赛果（OpenLigaDB to_frame 的格式：league/kickoff/home/away/finished/hg/ag）结算已结束的比赛。返回结算的注数
    （SettleCount，是 int；另带 mismatches / by_src / pm_waiting，见 blpoly/settle.py）。

    F2：pm_payouts（token → Polymarket 的兑付 0 / 0.5 / 1，来自 GammaClient.resolved_payouts）给了时，写进 pm_payout 列并和
    我们的结果核对；pm_fallback=True（配置 settle.pm_fallback）时，OpenLigaDB 找不到赛果、开球已过 36 小时的，按 Polymarket
    的结果结算（0.5 → pm_5050，按 win=0.5 记）。两个参数都不给时和以前一样。"""
    if (results is None or results.empty) and not pm_payouts:
        return SettleCount(0)
    with file_lock(path):
        return _settle_locked(path, results, now, pm_payouts or {}, pm_fallback)


def _settle_locked(path, results: pd.DataFrame | None, now: pd.Timestamp | None, pm_payouts: dict, pm_fallback: bool) -> int:
    d = load(path)
    if d.empty:
        return SettleCount(0)
    now = now or pd.Timestamp.now(tz="UTC")
    n_set, changed, mismatches, by_src, waiting = 0, False, [], {}, []
    for i, r in d.iterrows():
        pm = pm_payouts.get(str(r["token_id"]))
        if r["status"] == "settled":
            # 已结算、还没记 Polymarket 结果的：补上并核对（OpenLigaDB 的比分事后被更正时，这是唯一能发现的地方）
            if pm is not None and _na(r["pm_payout"]):
                d.loc[i, "pm_payout"] = pm
                changed = True
                if str(r["settle_src"]) in ("oldb", "nan", "") and pm_mismatch(r["win"], r["push"], pm):
                    mismatches.append({**r.to_dict(), "pm_payout": pm})
            continue
        if r["status"] != "open":
            continue
        x = resolve_row(r, results, now, pm, pm_fallback)
        if x is None:
            if pm is not None and _na(r["pm_payout"]):
                d.loc[i, "pm_payout"] = pm        # Polymarket 已经有结果，我们还没结（开关关着，或 OpenLigaDB 还没比分）
                changed = True
                waiting.append(r.to_dict())
            continue
        cost = float(r["cost"])
        q = close_quote(r)   # F1：只认有效的收盘报价（双边、价差 ≤ 0.10、开球前 3 小时内），否则 CLV 为空
        clv = ((q[0] + q[1]) / 2 / cost - 1.0) if q else np.nan
        d.loc[i, ["status", "hg", "ag", "win", "push", "pnl", "clv", "settle_src"]] = [
            "settled", x["hg"], x["ag"], x["win"], x["push"], x["win"] / cost + x["push"] - 1.0, clv, x["src"]]
        if pm is not None:
            d.loc[i, "pm_payout"] = pm
            if x["src"] == "oldb" and pm_mismatch(x["win"], x["push"], pm):
                mismatches.append({**r.to_dict(), "win": x["win"], "pm_payout": pm})
        by_src[x["src"]] = by_src.get(x["src"], 0) + 1
        n_set += 1
    if n_set or changed:
        _save(d, path)
    return SettleCount(n_set, mismatches, by_src, waiting)


def hit_line(s: pd.DataFrame) -> str:
    """「命中 x%」：按 50-50 结算的注（win = 0.5）单列，不算命中也不算未中（F2）。"""
    w = s["win"].astype(float)
    half = (w - 0.5).abs() < 1e-9
    base = w[~half]
    txt = f"命中 {(base > 0.5).mean():.0%}" if len(base) else "命中 —"
    return txt + (f"（50-50 的 {int(half.sum())} 注不计）" if half.any() else "")


def clv_line(s: pd.DataFrame) -> str:
    """「CLV（有效收盘价 n / N 注）：毛 CLV 平均 x（第一关看的口径）；净 CLV 平均 y、中位数 z」。"""
    t = clv_table(s)
    n = int(t["clv_net"].notna().sum())
    if n == 0:
        return f"CLV：有效收盘价 0 / {len(s)} 注，暂时算不出。"
    fmt = lambda v: "—" if v != v else f"{v:+.1%}"  # noqa: E731
    mid = t["clv_mid"].dropna()
    extra = f"；收盘中间价比入场中间价平均变动 {mid.mean() * 100:+.1f} 个百分点（{len(mid)} 注）" if len(mid) else ""
    return (f"CLV（有效收盘价 {n} / {len(s)} 注）：毛 CLV 平均 {fmt(t['clv_gross'].mean())}"
            f"（收盘中间价 / 入场卖一 − 1，不含手续费）；净 CLV 平均 {fmt(t['clv_net'].mean())}、"
            f"中位数 {fmt(t['clv_net'].median())}（收盘中间价 / 含费成本 − 1，第一关看的口径）{extra}。")


def summary_lines(path: str | Path, now: pd.Timestamp | None = None) -> list[str]:
    d = load(path)
    head = ["", "## 试验性清单的纸面记录", "",
            f"只记账、不下单：开球前 {WINDOW_H[0]:.0f}–{WINDOW_H[1]:.0f} 小时第一次进入清单的结果，按当时卖一加手续费记 1 个单位；"
            f"CLV 用开球前 {CLOSE_MAX_HRS:.0f} 小时内最后一次有效报价（买卖双边都有、价差 ≤ {CLOSE_MAX_SPREAD:.2f}）的中间价，"
            "取不到有效收盘报价的注不算 CLV。", ""]
    if d.empty:
        return head + ["还没有记录。"]
    inb = d["in_band"].astype(str).str.lower() != "false"  # 旧记录没有这一列时当作区间内
    lines = []
    for lab, g0 in (("正式规则（模型概率在区间内）", d[inb]), ("区间外（只作对照）", d[~inb])):
        if g0.empty:
            continue
        s, o = g0[g0["status"] == "settled"], g0[g0["status"] == "open"]
        lines.append(f"- {lab}：已记录 {len(g0)} 注（{g0[['home', 'away', 'kickoff_utc']].drop_duplicates().shape[0]} 场），"
                     f"未结算 {len(o)} 注。")
        if not s.empty:
            pnl = s["pnl"].astype(float)
            lines.append(f"  - 已结算 {len(s)} 注：{hit_line(s)}，合计 {pnl.sum():+.2f} 个单位，"
                         f"收益率 {pnl.mean():+.1%}。")
            lines += src_lines(s)                    # F2：按 Polymarket 结算的、和 Polymarket 不一致的
            gm = s[s["quote_src"].astype(str) == "gamma"] if "quote_src" in s else s.iloc[0:0]
            if not gm.empty:                         # F14：入场报价来自 Gamma 摘要（当时取不到订单簿）的注单列，方便以后剔除
                lines.append(f"  - 其中入场报价来自 Gamma 摘要（取不到订单簿、没有挂单量）的 {len(gm)} 注，"
                             f"收益率 {gm['pnl'].astype(float).mean():+.1%}。")
            lines.append("  - " + clv_line(s))
            grp = ref_group(s)
            for lab2 in REF_GROUPS:
                g = s[grp == lab2]
                if g.empty:
                    continue
                txt = f"  - {lab2}：{len(g)} 注，收益率 {g['pnl'].astype(float).mean():+.1%}"
                if lab2 == REF_GROUPS[0]:  # ⚠ 按参考来源分开看（Pinnacle / 市场平均 …）
                    txt += "；按参考来源：" + "，".join(f"{k} {len(x)} 注 {x['pnl'].astype(float).mean():+.1%}"
                                                    for k, x in g.groupby(ref_source(g), sort=False))
                lines.append(txt)
            lines.append("  - 按规则版本：" + "；".join(f"{k} {len(x)} 注，收益率 {x['pnl'].astype(float).mean():+.1%}"
                                                    for k, x in s.groupby(ruleset_label(s), sort=True)))
    lines += stale_lines(d, now)                     # F13：开球已过 36 小时还没结算的
    if (d["status"] == "settled").any():
        lines.append("- 样本很小时收益率波动很大，至少几十场以后才有参考意义。")
    try:                                             # F16：转正两道关的进度（出错只丢这一小节，不连累上面的汇总）
        gates = gate_lines_from(d)
    except Exception as e:  # noqa: BLE001
        gates = ["", "### 转正两道关", "", f"（这一段生成失败：{type(e).__name__}，见日志）"]
    return head + lines + gates


# ---------------- F16：转正的两道关（用户 12-13 定的规则；口径见审核方案 F16、4.5 的 D1–D3） ----------------
GATE1_N = 50                       # 第一关：区间内累计 ≥ 50 注，且平均净 CLV ≥ 0（12-14 定的是毛 CLV；毛的不含手续费，
                                   # 为正时照样会亏，2026-12-23 用户放开原来的规则后改看净的，毛的只作对照）
GATE1_CLOSE = 0.8                  # 至少八成的注有有效收盘价：只剩一小部分有收盘价时，平均值说明不了全部注
GATE2_N = 200                      # 第二关：累计 ≥ 200 注，收益率 95% 区间下限 > 0，且利润不能全靠 ⚠ 项
CHECKPOINTS = (200, 300, 400, 600)  # D2 没答复：区间按场聚类、每次都显示，但只在这几个检查点的判定有效（反复看会抬高误判）


def match_key(d: pd.DataFrame) -> pd.Series:
    """同一场比赛的键：league|home|away|开球时间到分钟（同一场的几注高度相关，算区间时按场聚类）。"""
    return d["league"].astype(str) + "|" + d["home"].astype(str) + "|" + d["away"].astype(str) + "|" + \
        d["kickoff_utc"].astype(str).str[:16]


def _cluster_ci(vals, cluster, n_boot: int, seed: int) -> tuple[float, float]:
    """按场有放回抽样：每次抽 K 场（K = 场数），统计量 = 抽到的注的合计 / 注数。返回 (2.5%, 97.5%) 分位。"""
    g = pd.DataFrame({"v": np.asarray(vals, dtype=float), "c": np.asarray(cluster)}).groupby("c")["v"].agg(["sum", "size"])
    if g.empty:
        return float("nan"), float("nan")
    sm, n = g["sum"].to_numpy(), g["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), size=(int(n_boot), len(g)))
    bs = sm[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def gate_sample(d: pd.DataFrame) -> pd.DataFrame:
    """两道关看的样本：现行规则（RULESET）、模型概率在区间内（in_band）、特征模型（model_kind 是 glm 或旧行为空）、已结算。
    旧规则下的注不算：规则换过，旧注的成绩说明不了现在这套。"""
    if d is None or d.empty:
        return pd.DataFrame(columns=COLS)
    from . import RULESET

    d = d[pd.to_numeric(d["ruleset"], errors="coerce") == RULESET]
    inb = d["in_band"].astype(str).str.lower() != "false"
    mk = (d["model_kind"].isna() | d["model_kind"].astype(str).str.lower().isin(["glm", "nan", "", "none"])) \
        if "model_kind" in d else True
    return d[inb & mk & (d["status"] == "settled")]


def gate_status(d: pd.DataFrame, n_boot: int = 10000, seed: int = 20261214) -> dict:
    """两道关的数字（按最保守的现口径判定，其他口径一并给出）。d 是整个纸面记录（load() 的结果）。"""
    s = gate_sample(d)
    out = {"n": len(s), "matches": 0, "n_clv": 0}
    if s.empty:
        return out
    key = match_key(s)
    pnl = s["pnl"].astype(float).to_numpy()
    out["matches"] = int(key.nunique())
    out["roi"] = float(pnl.mean())
    out["roi_ci"] = _cluster_ci(pnl, key, n_boot, seed)
    out["roi_ci_naive"] = _cluster_ci(pnl, np.arange(len(s)), n_boot, seed)       # 不聚类（每注独立）作对照
    t = clv_table(s)
    ok = t["clv_net"].notna()
    out["n_clv"] = int(ok.sum())
    for k in ("gross", "net"):
        v = t.loc[ok, f"clv_{k}"]
        out[f"clv_{k}"] = float(v.mean()) if len(v) else float("nan")
        out[f"clv_{k}_ci"] = _cluster_ci(v, key[ok], n_boot, seed) if len(v) else (float("nan"), float("nan"))
    grp = ref_group(s)
    out["groups"] = {g: {"n": int((grp == g).sum()), "roi": float(s.loc[grp == g, "pnl"].astype(float).mean())
                         if (grp == g).any() else float("nan")} for g in REF_GROUPS}
    n = len(s)
    out["gate1"] = {"need": max(0, GATE1_N - n),
                    "covered": out["n_clv"] >= GATE1_CLOSE * n,
                    "pass": bool(n >= GATE1_N and out["n_clv"] >= GATE1_CLOSE * n and out["clv_net"] >= 0)}
    lo = out["roi_ci"][0]
    reached = [c for c in CHECKPOINTS if n >= c]
    out["gate2"] = {"need": max(0, GATE2_N - n), "checkpoint": reached[-1] if reached else None,
                    "at_checkpoint": n in CHECKPOINTS, "ci_ok": bool(n >= GATE2_N and lo > 0)}
    return out


def _pct(v) -> str:
    return "—" if v is None or v != v else f"{v:+.1%}"


def _ci(t) -> str:
    return "—" if t is None or t[0] != t[0] else f"[{t[0]:+.1%}, {t[1]:+.1%}]"


def gate_lines_from(d: pd.DataFrame, n_boot: int = 10000, seed: int = 20261214) -> list[str]:
    g = gate_status(d, n_boot, seed)
    from . import RULESET

    head = ["", f"### 转正两道关（现行规则 ruleset {RULESET}、区间内、特征模型、已结算的纸面记录）", ""]
    if g["n"] == 0:
        return head + [f"- 还没有已结算的区间内注。第一关要 {GATE1_N} 注，第二关要 {GATE2_N} 注。"]
    lines = [f"- 样本：{g['n']} 注 / {g['matches']} 场；有效收盘价 {g['n_clv']} 注。",
             f"- 收益率 {_pct(g['roi'])}，按场聚类的 95% 区间 {_ci(g['roi_ci'])}（不聚类 {_ci(g['roi_ci_naive'])}，只作对照）"
             + ("；场数少于 30 时自助法区间很不可靠，只看趋势。" if g["matches"] < 30 else "。"),
             f"- 毛 CLV（收盘中间价 / 入场卖一 − 1）平均 {_pct(g.get('clv_gross'))}，按场聚类区间 {_ci(g.get('clv_gross_ci'))}；"
             f"净 CLV（收盘中间价 / 含费成本 − 1）平均 {_pct(g.get('clv_net'))}，区间 {_ci(g.get('clv_net_ci'))}。"]
    g1 = g["gate1"]
    if g1["need"]:
        lines.append(f"- 第一关（≥ {GATE1_N} 注、{GATE1_CLOSE:.0%} 以上有收盘价、平均净 CLV ≥ 0）：还差 {g1['need']} 注；"
                     f"目前平均净 CLV {_pct(g.get('clv_net'))}。")
    else:
        why = "" if g1["covered"] else f"只有 {g['n_clv']} / {g['n']} 注有收盘价；"
        lines.append(f"- 第一关（≥ {GATE1_N} 注、{GATE1_CLOSE:.0%} 以上有收盘价、平均净 CLV ≥ 0）："
                     f"{'通过' if g1['pass'] else '未通过'}（{why}平均净 CLV {_pct(g.get('clv_net'))}；毛 CLV {_pct(g.get('clv_gross'))} 只作对照）。")
    g2 = g["gate2"]
    cps = " / ".join(str(c) for c in CHECKPOINTS)
    if g2["need"]:
        lines.append(f"- 第二关（≥ {GATE2_N} 注、按场聚类的收益率 95% 区间下限 > 0、利润不能全靠 ⚠ 项）：还差 {g2['need']} 注。"
                     f"区间的判定仅在 {cps} 注这几个检查点有效（反复查看会抬高误判）。")
    else:
        where = (f"正好在 {g2['checkpoint']} 注检查点上" if g2["at_checkpoint"] else
                 f"最近的检查点是 {g2['checkpoint']} 注；现在不在检查点上，下面的判定只作参考")
        lines.append(f"- 第二关：{where}。收益率区间下限 {_pct(g['roi_ci'][0])} → 按现口径这一项"
                     f"{'通过' if g2['ci_ok'] else '未通过'}；仅检查点有效（{cps} 注）。")
    grp = g["groups"]
    lines.append("  - 「利润不能全靠 ⚠ 项」还没有可执行的定义（待用户定），这里只列三组数字、不下结论：" +
                 "；".join(f"{k} {v['n']} 注、收益率 {_pct(v['roi'])}" for k, v in grp.items()) + "。")
    return head + lines


def shadow_summary_lines(path: str | Path, n_boot: int = 4000, seed: int = 20261214) -> list[str]:
    """O1：影子账本每个变体一行——区间内的注数、场数、命中率、收益率及按场聚类的区间、毛 / 净 CLV。"""
    head = ["", "## 影子账本（不产生任何建议，只用来比较定价来源）", "",
            "和纸面记录同一条规则（双进 / 单队进球、该变体自己的 EV ≥ 8%、卖一 0.05–0.95、开球前 16–34 小时、每个变体每个结果只记一次），"
            "只换概率来源：base = 不带任何调整层（伤停、新闻、休息、红牌）的特征模型，也就是回测里验证过的那个；"
            "ref = 参考赔率推算的概率。报价、结算、CLV 和主记录用同一套函数。每个变体攒到 100 注以上再和主记录配对比较。", ""]
    p_ = Path(path)
    d = load(p_) if p_.exists() else pd.DataFrame(columns=COLS + ["variant"])
    if d.empty or "variant" not in d:
        return head + ["还没有记录。"]
    out = []
    for v, g in d.groupby(d["variant"].astype(str), sort=True):
        inb = g[g["in_band"].astype(str).str.lower() != "false"]
        s = inb[inb["status"] == "settled"]
        txt = (f"- {v}：区间内已记录 {len(inb)} 注（{match_key(inb).nunique()} 场），区间外另有 {len(g) - len(inb)} 注；"
               f"已结算 {len(s)} 注")
        if not s.empty:
            pnl = s["pnl"].astype(float)
            ci = _cluster_ci(pnl, match_key(s), n_boot, seed)
            t = clv_table(s)
            ok = t["clv_net"].notna()
            txt += (f"：{hit_line(s)}，收益率 {_pct(pnl.mean())}（按场聚类 {_ci(ci)}）；有效收盘价 {int(ok.sum())} 注，"
                    f"毛 CLV {_pct(t.loc[ok, 'clv_gross'].mean() if ok.any() else float('nan'))}、"
                    f"净 CLV {_pct(t.loc[ok, 'clv_net'].mean() if ok.any() else float('nan'))}")
        out.append(txt + "。")
    return head + out


def gate_lines(path: str | Path) -> list[str]:
    """报告和 paper_settle.py 里「转正两道关」那一段（summary_lines 末尾已经接上，单独要时用这个）。"""
    return gate_lines_from(load(path))


# —— 新闻是否带来额外胜率：记下「伤停和新闻修正前 / 后」的模型概率和当时的 Polymarket 价格，
#    看市场之后是不是往我们修正的方向走（新闻领先市场 = 额外胜率的来源）。
MOVES_COLS = ["scan_time", "league", "home", "away", "kickoff_utc", "hrs", "market", "pm_type", "token_id",
              "q_base", "q_final", "delta", "best_bid", "best_ask", "mid", "why"]
# F22：新列只能加在末尾，而且要换文件名（news_moves.csv 是追加写的，旧文件留着只读）
MOVES_COLS_V2 = MOVES_COLS + ["kind", "line", "team", "negate"]
MOVES_FILE, MOVES_FILE_V2 = "news_moves.csv", "news_moves_v2.csv"
MAIN_TYPES = ("moneyline", "totals", "both_teams_to_score", "soccer_team_totals")


def record_news_moves(pricings: list, cands: pd.DataFrame, now: pd.Timestamp, path: str | Path) -> int:
    """每次扫描把主要盘口的「修正前概率 q_base、修正后 q_final、买一卖一」追加进 news_moves_v2.csv（F22 起带 kind / line / team / negate）。
    path 指向的文件已经存在、而且是旧表头（没有这四列）时，照旧表头追加，不把列写乱。"""
    from .model.markets import price
    from .model.score_matrix import score_matrix

    if cands is None or cands.empty:
        return 0
    by_match = {(p.inp.home, p.inp.away): p for p in pricings}
    rows = []
    for r in cands[cands["pm_type"].isin(MAIN_TYPES)].itertuples(index=False):
        p = by_match.get((r.home, r.away))
        if p is None:
            continue
        base = score_matrix(p.lam_model[0], p.lam_model[1], p.rho)
        qb = price(base, r.spec)["p_win"]
        bid, ask = r.best_bid, r.best_ask
        mid = (bid + ask) / 2 if bid == bid and ask == ask and bid and ask and ask - bid <= 0.12 else np.nan
        adj = p.adjustments
        why = ""
        if adj is not None and not adj.empty and "reason" in adj:
            big = adj.reindex(adj["pct"].abs().sort_values(ascending=False).index) if "pct" in adj else adj
            why = "；".join(str(x) for x in big["reason"].head(3))
        rows.append({"scan_time": now.isoformat(), "league": r.league, "home": r.home, "away": r.away,
                     "kickoff_utc": str(r.kickoff_utc), "hrs": _hours(r.kickoff_utc, now), "market": r.market, "pm_type": r.pm_type,
                     "token_id": str(r.token_id), "q_base": qb, "q_final": r.q_model, "delta": r.q_model - qb,
                     "best_bid": bid, "best_ask": ask, "mid": mid, "why": why,
                     "kind": r.spec.kind, "line": r.spec.line, "team": r.spec.team, "negate": r.spec.negate})
    if not rows:
        return 0
    p_ = Path(path)
    p_.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(p_):  # 追加写也加锁：两次扫描重叠时两段不会交错
        cols = MOVES_COLS_V2
        if p_.exists() and p_.stat().st_size > 0:
            with open(p_, encoding="utf-8") as f:
                head = f.readline().strip().split(",")
            cols = head if head == MOVES_COLS else MOVES_COLS_V2
        pd.DataFrame(rows, columns=MOVES_COLS_V2)[cols].to_csv(p_, mode="a", header=not (p_.exists() and p_.stat().st_size > 0),
                                                              index=False, float_format="%.4f")
    return len(rows)


def _one_side(d: pd.DataFrame) -> pd.Series:
    """每个盘口只留一侧（F22：同一盘口的 Yes / No 互为镜像，以前算了两遍）。有 negate 列的行留 negate 为假的一侧；
    旧文件没有这一列，按盘口名：不要「非（…）」、大 / 小只留「大」、都进球 / 不都进球只留前者。"""
    neg = d["negate"] if "negate" in d else pd.Series(np.nan, index=d.index)
    has = neg.notna()
    keep_new = ~neg.map(_truthy)
    m = d["market"].astype(str)
    keep_old = ~m.str.startswith("非（") & ~m.str.contains(" 小 ", regex=False) & (m != "双方不都进球")
    return (has & keep_new) | (~has & keep_old)


def news_moves_summary(path: str | Path, min_delta: float = 0.02) -> list[str]:
    """修正幅度 ≥ 2 个百分点的盘口：从第一次出现到开球前最后一次扫描，Polymarket 中间价有多少往我们修正的方向走。
    F22：同一目录下的 news_moves.csv（旧，只读）和 news_moves_v2.csv 都读；每个盘口只算一侧；先按场平均，
    报「N 场里 M 场往我们这边走，平均 x 个百分点（标准误 y）」，盘口个数只作参考（以前报的「160 个结果」其实只有 9 场）。"""
    p_ = Path(path)
    head = ["", "## 新闻有没有领先市场", ""]
    files = [f for f in dict.fromkeys([p_.parent / MOVES_FILE, p_.parent / MOVES_FILE_V2, p_]) if f.exists()]
    if not files:
        return head + ["还没有记录。"]
    d = pd.concat([pd.read_csv(f, dtype={"token_id": str}) for f in files], ignore_index=True)
    d = d.drop_duplicates(["scan_time", "token_id"], keep="last")
    d = d[(d["hrs"] > 0) & _one_side(d)].sort_values("scan_time")
    big = d[d["delta"].abs() >= min_delta]
    if big.empty:
        return head + ["还没有修正幅度 ≥ 2 个百分点、且前后都有报价的盘口。"]
    first = big.groupby("token_id").first()
    last = d.groupby("token_id").last()
    j = first.join(last[["mid", "scan_time"]], rsuffix="_last").dropna(subset=["mid", "mid_last"])
    j = j[j["scan_time"] != j["scan_time_last"]]
    if j.empty:
        return head + [f"修正幅度 ≥ 2 个百分点的盘口 {first.shape[0]} 个，还要等后面的扫描才能看市场怎么走。"]
    j["move"] = (j["mid_last"] - j["mid"]) * np.sign(j["delta"])
    j["match"] = j["home"].astype(str) + "|" + j["away"].astype(str) + "|" + j["kickoff_utc"].astype(str).str[:16]
    pm = j.groupby("match")["move"].mean()
    se = pm.std(ddof=1) / np.sqrt(len(pm)) if len(pm) > 1 else float("nan")
    se_txt = f"（标准误 {se * 100:.1f}）" if se == se else ""
    return head + [f"伤停和新闻让模型概率变动 ≥ 2 个百分点、之后又有报价的盘口（每个盘口只算一侧）来自 {len(pm)} 场："
                   f"{int((pm > 0).sum())} 场市场随后往我们这边走、{int((pm < 0).sum())} 场反方向、{int((pm == 0).sum())} 场没动，"
                   f"按场平均往我们这边走 {pm.mean() * 100:+.1f} 个百分点{se_txt}。",
                   f"作参考：一共 {len(j)} 个盘口，往我们这边 {int((j['move'] > 0).sum())} 个、反方向 {int((j['move'] < 0).sum())} 个、"
                   f"没动 {int((j['move'] == 0).sum())} 个（同一场的盘口高度相关，样本量看场数）。样本攒到几十场以后才有参考意义。"]
