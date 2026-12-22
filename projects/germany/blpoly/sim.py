"""模拟账户：用虚拟本金（元）按试验性清单的规则下单，按下单那一刻订单簿的真实挂单量成交，赛后结算。

只记账，不下单。和纸面记录（data/paper/experimental.csv，开球前 16–34 小时、每注 1 个单位）分开：
纸面记录是转正检验用的干净样本；模拟账户回答「真按这个规则下注，钱会怎么变」。

规则（用户 12-13 同意，本金 5000 元）：
- 选单：和试验性清单一样，双方都进球、单队进球数，模型概率在 35%–65%，含费 EV ≥ 8%，卖一在 0.05–0.95；
  开球前 34 小时到开球前 15 分钟之间，第一次在扫描里出现就下（同一个结果只下一次）。
- 金额：分数凯利（默认 1/4）× 当前本金（起始本金 + 已结算盈亏），单注 ≤ 2%、单场 ≤ 5%、单日 ≤ 15%，
  也不超过账上现金；不足 min_stake 元的不下。
- 成交：沿卖单从低到高吃，只吃含费 EV 仍 ≥ 8% 的档位；挂单量不够就按实际能成交的金额记（部分成交）。
- 换算：Polymarket 以 USDC 计价，按 fx（1 USDC 折合多少元）换算。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .betting.edge import effective_cost, ev_per_dollar, kelly_binary, walk_book
from .iosafe import atomic_to_csv, file_lock, rolling_backup
from .model.markets import MarketSpec
from .settle import SettleCount, _na, pm_mismatch, resolve_row, src_lines, stale_lines
from .paper import REF_GROUPS, _truthy, hit_line, ref_group, ref_source, ruleset_label

FOCUS_TYPES = ("both_teams_to_score", "soccer_team_totals")
COLS = ["placed_at", "hrs", "league", "home", "away", "home_label", "away_label", "kickoff_utc", "market", "pm_type",
        "outcome", "token_id", "kind", "line", "team", "negate", "q_model", "q_ref", "gap_big", "ev", "best_ask",
        "avg_price", "avg_cost", "shares", "stake_usd", "stake_cny", "partial", "status", "hg", "ag", "win", "push",
        "payout_cny", "pnl_cny"]
# 12-14 审核之后追加的列（只加在末尾，已有列的顺序不动；旧行为空）
COLS += ["scan_time"]                     # F3：扫描开始时间（placed_at 是报价时间）
COLS += ["ref_book"]                      # F5：参考赔率来自哪家；没有参考时为空
COLS += ["model_kind"]                    # F11：这注用的进球模型（正常情况下恒为 glm）
COLS += ["inputs"]                        # F18：当时的输入状态 odds=…;li=…;news=…;book=…
COLS += ["ruleset"]                       # 规则版本（blpoly.RULESET）；12-14 及以前的记录是 1
COLS += ["settle_src", "pm_payout"]       # F2：按什么结算的（oldb / pm_5050 / pm）；Polymarket 自己的兑付（0 / 0.5 / 1，核对用）
COLS += ["quote_src"]                     # F14：成交用的报价来自订单簿（book）还是 Gamma 摘要（gamma）
COLS += ["q_base"]                        # O1：不带调整层的特征模型概率（对照用）
TEXT_COLS = ("settle_src", "quote_src")
BJ = "Asia/Shanghai"


@dataclass
class SimConfig:
    bankroll: float = 5000.0          # 起始本金（元）
    fx: float = 6.75                  # 1 USDC 折合多少元
    kelly_fraction: float = 0.25
    max_single: float = 0.02
    max_match: float = 0.05
    max_day: float = 0.15
    min_ev: float = 0.08
    q_min: float = 0.35
    q_max: float = 0.65
    window_min_h: float = 0.25
    window_max_h: float = 34.0
    min_stake: float = 20.0           # 元
    currency: str = "元"
    # F21 的四个开关（D5 没答复：默认全部保持现状）
    day_cap_basis: str = "beijing_date"   # 单日上限的「日」：beijing_date（下单时间的北京日历日，现状）/ kickoff_date（开球的柏林日期）/ rolling_24h
    skip_opposite_side: bool = False      # 打开后：同一场同一盘口（kind / line / team）的反面已有未结算注时不下
    min_shares: float = 0.0               # 成交份数低于它就不下（Polymarket 这些市场的 orderMinSize 是 5 份）；0 = 不检查
    kelly_on_fill: bool = False           # 打开后：用沿卖单成交的均价重算凯利比例，和按卖一算的取较小


DAY_CAP_BASES = ("beijing_date", "kickoff_date", "rolling_24h")


def from_cfg(c) -> SimConfig:
    if c is None:
        return SimConfig()
    get = (lambda k, d: c.get(k, d)) if isinstance(c, dict) else (lambda k, d: getattr(c, k, d))
    base = SimConfig()
    return SimConfig(**{k: type(getattr(base, k))(get(k, getattr(base, k))) for k in base.__dataclass_fields__})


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
    return d[COLS]


def _save(d: pd.DataFrame, path: str | Path) -> None:
    """先滚动备份旧文件（backup/ 下，间隔 ≥ 6 小时），再原子写。调用方应持有 file_lock(path)。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rolling_backup(p)
    atomic_to_csv(d[COLS], p, index=False, float_format="%.4f")


def _hours(kickoff, now: pd.Timestamp) -> float:
    k = pd.Timestamp(kickoff)
    k = k.tz_localize("UTC") if k.tzinfo is None else k
    return (k - now).total_seconds() / 3600


def account(d: pd.DataFrame, cfg: SimConfig) -> dict:
    """本金 = 起始 + 已结算盈亏；现金 = 本金 − 未结算注的投入。"""
    settled = d[d["status"] == "settled"] if not d.empty else d
    open_ = d[d["status"] == "open"] if not d.empty else d
    realized = float(settled["pnl_cny"].sum()) if not settled.empty else 0.0
    at_risk = float(open_["stake_cny"].sum()) if not open_.empty else 0.0
    bank = cfg.bankroll + realized
    return {"bankroll": bank, "realized": realized, "at_risk": at_risk, "cash": bank - at_risk,
            "n_open": len(open_), "n_settled": len(settled)}


def _match_key(r) -> str:
    return f"{r['league']}|{r['home']}|{r['away']}|{str(r['kickoff_utc'])[:16]}"


def _side_key(kind, line, team, negate) -> tuple[tuple, bool]:
    """同一个二元盘口的两面归成同一个键：半球线的「小」= 「大」取反（team_under 1.5 ≡ team_over 1.5 的 No）。返回 (盘口键, 是否取反)。"""
    neg = str(negate).lower() == "true" if not isinstance(negate, bool) else negate
    ln = None if line is None or (isinstance(line, float) and line != line) else float(line)
    half = ln is not None and abs(ln * 2 - round(ln * 2)) < 1e-9 and abs(ln - round(ln)) > 1e-9
    if half and kind in ("team_under", "total_under"):
        kind, neg = kind.replace("under", "over"), not neg
    tm = team if isinstance(team, str) else None
    return (kind, ln, tm), neg


def _day_bucket(cfg: "SimConfig", now: pd.Timestamp, kickoff) -> str:
    if cfg.day_cap_basis == "kickoff_date":
        k = pd.Timestamp(kickoff)
        k = k.tz_localize("UTC") if k.tzinfo is None else k
        return "ko:" + str(k.tz_convert("Europe/Berlin").date())
    if cfg.day_cap_basis == "rolling_24h":
        return "rolling"
    return "bj:" + str(now.tz_convert(BJ).date())


def _day_used(d: pd.DataFrame, cfg: "SimConfig", now: pd.Timestamp, bucket: str) -> float:
    """这个「日」里已经下了多少（元）。beijing_date：下单时间在今天（北京）的；kickoff_date：开球在同一个柏林日期的；
    rolling_24h：过去 24 小时内下的。"""
    if d.empty:
        return 0.0
    if bucket.startswith("ko:"):
        ko = pd.to_datetime(d["kickoff_utc"], utc=True, format="mixed", errors="coerce")
        return float(d.loc[ko.dt.tz_convert("Europe/Berlin").dt.date.astype(str) == bucket[3:], "stake_cny"].sum())
    placed = pd.to_datetime(d["placed_at"], utc=True, errors="coerce", format="mixed")
    if bucket == "rolling":
        return float(d.loc[(placed > now - pd.Timedelta(hours=24)) & (placed <= now), "stake_cny"].sum())
    return float(d.loc[placed.dt.tz_convert(BJ).dt.date.astype(str) == bucket[3:], "stake_cny"].sum())


def trade(cands: pd.DataFrame, now: pd.Timestamp, path: str | Path, cfg: SimConfig,
          scan_time: pd.Timestamp | None = None) -> list[dict]:
    """按规则给本次扫描里新出现的结果下模拟单。返回新下的单（dict 列表）。
    now 是报价的时间（F3），写进 placed_at；scan_time 是扫描开始时间（不给就等于 now）。"""
    if cands is None or cands.empty or "pm_type" not in cands:
        return []
    c = cands[cands["pm_type"].isin(FOCUS_TYPES)].copy()
    if c.empty:
        return []
    c["token_id"] = c["token_id"].astype(str)
    c["hrs"] = [_hours(k, now) for k in c["kickoff_utc"]]
    with file_lock(path):  # load → 改 → 保存 整段加锁：两次扫描重叠时不丢单、不超上限
        return _trade_locked(c, now, path, cfg, scan_time if scan_time is not None else now)


def _trade_locked(c: pd.DataFrame, now: pd.Timestamp, path, cfg: SimConfig, scan_time: pd.Timestamp) -> list[dict]:
    from . import RULESET

    d = load(path)
    seen = set(d["token_id"].astype(str)) if not d.empty else set()
    c = c[(c["ev"] >= cfg.min_ev) & c["q_model"].between(cfg.q_min, cfg.q_max) & c["best_ask"].between(0.05, 0.95)
          & c["hrs"].between(cfg.window_min_h, cfg.window_max_h) & ~c["token_id"].isin(seen)]
    if "no_new" in c:                      # F11：特征模型退回 DC 的比赛不下单
        c = c[~c["no_new"].map(_truthy)]
    if c.empty:
        return []
    c = c.sort_values(["hrs", "ev"], ascending=[True, False])
    acct = account(d, cfg)
    bank, cash = acct["bankroll"], acct["cash"]
    if cfg.day_cap_basis not in DAY_CAP_BASES:
        raise ValueError(f"sim.day_cap_basis 只能是 {DAY_CAP_BASES}，现在是 {cfg.day_cap_basis!r}")
    day_used: dict[str, float] = {}       # 「日」→ 已下金额（F21：按 day_cap_basis 分桶；默认是今天的北京日期，和以前一样）
    match_used: dict[str, float] = {}
    open_sides: dict[tuple, set] = {}     # (场, 盘口键) → 已有未结算注的方向（F21 skip_opposite_side 用）
    if not d.empty:
        for _, r in d[d["status"] == "open"].iterrows():
            match_used[_match_key(r)] = match_used.get(_match_key(r), 0.0) + float(r["stake_cny"])
            k, neg = _side_key(r["kind"], r["line"], r["team"], r["negate"])
            open_sides.setdefault((_match_key(r), k), set()).add(neg)
    rows = []
    for _, r in c.iterrows():
        rate = float(r.get("fee_rate", 0.05)) if r.get("fee_rate", None) == r.get("fee_rate", None) else 0.05
        expo = float(r.get("fee_exp", 1.0)) if r.get("fee_exp", None) == r.get("fee_exp", None) else 1.0
        q = float(r["q_model"])
        cost = float(r["cost"])
        spec: MarketSpec = r["spec"]
        key = _match_key(r)
        side_k, side_neg = _side_key(spec.kind, spec.line, spec.team, spec.negate)
        if cfg.skip_opposite_side and (not side_neg) in open_sides.get((key, side_k), set()):
            continue                          # F21：同一盘口的反面已有未结算注（两注必有一输）
        f = min(kelly_binary(q, cost) * cfg.kelly_fraction, cfg.max_single)
        want = f * bank
        bucket = _day_bucket(cfg, now, r["kickoff_utc"])
        if bucket not in day_used:
            day_used[bucket] = _day_used(d, cfg, now, bucket)
        want = min(want, cfg.max_match * bank - match_used.get(key, 0.0), cfg.max_day * bank - day_used[bucket], cash)
        if want < cfg.min_stake:
            continue
        asks = r.get("_asks") if isinstance(r.get("_asks"), list) else [(float(r["best_ask"]), math.inf)]
        # 只吃含费 EV 仍 ≥ 门槛的档位
        good = [(px, sz) for px, sz in sorted(asks) if ev_per_dollar(q, effective_cost(px, rate, expo)) >= cfg.min_ev]
        if not good:
            continue
        fill = walk_book(good, want / cfg.fx, rate, expo)
        if cfg.kelly_on_fill and fill["shares"] > 0:   # F21：按成交均价重算凯利，取较小
            want2 = min(want, min(kelly_binary(q, fill["avg_cost"]) * cfg.kelly_fraction, cfg.max_single) * bank)
            if want2 < fill["spent"] * cfg.fx - 1e-9:
                want = want2
                fill = walk_book(good, want / cfg.fx, rate, expo)
        stake_usd = fill["spent"]
        stake_cny = stake_usd * cfg.fx
        if stake_cny < cfg.min_stake:
            continue
        if cfg.min_shares > 0 and fill["shares"] < cfg.min_shares:
            continue                          # F21：低于 Polymarket 的最小下单量
        row = {"placed_at": now.isoformat(), "hrs": r["hrs"], "league": r["league"], "home": r["home"], "away": r["away"],
               "home_label": r["home_label"], "away_label": r["away_label"], "kickoff_utc": str(r["kickoff_utc"]),
               "market": r["market"], "pm_type": r["pm_type"], "outcome": r.get("outcome"), "token_id": r["token_id"],
               "kind": spec.kind, "line": spec.line, "team": spec.team, "negate": spec.negate,
               "q_model": q, "q_ref": r.get("q_ref"),
               "gap_big": None if pd.isna(r.get("q_ref")) else _truthy(r.get("gap_big")),   # 没有参考：空，不是 False
               "ref_book": (r.get("ref_book") or None) if not pd.isna(r.get("q_ref")) else None,
               "inputs": r.get("inputs"), "scan_time": scan_time.isoformat(), "ruleset": RULESET,
               "model_kind": r.get("model_kind"), "quote_src": r.get("quote_src"), "q_base": r.get("q_base"),
               "ev": r["ev"], "best_ask": r["best_ask"], "avg_price": fill["avg_price"], "avg_cost": fill["avg_cost"],
               "shares": fill["shares"], "stake_usd": stake_usd, "stake_cny": stake_cny,
               "partial": stake_cny < want - 0.5, "status": "open"}
        rows.append(row)
        match_used[key] = match_used.get(key, 0.0) + stake_cny
        day_used[bucket] += stake_cny
        open_sides.setdefault((key, side_k), set()).add(side_neg)
        cash -= stake_cny
    if rows:
        new = pd.DataFrame(rows, columns=COLS)
        d = pd.concat([d, new], ignore_index=True) if not d.empty else new
        _save(d, path)
    return rows


def settle(path: str | Path, results: pd.DataFrame, cfg: SimConfig, now: pd.Timestamp | None = None,
           pm_payouts: dict | None = None, pm_fallback: bool = False) -> int:
    """用赛果（OpenLigaDB to_frame 格式）结算已结束的比赛。返回结算的注数（SettleCount，是 int）。
    pm_payouts / pm_fallback 的意思和 paper.settle 一样（F2）：50-50 结算时兑付 = 份数 × 0.5，占着的现金随之释放。
    12-21 定时任务那样只传前三个参数时，和以前完全一样。"""
    if (results is None or results.empty) and not pm_payouts:
        return SettleCount(0)
    with file_lock(path):
        return _settle_locked(path, results, cfg, now, pm_payouts or {}, pm_fallback)


def _settle_locked(path, results: pd.DataFrame | None, cfg: SimConfig, now: pd.Timestamp | None, pm_payouts: dict,
                   pm_fallback: bool) -> int:
    d = load(path)
    if d.empty:
        return SettleCount(0)
    now = now or pd.Timestamp.now(tz="UTC")
    n_set, changed, mismatches, by_src, waiting = 0, False, [], {}, []
    for i, r in d.iterrows():
        pm = pm_payouts.get(str(r["token_id"]))
        if r["status"] == "settled":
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
                d.loc[i, "pm_payout"] = pm
                changed = True
                waiting.append(r.to_dict())
            continue
        payout_usd = float(r["shares"]) * x["win"] + float(r["stake_usd"]) * x["push"]
        payout = payout_usd * cfg.fx
        d.loc[i, ["status", "hg", "ag", "win", "push", "payout_cny", "pnl_cny", "settle_src"]] = [
            "settled", x["hg"], x["ag"], x["win"], x["push"], payout, payout - float(r["stake_cny"]), x["src"]]
        if pm is not None:
            d.loc[i, "pm_payout"] = pm
            if x["src"] == "oldb" and pm_mismatch(x["win"], x["push"], pm):
                mismatches.append({**r.to_dict(), "win": x["win"], "pm_payout": pm})
        by_src[x["src"]] = by_src.get(x["src"], 0) + 1
        n_set += 1
    if n_set or changed:
        _save(d, path)
    return SettleCount(n_set, mismatches, by_src, waiting)


def _score(r) -> str:
    """「最近结算」表里的比分：按 Polymarket 50-50 结算的没有比分（F2）。"""
    if _na(r.get("hg")) or _na(r.get("ag")):
        return "50-50" if str(r.get("settle_src")) == "pm_5050" or abs(float(r["win"]) - 0.5) < 1e-9 else "Polymarket 结算"
    return f"{int(r['hg'])}:{int(r['ag'])}"


def _bj(ts) -> str:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert(BJ).strftime("%m-%d %H:%M")


def summary_lines(path: str | Path, cfg: SimConfig, new: list[dict] | None = None, now: pd.Timestamp | None = None) -> list[str]:
    d = load(path)
    a = account(d, cfg)
    cur = cfg.currency
    out = ["", f"## 模拟账户（{cfg.bankroll:.0f} {cur}起步，按试验性清单规则，只记账不下单）", "",
           f"规则：模型概率 {cfg.q_min:.0%}–{cfg.q_max:.0%}、含费 EV ≥ {cfg.min_ev:.0%} 的双进 / 单队进球结果，"
           f"开球前 {cfg.window_max_h:.0f} 小时内第一次出现就下；金额 = {cfg.kelly_fraction:g} 凯利 × 本金，"
           f"单注 ≤ {cfg.max_single:.0%}、单场 ≤ {cfg.max_match:.0%}、单日 ≤ {cfg.max_day:.0%}；"
           f"按当时卖单的真实挂单量成交；1 USDC 按 {cfg.fx:g} {cur} 换算。", "",
           f"- 本金 {a['bankroll']:.0f} {cur}（已结算盈亏 {a['realized']:+.0f} {cur}），"
           f"未结算 {a['n_open']} 注共 {a['at_risk']:.0f} {cur}，可用现金 {a['cash']:.0f} {cur}。"]
    s = d[d["status"] == "settled"] if not d.empty else d
    if not s.empty:
        staked = float(s["stake_cny"].sum())
        out.append(f"- 已结算 {len(s)} 注：{hit_line(s)}，投入 {staked:.0f} {cur}，"
                   f"盈亏 {s['pnl_cny'].sum():+.0f} {cur}（收益率 {s['pnl_cny'].sum() / staked:+.1%}）。")
        out += [x[2:] for x in src_lines(s)]           # F2：按 Polymarket 结算的、和 Polymarket 不一致的
        grp = ref_group(s)
        parts = []
        for lab2 in REF_GROUPS:
            g = s[grp == lab2]
            if g.empty:
                continue
            txt = f"{lab2} {len(g)} 注、盈亏 {g['pnl_cny'].sum():+.0f} {cur}"
            if lab2 == REF_GROUPS[0]:  # ⚠ 按参考来源分开看
                txt += "（" + "；".join(f"{k} {len(x)} 注 {x['pnl_cny'].sum():+.0f} {cur}"
                                       for k, x in g.groupby(ref_source(g), sort=False)) + "）"
            parts.append(txt)
        out.append("- 已结算按参考赔率分组：" + "；".join(parts) + "。")
        out.append("- 已结算按规则版本：" + "；".join(f"{k} {len(x)} 注、盈亏 {x['pnl_cny'].sum():+.0f} {cur}"
                                              for k, x in s.groupby(ruleset_label(s), sort=True)) + "。")
    if new:
        out += ["", "本次新下的模拟单：", "", f"| 比赛 | 开球（北京） | 盘口 | 模型概率 | 成交均价（含费） | 金额（{cur}） | 赢了可得（{cur}） |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in new:
            part = "（挂单不够，部分成交）" if r["partial"] else ""
            out.append(f"| {r['home_label']} vs {r['away_label']} | {_bj(r['kickoff_utc'])} | {r['market']}"
                       f"{' ⚠' if r['gap_big'] else ''} | {r['q_model']:.1%} | {r['avg_cost']:.3f} | "
                       f"{r['stake_cny']:.0f}{part} | {r['shares'] * cfg.fx:.0f} |")
    stale = stale_lines(d, now, label=lambda r: f"{r['home_label']} vs {r['away_label']}（北京 {_bj(r['kickoff_utc'])}）"
                                               f"{r['market']}，{float(r['stake_cny']):.0f} {cur}")
    if stale:                                        # F13：开球已过 36 小时还没结算的（钱一直被占着）
        out += [""] + stale
    o = d[d["status"] == "open"] if not d.empty else d
    if not o.empty:
        out += ["", "未结算：", "", f"| 比赛 | 开球（北京） | 盘口 | 成交均价（含费） | 金额（{cur}） | 赢了可得（{cur}） |",
                "| --- | --- | --- | --- | --- | --- |"]
        for _, r in o.sort_values("kickoff_utc").iterrows():
            out.append(f"| {r['home_label']} vs {r['away_label']} | {_bj(r['kickoff_utc'])} | {r['market']} | "
                       f"{r['avg_cost']:.3f} | {r['stake_cny']:.0f} | {r['shares'] * cfg.fx:.0f} |")
    if not s.empty:
        out += ["", "最近结算：", "", f"| 比赛 | 比分 | 盘口 | 金额（{cur}） | 盈亏（{cur}） |", "| --- | --- | --- | --- | --- |"]
        for _, r in s.tail(10).iterrows():
            out.append(f"| {r['home_label']} vs {r['away_label']} | {_score(r)} | {r['market']} | "
                       f"{r['stake_cny']:.0f} | {r['pnl_cny']:+.0f} |")
    return out
