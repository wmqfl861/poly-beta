"""纸面记录和模拟账户共用的结算规则（审核方案 F13 第 1 步、F2）。

- 开球后 MIN_ELAPSED（105 分钟）才结算（F13）。
- 赛果在 [原定开球 − 6 小时, Polymarket 截止时间] 之间找（F2）：比赛只推迟十几个小时（次日补赛）时 Polymarket 按实际赛果结算，
  以前 ±6 小时的窗口找不到；截止时间之后才踢的补赛不算（Polymarket 那时已经按 50-50 结算了）。
- Polymarket 的规则（真实市场的 description 原文）：比赛取消、没在「原定日期（美东）+2 天 23:59」之前开球、或腰斩后到那时
  还没有正式结果，按 50-50 结算——每份兑付 0.5（不是退本）。
- OpenLigaDB 找不到赛果、开球已过 STALE_AFTER（36 小时）、并且 Polymarket 已经给出结算结果时：
  settle.pm_fallback 打开（用户 12-14 同意 D4）就按 Polymarket 的结果结算（0.5 → settle_src=pm_5050；0 / 1 → pm），
  没打开就保持未结算，只在报告里提示。正常比赛照旧按 OpenLigaDB 比分结算（settle_src=oldb），并和 Polymarket 逐注核对。
"""
from __future__ import annotations

import math

import pandas as pd

MIN_ELAPSED = pd.Timedelta(minutes=105)   # 开球后至少这么久才结算：90 分钟 + 中场 + 补时，再早不可能踢完（F13）
STALE_AFTER = pd.Timedelta(hours=36)      # 开球后这么久还没结算的，列进报告「超时未结算」（可能延期 / 取消 / 腰斩）
EARLY_WINDOW = pd.Timedelta(hours=6)      # 赛果的开球时间最多比原定早这么久
RECHECK_DAYS = 3                          # 已结算、还没记 Polymarket 结算结果的，开球后这么多天内每次扫描都去查
SRC_NAMES = {"oldb": "OpenLigaDB 比分", "pm_5050": "Polymarket 50-50", "pm": "Polymarket 结算结果"}


def _utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _na(x) -> bool:
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def can_settle(kickoff, now: pd.Timestamp) -> bool:
    """开球已过 MIN_ELAPSED 才允许结算（数据源早早把比赛标成「已结束」也不行）。"""
    return now >= _utc(kickoff) + MIN_ELAPSED


def pm_deadline(ko_utc) -> pd.Timestamp:
    """Polymarket 的「没开球就 50-50」截止时间：原定日期（美东）+2 天 23:59，返回 UTC。
    例：周五 12-11 19:30 UTC → 周日 23:59 ET；周六 12-12 14:30 UTC → 周一 23:59 ET（夏令时切换按当地钟点算）。"""
    d = _utc(ko_utc).tz_convert("America/New_York").normalize() + pd.DateOffset(days=3)
    return (d - pd.Timedelta(minutes=1)).tz_convert("UTC")


def find_result(res: pd.DataFrame | None, league, home_label, away_label, home, away, ko, now: pd.Timestamp):
    """在 [原开球 − 6h, pm_deadline(原开球)] 之间找这对球队已结束的比赛；找到且实际开球已过 MIN_ELAPSED，
    返回 (hg, ag, 实际开球 UTC)，否则 None。res 是 OpenLigaDB to_frame 的格式（league/kickoff/home/away/finished/hg/ag）。"""
    from .textutil import best_match

    if res is None or res.empty:
        return None
    ko = _utc(ko)
    r = res[res["finished"].astype(bool) & res["hg"].notna() & res["ag"].notna() & (res["league"] == league)]
    if r.empty:
        return None
    kk = pd.to_datetime(r["kickoff"], utc=True)
    cand = r[(kk >= ko - EARLY_WINDOW) & (kk <= pm_deadline(ko))]
    if cand.empty:
        return None
    h = best_match(str(home_label), list(cand["home"])) or best_match(str(home), list(cand["home"]))
    a = best_match(str(away_label), list(cand["away"])) or best_match(str(away), list(cand["away"]))
    m = cand[(cand["home"] == h) & (cand["away"] == a)]
    if len(m) != 1:
        return None
    actual = _utc(m["kickoff"].iloc[0])
    if not can_settle(actual, now):
        return None
    return int(m["hg"].iloc[0]), int(m["ag"].iloc[0]), actual


def pm_mismatch(win, push, pm) -> bool:
    """按 OpenLigaDB 比分算出的 win 和 Polymarket 的兑付不一致（只比半球线：push 为 0 的）。"""
    if _na(pm) or _na(win):
        return False
    if not _na(push) and float(push) > 0:
        return False
    return abs(float(win) - float(pm)) > 1e-6


def resolve_row(r, res: pd.DataFrame | None, now: pd.Timestamp, pm=None, pm_fallback: bool = False) -> dict | None:
    """一行 open 记录该怎么结算。返回 {"src", "hg", "ag", "win", "push"} 或 None（保持 open）。
    r 要有 league / home_label / away_label / home / away / kickoff_utc / kind / line / team / negate。"""
    from .model.markets import MarketSpec, settlement

    ko = _utc(r["kickoff_utc"])
    found = find_result(res, r["league"], r["home_label"], r["away_label"], r["home"], r["away"], ko, now)
    if found is not None:
        hg, ag, _ = found
        line = None if _na(r["line"]) else float(r["line"])
        team = r["team"] if isinstance(r["team"], str) else None
        spec = MarketSpec(r["kind"], line, team, str(r["negate"]).lower() == "true")
        win, push = settlement(spec, max(hg, ag) + 2)
        return {"src": "oldb", "hg": hg, "ag": ag, "win": float(win[hg, ag]), "push": float(push[hg, ag])}
    if pm_fallback and not _na(pm) and now > ko + STALE_AFTER:
        p = float(pm)
        return {"src": "pm_5050" if abs(p - 0.5) < 1e-9 else "pm", "hg": math.nan, "ag": math.nan, "win": p, "push": 0.0}
    return None


class SettleCount(int):
    """settle() 的返回值：结算的注数（还是 int，打印、比较、%d 都和以前一样）；另外带着：
    mismatches：按 OpenLigaDB 结算、但和 Polymarket 的兑付不一致的行（调用方打 WARNING、写进报告）；
    by_src：这次各来源结算了几注；pm_waiting：Polymarket 已有结果、但 settle.pm_fallback 关着而保持未结算的行。"""

    def __new__(cls, n: int = 0, mismatches=(), by_src=None, pm_waiting=()):
        obj = super().__new__(cls, int(n))
        obj.mismatches = list(mismatches)
        obj.by_src = dict(by_src or {})
        obj.pm_waiting = list(pm_waiting)
        return obj


def tokens_to_check(d: pd.DataFrame | None, now: pd.Timestamp, recent_days: int = RECHECK_DAYS) -> list[str]:
    """要向 Polymarket 查结算结果的 token：open 且已过开球时间的，加上开球后 recent_days 天内已结算、pm_payout 还空着的。"""
    if d is None or d.empty or "token_id" not in d:
        return []
    ko = pd.to_datetime(d["kickoff_utc"], utc=True, format="mixed", errors="coerce")
    pmp = d["pm_payout"] if "pm_payout" in d else pd.Series(float("nan"), index=d.index)
    want = ((d["status"] == "open") & (ko < now)) | (
        (d["status"] == "settled") & pmp.isna() & (ko < now) & (ko > now - pd.Timedelta(days=recent_days)))
    return list(dict.fromkeys(d.loc[want, "token_id"].astype(str)))


def stale_open(d: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """开球已过 STALE_AFTER 还是 open 的行。"""
    if d is None or d.empty:
        return d
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    ko = pd.to_datetime(d["kickoff_utc"], utc=True, format="mixed", errors="coerce")
    return d[(d["status"] == "open") & (ko + STALE_AFTER < now)]


def stale_lines(d: pd.DataFrame, now: pd.Timestamp | None = None, label=None) -> list[str]:
    """报告里的「超时未结算」几行；没有就返回空列表。label(row) 给出每行的显示文字。"""
    st = stale_open(d, now)
    if st is None or st.empty:
        return []
    from .pipeline import _bj

    label = label or (lambda r: f"{r['home_label']} vs {r['away_label']}（北京 {_bj(_utc(r['kickoff_utc']))}）{r['market']}")

    def pm_note(r) -> str:
        p = r.get("pm_payout") if hasattr(r, "get") else None
        if _na(p):
            return ""
        return "；Polymarket 已按 50-50 结算" if abs(float(p) - 0.5) < 1e-9 else f"；Polymarket 已结算（兑付 {float(p):g}）"

    return [f"- 超时未结算：{len(st)} 注开球已过 {STALE_AFTER.total_seconds() / 3600:.0f} 小时还没有赛果"
            "（可能延期 / 取消 / 腰斩，先保持未结算）："] + [f"  - {label(r)}{pm_note(r)}" for _, r in st.iterrows()]


def src_lines(s: pd.DataFrame) -> list[str]:
    """已结算的行按结算来源计数、和 Polymarket 不一致的行（报告用）。没有值得说的就返回空列表。"""
    out = []
    if s is None or s.empty or "settle_src" not in s:
        return out
    src = s["settle_src"].fillna("")
    if (src.isin(["pm_5050", "pm"])).any():
        cnt = src.replace("", "oldb").value_counts()
        out.append("  - 按结算来源：" + "，".join(f"{SRC_NAMES.get(k, k)} {v} 注" for k, v in cnt.items()) + "。")
    if "pm_payout" in s:
        mm = pd.Series([pm_mismatch(w, p, m) for w, p, m in zip(s["win"], s["push"], s["pm_payout"])], index=s.index)
        bad = s[mm & src.isin(["oldb", ""])]
        if not bad.empty:
            out.append(f"  - ⚠ 和 Polymarket 的结算不一致：{len(bad)} 注（按 OpenLigaDB 比分记账，请人工核对比分）："
                       + "；".join(f"{r['home_label']} vs {r['away_label']} {r['market']}（我们 {float(r['win']):g}，"
                                  f"Polymarket {float(r['pm_payout']):g}）" for _, r in bad.head(5).iterrows()))
    return out
