"""模拟交易评估（审核报告 P1-3）：命令 `paper-eval`，输出 reports/paper/eval.md。只读账本和日志，不改它们；
唯一写的数据文件是赛果缓存 data/results_pm.csv（从 Polymarket Gamma 已结束赛事取比分）。

内容（都按比赛聚类；同一规则族内同一盘口只算一次；规则之间不加总）：
1. 下注层面（按规则族去重）：含费收盘线价值 ± 聚类标准误、按开赛价的运气 z、平注回报率和按比赛自助的 90% 区间。
2. 市场层面记分牌：每场取开赛前 2 小时左右（0.9–3.6 小时内离 2 小时最近）的那次扫描，所有两边有报价、价差 ≤ 4.5 分的
   YES 盘口，模型价对比 Polymarket 中间价的对数损失差、Brier 差、“谁对”的斜率 b（0 = 市场对，1 = 模型对），分联赛、
   分盘口类型、逐周累计。（审核报告的 eval1.py 用的就是这个选法，附录的 28 场 / 509 个盘口 / +13.0 按它复现。）
3. 新闻层：调整量对之后 Polymarket 强弱（主胜、客胜对数几率之差）变化的斜率和相关，分“有官方首发 / 没有 / 不知道”。
4. 方向敞口：押进球多 / 进球少 / 强弱各多少个、多少金额（按规则族）。
5. 第五节的判定表：默认规则累计 50 / 100 / 200 个不同盘口时的检查点和结论。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..model.markets import Market
from . import paper

KIND = {"home_win": "1x2", "draw": "1x2", "away_win": "1x2", "btts": "btts", "total": "total", "spread": "spread",
        "team_total": "team_total"}
KIND_CN = {"1x2": "胜平负", "btts": "双方进球", "total": "总进球大小", "spread": "让球", "team_total": "单队进球大小"}
LEAGUE_CN = {"serie_a": "意甲", "serie_b": "意乙"}
SIGNAL_COLS = ["扫描时间", "联赛", "主队", "客队", "开球", "方向", "token", "盘口类型", "盘线", "球队", "公允价", "模型价",
               "PM中间价", "买一", "卖一", "定价来源", "阵容调整"]
RESULTS = "data/results_pm.csv"
CHECKPOINTS = (50, 100, 200)
DEFAULT_FAMILY = "挑剔规则+新闻"


# ---------- 赛果 ----------

def fetch_results(canonical: set, start, end=None, cache: str | Path = RESULTS, closed=None, log=print) -> pd.DataFrame:
    """Polymarket 已结束赛事的比分（主赛事），队名按信号日志的规范名映射。按缓存续取：只抓缓存里最后一场之前 2 天以后的。"""
    from ..data import polymarket
    from ..data.teams import TeamMapper

    if closed is None:
        from ..backtest.pm_history import closed_events as closed
    p = Path(cache)
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["联赛", "主队", "客队", "开球", "主队进球", "客队进球"])
    end = pd.Timestamp.now(tz="UTC").tz_convert(None) if end is None else pd.Timestamp(end)
    lo = pd.Timestamp(start)
    if len(old):
        lo = max(lo, pd.to_datetime(old["开球"]).max() - pd.Timedelta(days=2))
    mapper = TeamMapper(canonical)
    rows = []
    series = polymarket.series_ids(log=None)
    for lg in ("serie_a", "serie_b"):
        try:
            evs = closed(series[lg], lo.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%dT%H:%M:%S"))
        except Exception as e:  # noqa: BLE001
            if log:
                log(f"{lg} 已结束赛事取不到（{type(e).__name__}），用缓存里的赛果")
            continue
        for e in evs:
            if "more markets" in (e.get("title") or "").lower():
                continue
            m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(e.get("score") or ""))
            if not m:
                continue
            h, a, _ = polymarket.parse_event(e)
            ko = polymarket.event_kickoff(e)
            hm, am = mapper.map(h), mapper.map(a)
            if hm and am and ko is not None:
                rows.append({"联赛": lg, "主队": hm, "客队": am, "开球": str(ko), "主队进球": int(m.group(1)),
                             "客队进球": int(m.group(2))})
    new = pd.DataFrame(rows, columns=old.columns)
    allr = pd.concat([old, new], ignore_index=True) if len(old) else new
    allr = allr.assign(开球=pd.to_datetime(allr["开球"]).astype(str)).drop_duplicates(["主队", "客队", "开球"], keep="last")
    if len(new):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        allr.to_csv(tmp, index=False)
        tmp.replace(p)
    return allr.reset_index(drop=True)


# ---------- 统计小工具 ----------

def cluster_ratio_slope(d: pd.Series, e: pd.Series, groups: pd.Series) -> tuple[float, float]:
    """过原点回归 e = b·d 的 b 和按比赛聚类的标准误。"""
    dd = float((d * d).sum())
    if dd <= 0:
        return np.nan, np.nan
    b = float((d * e).sum()) / dd
    u = d * (e - b * d)
    cs = u.groupby(groups).sum()
    G = cs.size
    se = float(np.sqrt((cs ** 2).sum() * (G / (G - 1) if G > 1 else 1.0))) / dd
    return b, se


def bootstrap_ci(values: pd.Series, groups: pd.Series, stat=np.mean, n: int = 2000, seed: int = 0,
                 q=(0.05, 0.95)) -> tuple[float, float]:
    """按比赛整场重抽样的区间。"""
    g = pd.Series(groups).reset_index(drop=True)
    v = pd.Series(values).reset_index(drop=True)
    keys = g.unique()
    if len(keys) < 2:
        return np.nan, np.nan
    idx = {k: np.flatnonzero(g.to_numpy() == k) for k in keys}
    rng = np.random.default_rng(seed)
    out = []
    arr = v.to_numpy(dtype=float)
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        rows = np.concatenate([idx[k] for k in pick])
        out.append(stat(arr[rows]))
    return float(np.quantile(out, q[0])), float(np.quantile(out, q[1]))


def _fmt(t: pd.DataFrame, digits: dict | None = None) -> pd.DataFrame:
    t = t.copy()
    for c in t.columns:
        if t[c].dtype.kind == "f":
            d = (digits or {}).get(c, 1)
            t[c] = t[c].map(lambda v, d=d: "" if pd.isna(v) else f"{v:.{d}f}")
    return t


# ---------- 1. 下注层面 ----------

def bet_level(led: pd.DataFrame) -> pd.DataFrame:
    d = led[led["状态"] == "已结算"].copy()
    if d.empty:
        return pd.DataFrame()
    for c in ("份数", "成交比例", "单价", "盈亏", "结果", "开赛价"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["规则族"] = d["规则"].map(paper.rule_family)
    d["_match"] = d["主队"] + " vs " + d["客队"] + " " + pd.to_datetime(d["开球"]).dt.strftime("%m-%d")
    rows = []
    for (fam, act), g in d.groupby(["规则族", "动作"]):
        g = g.sort_values("记录时间", kind="stable").drop_duplicates("token")
        clv = g["开赛价"] - g["单价"]
        m, se, G = paper.cluster_mean_se(clv, g["_match"])
        flat = g["盈亏"] / (g["份数"] * g["成交比例"] * g["单价"])
        lo, hi = bootstrap_ci(flat.fillna(0.0), g["_match"])
        rows.append({"规则族": fam, "动作": act, "盘口数": len(g), "比赛场数": G, "含费收盘线价值(点)": 100 * m,
                     "标准误(点)": 100 * se, "运气z": paper.luck_z(g["结果"], g["开赛价"], g["_match"]),
                     "平注回报率%": 100 * flat.mean(), "自助90%下限%": 100 * lo, "自助90%上限%": 100 * hi})
    return pd.DataFrame(rows)


# ---------- 2. 市场层面 ----------

def _pick_scan(g: pd.DataFrame):
    w = g[(g["h"] >= 0.9) & (g["h"] <= 3.6)]
    if len(w):
        return w.loc[(w["h"] - 2).abs().idxmin(), "扫描时间"]
    w = g[g["h"] > 0.1]
    return None if w.empty else w.loc[w["h"].idxmin(), "扫描时间"]


def market_rows(sig: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """每场一次扫描、所有两边有报价且价差 ≤ 4.5 分的 YES 盘口，带结果 y（0 / 1）。"""
    s = sig[sig["定价来源"].astype(str).str.startswith("模型")].copy()
    if s.empty or results.empty:
        return pd.DataFrame()
    s["t"] = pd.to_datetime(s["扫描时间"])
    s["ko"] = pd.to_datetime(s["开球"])
    s["h"] = (s["ko"] - s["t"]).dt.total_seconds() / 3600
    res = {(r.主队, r.客队): (int(r.主队进球), int(r.客队进球)) for r in results.itertuples()}
    s["score"] = [res.get((h, a)) for h, a in zip(s["主队"], s["客队"])]
    s = s[s["score"].notna()]
    sel = []
    for _, g in s.groupby(["主队", "客队"]):
        tt = _pick_scan(g)
        if tt is not None:
            sel.append(g[g["扫描时间"] == tt])
    if not sel:
        return pd.DataFrame()
    x = pd.concat(sel)
    x = x[x["方向"] == "YES"].copy()
    for c in ("PM中间价", "模型价", "买一", "卖一", "盘线"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["spread"] = x["卖一"] - x["买一"]

    def y(r):
        mk = Market(r["盘口类型"], None if pd.isna(r["盘线"]) else float(r["盘线"]), r["球队"] if isinstance(r["球队"], str) else None)
        return paper.result_from_score(mk, "YES", *r["score"])

    x["y"] = x.apply(y, axis=1)
    x["kind"] = x["盘口类型"].map(KIND)
    ok = x[x["PM中间价"].notna() & (x["spread"] <= 0.045) & x["y"].isin([0.0, 1.0]) & (x["PM中间价"] > 0.03)
           & (x["PM中间价"] < 0.97)].copy()
    ok["m"] = ok["模型价"].clip(1e-4, 1 - 1e-4)
    ok["q"] = ok["PM中间价"]
    ok["ll_m"] = -(ok["y"] * np.log(ok["m"]) + (1 - ok["y"]) * np.log(1 - ok["m"]))
    ok["ll_q"] = -(ok["y"] * np.log(ok["q"]) + (1 - ok["y"]) * np.log(1 - ok["q"]))
    ok["dll"] = ok["ll_m"] - ok["ll_q"]
    ok["dbr"] = (ok["m"] - ok["y"]) ** 2 - (ok["q"] - ok["y"]) ** 2
    ok["match"] = ok["主队"] + "-" + ok["客队"]
    ok["周"] = (ok["ko"] - pd.to_timedelta(ok["ko"].dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    return ok


def _cl(d: pd.DataFrame, col: str) -> tuple[float, float]:
    """均值和按比赛聚类的标准误（和 eval1.py 一样，不乘 G/(G−1)）。"""
    mean = d[col].mean()
    cs = (d[col] - mean).groupby(d["match"]).sum()
    return float(mean), float(np.sqrt((cs ** 2).sum()) / len(d))


def scoreboard(ok: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("全部", ok)] + [(LEAGUE_CN.get(k, k), g) for k, g in ok.groupby("联赛")] + \
        [(KIND_CN.get(k, k), g) for k, g in ok.groupby("kind")]
    for name, g in groups:
        m1, s1 = _cl(g, "dll")
        m2, s2 = _cl(g, "dbr")
        b, bse = cluster_ratio_slope(g["m"] - g["q"], g["y"] - g["q"], g["match"])
        rows.append({"分组": name, "盘口数": len(g), "比赛场数": g["match"].nunique(), "对数损失差×1000": 1000 * m1,
                     "标准误×1000": 1000 * s1, "t": m1 / s1 if s1 else np.nan, "Brier差×1000": 1000 * m2,
                     "谁对斜率b": b, "b标准误": bse})
    return pd.DataFrame(rows)


def weekly(ok: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for wk in sorted(ok["周"].unique()):
        g = ok[ok["周"] <= wk]
        m1, s1 = _cl(g, "dll")
        rows.append({"截至这周(周一)": wk, "累计比赛场数": g["match"].nunique(), "累计盘口数": len(g),
                     "对数损失差×1000": 1000 * m1, "标准误×1000": 1000 * s1})
    return pd.DataFrame(rows)


# ---------- 3. 新闻层 ----------

def _dlog(v) -> float:
    if not isinstance(v, str) or not v:
        return np.nan
    mm = re.match(r"([+-]\d+\.\d+)/([+-]\d+\.\d+)", v)
    return float(mm.group(1)) if mm else np.nan


def news_layer(sig: pd.DataFrame, ai_log: pd.DataFrame | None = None) -> pd.DataFrame:
    """每场第一次带新闻调整的扫描：调整量 s（主队进球率 Δlog，强弱模式下客队 = −s）对之后到开球前最后一次扫描
    Polymarket 强弱对数几率的变化。斜率 0 = 新闻没有信息；调整完全对、市场完全没消化时理论值约 5.4。"""
    s = sig[sig["定价来源"].astype(str).str.startswith("模型")].copy()
    s["t"] = pd.to_datetime(s["扫描时间"])
    s["h"] = (pd.to_datetime(s["开球"]) - s["t"]).dt.total_seconds() / 3600
    k = ["扫描时间", "主队", "客队"]
    hw = s[(s["盘口类型"] == "home_win") & (s["方向"] == "YES")]
    aw = s[(s["盘口类型"] == "away_win") & (s["方向"] == "YES")]
    m = hw[k + ["h", "PM中间价", "阵容调整", "开球"]].merge(aw[k + ["PM中间价"]], on=k, suffixes=("_h", "_a"))
    for c in ("PM中间价_h", "PM中间价_a"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["s"] = m["阵容调整"].map(_dlog)
    m["sup"] = np.log(m["PM中间价_h"] / (1 - m["PM中间价_h"])) - np.log(m["PM中间价_a"] / (1 - m["PM中间价_a"]))
    m = m.sort_values("扫描时间")
    last = m[m["h"] > 0.05].groupby(["主队", "客队"]).tail(1)[["主队", "客队", "sup", "h"]].rename(
        columns={"sup": "sup_close", "h": "h_close"})
    x = m.merge(last, on=["主队", "客队"])
    x = x[x["s"].notna() & x["sup"].notna() & x["sup_close"].notna() & (x["h"] > x["h_close"] + 0.2)]
    if x.empty:
        return pd.DataFrame()
    x["move"] = x["sup_close"] - x["sup"]
    x["match"] = x["主队"] + "-" + x["客队"]
    f = x.groupby("match").head(1).copy()
    off = {}
    if ai_log is not None and len(ai_log) and "official" in ai_log:
        for r in ai_log.dropna(subset=["official"]).itertuples():
            off[(r.team, str(r.kickoff)[:16])] = str(r.official).lower() == "true" or off.get((r.team, str(r.kickoff)[:16]), False)
    f["官方首发"] = [("有" if off.get((h, str(pd.Timestamp(ko))[:16])) else "没有") if (h, str(pd.Timestamp(ko))[:16]) in off
                   else "不知道（旧日志）" for h, ko in zip(f["主队"], f["开球"])]
    rows = []
    for name, g in [("全部", f)] + list(f.groupby("官方首发")):
        b, se = cluster_ratio_slope(g["s"], g["move"], g["match"]) if len(g) > 1 else (np.nan, np.nan)
        corr = float(np.corrcoef(g["s"], g["move"])[0, 1]) if len(g) > 2 and g["s"].std() > 0 else np.nan
        nz = (g["s"].abs() > 0.002) & (g["move"].abs() > 1e-9)
        rows.append({"分组": name, "比赛场数": len(g), "斜率": b, "斜率标准误": se, "相关": corr,
                     "方向一致": f"{int((np.sign(g['s']) == np.sign(g['move']))[nz].sum())}/{int(nz.sum())}",
                     "平均|调整量|": g["s"].abs().mean()})
    return pd.DataFrame(rows)


# ---------- 4. 方向敞口 ----------

def direction(kind, side) -> str:
    if kind in ("btts", "team_total", "total"):
        return "进球多" if side == "YES" else "进球少"
    return "强弱"


def exposure(led: pd.DataFrame) -> pd.DataFrame:
    d = led.copy()
    if d.empty:
        return pd.DataFrame()
    d["规则族"] = d["规则"].map(paper.rule_family)
    d["方向类别"] = [direction(k, s) for k, s in zip(d["盘口类型"], d["方向"])]
    d["金额"] = pd.to_numeric(d["金额"], errors="coerce")
    d = d.sort_values("记录时间", kind="stable").drop_duplicates(["规则族", "token"])
    t = d.groupby(["规则族", "方向类别"]).agg(盘口数=("token", "size"), 下单金额=("金额", "sum"),
                                         未结算=("状态", lambda x: int(x.isin(paper.OPEN).sum()))).reset_index()
    return t


# ---------- 5. 判定表 ----------

def decision(led: pd.DataFrame, family: str = DEFAULT_FAMILY) -> pd.DataFrame:
    """第五节：默认规则（规则族）累计 50 / 100 / 200 个不同盘口时检查含费收盘线价值。"""
    d = led[(led["状态"] == "已结算") & (led["规则"].map(paper.rule_family) == family)].copy()
    for c in ("单价", "开赛价"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.sort_values("记录时间", kind="stable").drop_duplicates("token")
    d["_match"] = d["主队"] + " vs " + d["客队"] + " " + pd.to_datetime(d["开球"]).dt.strftime("%m-%d")
    n = len(d)
    rows = []
    for cp in CHECKPOINTS:
        if n < cp:
            rows.append({"检查点(不同盘口)": cp, "现在": n, "含费收盘线价值(点)": np.nan, "95%区间": "", "结论": "未到"})
            continue
        g = d.head(cp)
        m, se, _ = paper.cluster_mean_se(g["开赛价"] - g["单价"], g["_match"])
        lo, hi = 100 * (m - 1.96 * se), 100 * (m + 1.96 * se)
        if cp == 100 and hi < 0:
            verdict = "停：含费收盘线价值的 95% 区间上界小于 0"
        elif cp == 200 and lo > 0:
            verdict = "可以考虑小额实盘（还要看市场层面对数损失不比 Polymarket 差）"
        else:
            verdict = "继续观察"
        rows.append({"检查点(不同盘口)": cp, "现在": n, "含费收盘线价值(点)": 100 * m, "95%区间": f"{lo:+.2f} 到 {hi:+.2f}",
                     "结论": verdict})
    return pd.DataFrame(rows)


# ---------- 报告 ----------

def load_signals(path: str | Path) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, usecols=[c for c in SIGNAL_COLS if c in head], dtype={"token": str}, low_memory=False)


def run(ledger: str | Path, log: str | Path, out_dir: str | Path, results_cache: str | Path = RESULTS,
        ai_dir: str | Path = "logs", fetch=True, closed=None, now=None) -> Path:
    from ..backtest.real import _md

    led = paper.load(ledger)
    sig = load_signals(log) if Path(log).exists() else pd.DataFrame(columns=SIGNAL_COLS)
    canon = set(sig["主队"]) | set(sig["客队"])
    start = pd.to_datetime(sig["开球"]).min() if len(sig) else pd.Timestamp.now()
    results = (fetch_results(canon, start - pd.Timedelta(days=1), cache=results_cache, closed=closed) if fetch
               else (pd.read_csv(results_cache) if Path(results_cache).exists() else pd.DataFrame()))
    ai = None
    frames = [pd.read_csv(Path(ai_dir) / n) for n in ("ai_assessments.csv", "ai_assessments_v2.csv") if (Path(ai_dir) / n).exists()]
    if frames:
        ai = pd.concat(frames, ignore_index=True)
    now = pd.Timestamp.now(tz="Asia/Shanghai") if now is None else pd.Timestamp(now)
    lines = ["# 模拟交易评估（paper-eval）", "",
             f"生成时间：{now:%Y-%m-%d %H:%M}（北京时间）。只读账本 `{ledger}`、信号日志 `{log}`、AI 量化日志；"
             f"赛果来自 Polymarket 已结束赛事（缓存 `{results_cache}`，{len(results)} 场）。",
             "所有标准误按比赛聚类；同一规则族（去掉“·首发后”“·不限时段”这类时段后缀）内同一盘口只算一次；规则之间不加总。", ""]
    bl = bet_level(led)
    lines += ["## 1. 下注层面（按规则族去重）", "",
              "含费收盘线价值 = 开赛价 − 单价（吃单含手续费）；这是主指标（每注标准差约 1.4 点，几十个盘口就能看出 0.5 点的差别）。"
              "运气 z = (实际赢 − 按开赛价应赢) / 聚类标准误。自助区间是按比赛整场重抽样的平注回报率 90% 区间。", "",
              _md(_fmt(bl, {"含费收盘线价值(点)": 2, "标准误(点)": 2, "运气z": 2})) if len(bl) else "还没有已结算的成交。", ""]
    ok = market_rows(sig, results)
    if len(ok):
        sb = scoreboard(ok)
        lines += ["## 2. 市场层面：模型对比 Polymarket 中间价", "",
                  "每场取开赛前 0.9–3.6 小时内离 2 小时最近的那次扫描，所有两边有报价、价差不超过 4.5 分的 YES 盘口。"
                  "对数损失差 = 模型 − Polymarket（正数 = 模型更差）。谁对斜率 b：把 (结果 − 中间价) 对 (模型 − 中间价) 过原点回归，"
                  "0 = 分歧不含信息（市场对），1 = 模型对；b 的区间直接回答“该向市场收缩多少”。分组是探索性的。", "",
                  _md(_fmt(sb, {"t": 2, "谁对斜率b": 2, "b标准误": 2})), "",
                  "逐周累计：", "", _md(_fmt(weekly(ok))), ""]
    else:
        lines += ["## 2. 市场层面", "", "还没有能和赛果对上的扫描。", ""]
    nl = news_layer(sig, ai) if len(sig) else pd.DataFrame()
    lines += ["## 3. 新闻层", "",
              "每场第一次带新闻调整的扫描：调整量（主队进球率 Δlog）对之后到开球前最后一次扫描 Polymarket 强弱对数几率变化的斜率。"
              "0 = 新闻没有信息；调整完全正确、市场完全没消化时约 5.4。2026-12-14 之前的日志没有“官方首发”字段。", "",
              _md(_fmt(nl, {"斜率": 2, "斜率标准误": 2, "相关": 2, "平均|调整量|": 4})) if len(nl) else "样本不够。", ""]
    ex = exposure(led)
    lines += ["## 4. 方向敞口（按规则族，同一盘口只算一次）", "",
              "进球多 = 双方进球 YES、单队 / 总进球大；进球少 = 反方向；强弱 = 胜平负和让球。这几类各自是一个每天重复下注的共同因子。", "",
              _md(_fmt(ex)) if len(ex) else "账本是空的。", ""]
    lines += [f"## 5. 判定表（默认规则族“{DEFAULT_FAMILY}”，按第一次成交的不同盘口计数）", "",
              "预先定好的规则：到 100 个时含费收盘线价值 95% 区间上界小于 0 → 停；到 200 个时下界大于 0、"
              "并且市场层面模型的对数损失不比 Polymarket 差 → 可以考虑小额实盘。不在中间临时加检查点。", "",
              _md(_fmt(decision(led), {"含费收盘线价值(点)": 2})), ""]
    if (led["规则"].astype(str).str.contains("v2")).any():
        lines += [_md(_fmt(decision(led, "挑剔规则v2+新闻"), {"含费收盘线价值(点)": 2})), ""]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "eval.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


__all__ = ["run", "fetch_results", "bet_level", "market_rows", "scoreboard", "news_layer", "exposure", "decision"]
