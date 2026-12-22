"""第二轮改模型：用特征 + 梯度提升（泊松损失）直接预测每队进球数。

特征都只用赛前信息：
- 两队近期状态（指数加权，半衰期 5 场和 15 场）：进球、失球、射门、射正、角球、射门代理 xG、积分
- Elo 强弱差（按比赛结果，含主场）、DC 模型的预期进球（滚动拟合）
- 休息天数、是否升班马、上赛季场均积分、赛季进度、联赛
训练按赛季滚动扩展：预测某赛季时只用之前赛季的数据训练。
输出 reports/eval_pred_{联赛}_ml.csv（与 eval_rules.py 的格式一致，可直接给 pm_eval.py 用）。
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from blpoly.data.football_data_uk import load_history  # noqa: E402
from blpoly.data.xg import add_xg  # noqa: E402
from experiments import bets, elo_table, scores  # noqa: E402

REP = Path("reports")
HL = {"s": 5, "l": 15}
STATS = ["gf", "ga", "sf", "sa", "tf", "ta", "cf", "ca", "xf", "xa", "pts"]


def season_of(d):
    return d.year if d.month >= 7 else d.year - 1


def team_features(h: pd.DataFrame) -> pd.DataFrame:
    """逐场按时间顺序：先记录两队赛前特征，再用这场的数据更新。"""
    h = h.sort_values("date").reset_index(drop=True)
    h["season"] = h["date"].map(season_of)
    teams_by_season = {s: set(g["home"]) | set(g["away"]) for s, g in h.groupby("season")}
    # 上赛季场均积分
    ppg = {}
    for s, g in h.groupby("season"):
        pts = {}
        for r in g.itertuples(index=False):
            ph = 3 if r.hg > r.ag else 1 if r.hg == r.ag else 0
            pa = 3 if r.ag > r.hg else 1 if r.hg == r.ag else 0
            pts.setdefault(r.home, []).append(ph)
            pts.setdefault(r.away, []).append(pa)
        for t, v in pts.items():
            ppg[(s, t)] = float(np.mean(v))
    alpha = {k: 1 - 0.5 ** (1 / v) for k, v in HL.items()}
    state: dict[str, dict] = {}
    last_date: dict[str, pd.Timestamp] = {}
    md_count: dict[tuple, int] = {}
    out = []
    for r in h.itertuples(index=False):
        rec = {"date": r.date, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag, "season": r.season}
        for side, t in (("h", r.home), ("a", r.away)):
            st = state.get(t, {})
            for k in HL:
                for s_ in STATS:
                    rec[f"{side}_{s_}_{k}"] = st.get(f"{s_}_{k}", np.nan)
            rec[f"{side}_n"] = st.get("n", 0)
            rec[f"{side}_rest"] = (r.date - last_date[t]).days if t in last_date else np.nan
            prev = teams_by_season.get(r.season - 1, set())
            rec[f"{side}_promoted"] = float(bool(prev) and t not in prev)
            rec[f"{side}_prev_ppg"] = ppg.get((r.season - 1, t), np.nan)
            md_count[(r.season, t)] = md_count.get((r.season, t), 0) + 1
            rec[f"{side}_md"] = md_count[(r.season, t)]
        out.append(rec)
        # 更新
        vals = {
            r.home: {"gf": r.hg, "ga": r.ag, "sf": r.hs, "sa": r.as_, "tf": r.hst, "ta": r.ast, "cf": r.hc, "ca": r.ac,
                     "xf": r.hxg, "xa": r.axg, "pts": 3 if r.hg > r.ag else 1 if r.hg == r.ag else 0},
            r.away: {"gf": r.ag, "ga": r.hg, "sf": r.as_, "sa": r.hs, "tf": r.ast, "ta": r.hst, "cf": r.ac, "ca": r.hc,
                     "xf": r.axg, "xa": r.hxg, "pts": 3 if r.ag > r.hg else 1 if r.hg == r.ag else 0},
        }
        for t, v in vals.items():
            st = state.setdefault(t, {"n": 0})
            for s_, x in v.items():
                if x is None or (isinstance(x, float) and np.isnan(x)):
                    continue
                for k, a in alpha.items():
                    key = f"{s_}_{k}"
                    st[key] = float(x) if key not in st else st[key] + a * (float(x) - st[key])
            st["n"] += 1
            last_date[t] = r.date
    return pd.DataFrame(out)


def stack(F: pd.DataFrame) -> pd.DataFrame:
    """每场拆成两行：主队进攻（目标=主队进球）、客队进攻（目标=客队进球）。"""
    rows = []
    for att, dfn, home_flag in (("h", "a", 1), ("a", "h", 0)):
        d = pd.DataFrame({"date": F["date"], "home": F["home"], "away": F["away"], "season": F["season"], "is_home": home_flag,
                          "y": F["hg"] if att == "h" else F["ag"]})
        for k in HL:
            for s_ in STATS:
                d[f"att_{s_}_{k}"] = F[f"{att}_{s_}_{k}"]
                d[f"def_{s_}_{k}"] = F[f"{dfn}_{s_}_{k}"]
        for c in ("n", "rest", "promoted", "prev_ppg", "md"):
            d[f"att_{c}"] = F[f"{att}_{c}"]
            d[f"def_{c}"] = F[f"{dfn}_{c}"]
        d["elo"] = F["elo_d"] if att == "h" else -F["elo_d"]
        d["dc_lam"] = F["lam_h"] if att == "h" else F["lam_a"]
        d["dc_lam_opp"] = F["lam_a"] if att == "h" else F["lam_h"]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def fit_predict(S: pd.DataFrame, test_season: int, params: dict, use_dc: bool = True) -> pd.Series:
    feats = [c for c in S.columns if c not in ("date", "home", "away", "season", "y")]
    if not use_dc:
        feats = [c for c in feats if not c.startswith("dc_")]
    tr = S[(S["season"] < test_season) & S["y"].notna()]
    te = S[S["season"] == test_season]
    m = HistGradientBoostingRegressor(loss="poisson", random_state=0, **params)
    m.fit(tr[feats], tr["y"])
    return pd.Series(m.predict(te[feats]), index=te.index)


def run(lg: str, hist: pd.DataFrame, params: dict, test_seasons=(2024, 2025, 2026), use_dc=True, tag="_ml") -> pd.DataFrame:
    H = hist[hist["league"] == lg].copy()
    F = team_features(H)
    E = elo_table(H[["date", "home", "away", "hg", "ag"]], k=20, hfa=60)
    F = F.merge(E, on=["date", "home", "away"], how="left")
    dc = pd.read_csv(REP / f"dc_full_{lg}.csv", parse_dates=["date"])[["date", "home", "away", "lam_h", "lam_a", "rho"]]
    F = F.merge(dc, on=["date", "home", "away"], how="left")
    F = F[F["date"] >= "2008-08-01"].reset_index(drop=True)
    S = stack(F)
    S["pred"] = np.nan
    for s in test_seasons:
        S.loc[S["season"] == s, "pred"] = fit_predict(S, s, params, use_dc)
    P = S[S["pred"].notna()]
    ph = P[P["is_home"] == 1].set_index(["date", "home", "away"])["pred"].rename("ml_h")
    pa = P[P["is_home"] == 0].set_index(["date", "home", "away"])["pred"].rename("ml_a")
    out = pd.concat([ph, pa], axis=1).reset_index()
    base = pd.read_csv(REP / f"eval_pred_{lg}.csv", parse_dates=["date"])
    m = base.merge(out, on=["date", "home", "away"], how="inner")
    m = m.rename(columns={"lam_h": "dc_lam_h", "lam_a": "dc_lam_a"})
    m["lam_h"], m["lam_a"] = m["ml_h"], m["ml_a"]
    m.to_csv(REP / f"eval_pred_{lg}{tag}.csv", index=False, float_format="%.5f")
    return m


def evaluate(lg: str, m: pd.DataFrame, label: str) -> None:
    from experiments import apply

    d = m.dropna(subset=["pre_h", "pre_over25"]).reset_index(drop=True)
    P_ml = apply(d)
    mk = pd.DataFrame({"h": d.pre_h, "d": d.pre_d, "a": d.pre_a, "o": d.pre_over25})
    dc = apply(d.assign(lam_h=d.dc_lam_h, lam_a=d.dc_lam_a))
    ens = apply(d.assign(lam_h=np.sqrt(d.dc_lam_h * d.lam_h), lam_a=np.sqrt(d.dc_lam_a * d.lam_a)))
    for name, P in (("赛前赔率", mk), ("DC", dc), (label, P_ml), ("DC×ML 几何平均", ens)):
        sc = scores(d, P)
        bt = bets(d, P) if name != "赛前赔率" else None
        line = f"  {name:16s} RPS {sc['rps']:.4f} LL {sc['ll1x2']:.4f} 大小 {sc['llou']:.4f}"
        if bt and bt.get("n"):
            line += f" | 下注 {bt['n']} 命中 {bt['hit']:.1%} 收益 {bt['roi']:+.1%} CLV {bt['clv']:+.1%}（胜平负 {bt['clv_1x2']:+.1%}，大小 {bt['clv_ou']:+.1%}）"
        print(line)


def main():
    hist = load_history(("D1", "D2"), list(range(2005, 2027)), Path("data/raw"), refresh_current=False)
    hist = add_xg(hist, shots_proxy=True, coefs=(0.25, 0.05))
    for c in ("hs", "as_", "hst", "ast", "hc", "ac"):
        if c not in hist.columns:
            hist[c] = np.nan
    grid = [dict(learning_rate=0.03, max_iter=400, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0),
            dict(learning_rate=0.05, max_iter=250, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=3.0)]
    which = sys.argv[1] if len(sys.argv) > 1 else "select"
    for lg in ("BL1", "BL2"):
        if which == "select":  # 在 2023/24 上选超参（用 ≤2022/23 训练），不看测试期
            H = hist[hist["league"] == lg]
            F = team_features(H).merge(elo_table(H[["date", "home", "away", "hg", "ag"]], k=20, hfa=60), on=["date", "home", "away"], how="left")
            dc = pd.read_csv(REP / f"dc_full_{lg}.csv", parse_dates=["date"])[["date", "home", "away", "lam_h", "lam_a", "rho"]]
            F = F.merge(dc, on=["date", "home", "away"], how="left")
            F = F[F["date"] >= "2008-08-01"].reset_index(drop=True)
            S = stack(F)
            for i, p in enumerate(grid):
                for use_dc in (True, False):
                    pred = fit_predict(S, 2023, p, use_dc)
                    y = S.loc[pred.index, "y"]
                    dev = 2 * np.mean(np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / pred), 0) - (y - pred))
                    dcl = S.loc[pred.index, "dc_lam"]
                    dev_dc = 2 * np.mean(np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / dcl), 0) - (y - dcl))
                    print(f"{lg} 参数{i} 用DC特征={use_dc}: 2023/24 泊松偏差 ML {dev:.4f} vs DC {dev_dc:.4f}", flush=True)
        else:
            i = int(which)
            m = run(lg, hist, grid[i], use_dc=True, tag="_ml")
            print(f"\n=== {lg} 测试期 {m['date'].min().date()}→{m['date'].max().date()}：{len(m)} 场（参数{i}）")
            evaluate(lg, m, "ML")


if __name__ == "__main__":
    main()
