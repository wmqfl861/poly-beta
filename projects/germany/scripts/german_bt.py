"""德国联赛专门改进的回测：①德甲德乙一起建模（升降级球队实力跨联赛换算）②德国杯赛程进模型。

和之前的特征模型完全同一套做法：每个测试赛季（2024/25、2025/26、2026/27 至 12-06）只用之前赛季训练，
训练从 2009-08-01 开始，泊松 GLM α=0.1，DC 滚动预测作为特征。输出 reports/eval_pred_{联赛}{tag}.csv，
格式和 eval_pred_{联赛}_glm.csv 一样，可以直接交给 scripts/pm_eval.py。

    python scripts/german_bt.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from blpoly.data import pokal
from blpoly.data.football_data_uk import load_history
from blpoly.data.xg import add_xg
from blpoly.model.goal_glm import FeatureBuilder, GoalGLM, JointFeatureBuilder, season_of, stack

REP = ROOT / "reports"
TEST = (2024, 2025, 2026)

hist = load_history(("D1", "D2"), list(range(2005, 2027)), ROOT / "data/raw", refresh_current=False)
hist = add_xg(hist, use_understat=False, shots_proxy=True, coefs=(0.25, 0.05))
hist = hist[hist["date"] <= "2026-12-06"].copy()
hist["season_k"] = hist["date"].map(season_of)
league_teams = {(lg, s): set(g["home"]) | set(g["away"]) for (lg, s), g in hist.groupby(["league", "season_k"])}

P = pokal.load(range(2007, 2027), ROOT / "data/raw/pokal")
cups = pokal.team_dates(P, league_teams)
cups = cups[cups["date"] <= "2026-12-06"]
chk = cups.groupby("season").size()
print("德国杯里对上德甲/德乙队名的出场次数（每季）：", chk.to_dict())

dc = pd.concat([pd.read_csv(REP / f"dc_full_{lg}.csv", parse_dates=["date"]).assign(league=lg)[["league", "date", "home", "away", "lam_h", "lam_a", "rho"]]
                for lg in ("BL1", "BL2")], ignore_index=True)


def features(variant: str) -> pd.DataFrame:
    if variant in ("base", "cup"):
        parts = []
        for lg in ("BL1", "BL2"):
            fb = FeatureBuilder(cups=cups if variant == "cup" else None)
            parts.append(fb.process(hist[hist["league"] == lg]).assign(league=lg))
        return pd.concat(parts, ignore_index=True)
    jb = JointFeatureBuilder(cups=cups if variant == "joint_cup" else None)
    F = jb.process(hist)
    print(f"  [{variant}] 换算系数 升级:", {k: round(v, 2) for k, v in jb.factors("up").items()},
          "| 降级:", {k: round(v, 2) for k, v in jb.factors("down").items()}, "| 样本", {k: len(v) for k, v in jb.pool.items()})
    return F


def walk(F: pd.DataFrame) -> pd.DataFrame:
    F = F.merge(dc, on=["league", "date", "home", "away"], how="left")
    F = F[(F["date"] >= "2009-08-01") & F["lam_h"].notna()].reset_index(drop=True)
    out = []
    for lg in ("BL1", "BL2"):
        G = F[F["league"] == lg].reset_index(drop=True)
        S = stack(G)
        for s in TEST:
            tr, te = (S["season"] < s).to_numpy(), (S["season"] == s).to_numpy()
            if not te.any():
                continue
            m = GoalGLM(alpha=0.1).fit(S[tr])
            S.loc[te, "pred"] = m.predict(S[te])
        n = len(G)
        G["ml_h"], G["ml_a"] = S["pred"].to_numpy()[:n], S["pred"].to_numpy()[n:]
        out.append(G[G["season"].isin(TEST)][["league", "date", "home", "away", "ml_h", "ml_a"]])
    return pd.concat(out, ignore_index=True)


results = {}
for v in ("base", "cup", "joint", "joint_cup"):
    print("特征：", v)
    results[v] = walk(features(v))

# 写成 eval_pred 格式（基础文件里的赔率、比分列保留，lam_h / lam_a 换成新模型）
TAGS = {"base": "_gbase", "cup": "_gcup", "joint": "_gjoint", "joint_cup": "_gjointcup"}
for v, R in results.items():
    for lg in ("BL1", "BL2"):
        base = pd.read_csv(REP / f"eval_pred_{lg}.csv", parse_dates=["date"])
        m = base.merge(R[R["league"] == lg].drop(columns="league"), on=["date", "home", "away"], how="inner")
        m = m.rename(columns={"lam_h": "dc_lam_h", "lam_a": "dc_lam_a"})
        m["lam_h"], m["lam_a"] = m["ml_h"], m["ml_a"]
        m.to_csv(REP / f"eval_pred_{lg}{TAGS[v]}.csv", index=False, float_format="%.5f")
        print(v, lg, len(m), "场")

# 核对：base 应该和之前的 eval_pred_*_glm.csv 一样
for lg in ("BL1", "BL2"):
    a = pd.read_csv(REP / f"eval_pred_{lg}_glm.csv", parse_dates=["date"])
    b = pd.read_csv(REP / f"eval_pred_{lg}_gbase.csv", parse_dates=["date"])
    m = a.merge(b, on=["date", "home", "away"], suffixes=("_old", "_new"))
    print(lg, "base 与原特征模型的差：", len(m), "场，最大 |Δλ| =", float(np.max(np.abs(m["lam_h_old"] - m["lam_h_new"]))))
