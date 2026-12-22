"""欧战赛程进模型的回测（德甲）：同一套滚动做法，输出 reports/eval_pred_{联赛}{tag}.csv。

    python scripts/europe_build.py && python scripts/europe_bt.py && python scripts/pm_eval.py --pred-tag _geu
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
from blpoly.model.goal_glm import FeatureBuilder, GoalGLM, season_of, stack

REP = ROOT / "reports"
TEST = (2024, 2025, 2026)

hist = load_history(("D1", "D2"), list(range(2005, 2027)), ROOT / "data/raw", refresh_current=False)
hist = add_xg(hist, use_understat=False, shots_proxy=True, coefs=(0.25, 0.05))
hist = hist[hist["date"] <= "2026-12-06"].copy()
hist["season_k"] = hist["date"].map(season_of)
league_teams = {(lg, s): set(g["home"]) | set(g["away"]) for (lg, s), g in hist.groupby(["league", "season_k"])}
cups = pokal.team_dates(pokal.load(range(2007, 2027), ROOT / "data/raw/pokal"), league_teams)
E = pd.read_csv(ROOT / "data/raw/europe_games.csv", parse_dates=["date"])
dc = pd.read_csv(REP / "dc_full_BL1.csv", parse_dates=["date"])[["date", "home", "away", "lam_h", "lam_a", "rho"]]

H = hist[hist["league"] == "BL1"]
VARIANTS = {"base": dict(), "eu": dict(europe=E), "eu_cup": dict(europe=E, cups=cups)}
TAGS = {"base": "_ebase", "eu": "_geu", "eu_cup": "_geucup"}
for v, kw in VARIANTS.items():
    F = FeatureBuilder(**kw).process(H)
    F = F.merge(dc, on=["date", "home", "away"], how="left")
    F = F[(F["date"] >= "2009-08-01") & F["lam_h"].notna()].reset_index(drop=True)
    S = stack(F)
    S["pred"] = np.nan
    for s in TEST:
        tr, te = (S["season"] < s).to_numpy(), (S["season"] == s).to_numpy()
        S.loc[te, "pred"] = GoalGLM(alpha=0.1).fit(S[tr]).predict(S[te])
    n = len(F)
    F["ml_h"], F["ml_a"] = S["pred"].to_numpy()[:n], S["pred"].to_numpy()[n:]
    R = F[F["season"].isin(TEST)][["date", "home", "away", "ml_h", "ml_a"]]
    base = pd.read_csv(REP / "eval_pred_BL1.csv", parse_dates=["date"])
    m = base.merge(R, on=["date", "home", "away"], how="inner").rename(columns={"lam_h": "dc_lam_h", "lam_a": "dc_lam_a"})
    m["lam_h"], m["lam_a"] = m["ml_h"], m["ml_a"]
    m.to_csv(REP / f"eval_pred_BL1{TAGS[v]}.csv", index=False, float_format="%.5f")
    if "h_eu_recent" in F:
        t = F[F["season"] >= 2012]
        print(v, "欧战特征：刚踢完", int(t[["h_eu_recent", "a_eu_recent"]].sum().sum()), "次，马上要踢", int(t[["h_eu_next", "a_eu_next"]].sum().sum()), "次")
    print(v, len(m), "场")
# BL2 不受影响：把原特征模型的德乙文件照抄一份，pm_eval 需要两个联赛都在
for tag in ("_geu", "_geucup", "_ebase"):
    pd.read_csv(REP / "eval_pred_BL2_glm.csv").to_csv(REP / f"eval_pred_BL2{tag}.csv", index=False)
a = pd.read_csv(REP / "eval_pred_BL1_glm.csv", parse_dates=["date"])
b = pd.read_csv(REP / "eval_pred_BL1_ebase.csv", parse_dates=["date"])
mm = a.merge(b, on=["date", "home", "away"], suffixes=("_o", "_n"))
print("base 核对：最大 |Δλ| =", float(np.max(np.abs(mm["lam_h_o"] - mm["lam_h_n"]))))
