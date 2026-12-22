"""修正层的 xG 特征：近 5/10 场与本赛季的 xG 得/失均值、终结能力（进球 − xG）与"运气"（失球 − 被射 xG）。
接在原有特征表 match_features.pkl 后面，存为 match_features_xg.pkl。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import numpy as np, pandas as pd
from ligue_poly.model import features as F

H = pd.read_pickle(f"{DATA}/hist_all_fair_xg.pkl")
mf = pd.read_pickle(f"{DATA}/match_features.pkl")
F.STATS = [("gf", "hg", "ag"), ("xgf", "hxg", "axg")]
log = F.team_log(H)
keep = ["mid", "team", "is_home", "league", "season", "date", "gf", "ga", "xgf", "xga", "pts"]
log = log[keep]
orig_cols = None
ff = F.form_features(log.drop(columns=["pts"]).assign(pts=log["pts"]))
fc = [c for c in ff.columns if c.startswith(("xgf_", "xga_"))]
for w in ("l5", "l10", "ssn"):
    ff[f"fin_{w}"] = ff[f"gf_{w}"] - ff[f"xgf_{w}"]
    ff[f"luck_{w}"] = ff[f"ga_{w}"] - ff[f"xga_{w}"]
fc += [c for c in ff.columns if c.startswith(("fin_", "luck_"))]
home = ff[ff["is_home"]].set_index("mid")[fc].add_prefix("h_")
away = ff[~ff["is_home"]].set_index("mid")[fc].add_prefix("a_")
x = home.join(away, how="outer")
for w in ("l5", "l10", "ssn"):
    x[f"d_xgf_{w}"] = x[f"h_xgf_{w}"] - x[f"a_xgf_{w}"]
    x[f"d_xga_{w}"] = x[f"h_xga_{w}"] - x[f"a_xga_{w}"]
out = mf.join(x, how="left")
print(out.shape, "| new cols:", len(x.columns), "| non-null share h_xgf_l10:", round(out["h_xgf_l10"].notna().mean(), 3))
out.to_pickle(f"{DATA}/match_features_xg.pkl")
