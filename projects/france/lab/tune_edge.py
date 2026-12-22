from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import json, pandas as pd
from screen import screen
pd.set_option("display.width", 250)
V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
best = json.load(open(f"{DATA}/tune_best.json"))
def kw(d, **mod):
    d = {**d, **mod}
    if "value_beta" in d:
        d["value_beta"] = tuple(d["value_beta"])
        d["values"] = V
    return d
f1s, f1t, f2t = best["F1_sup"], best["F1_tot"], best["F2_tot"]
c_f1 = [("F1sup_xi0.008", kw(f1s, xi=0.008)), ("F1sup_xi0.010", kw(f1s, xi=0.010)),
        ("F1tot_xi0.010", kw(f1t, xi=0.010)), ("F1tot_xi0.013", kw(f1t, xi=0.013)),
        ("F1tot_v0.8", kw(f1t, value_beta=[0.8, 0.48]))]
c_f2 = [("F2tot_r12", kw(f2t, ridge=12.0)), ("F2tot_r18", kw(f2t, ridge=18.0)), ("F2tot_xi0.0015", kw(f2t, xi=0.0015))]
df = pd.concat([screen(c_f1, leagues=("F1",)), screen(c_f2, leagues=("F2",))])
print(df[["name", "league", "ll1x2", "ll_ou", "pred_goals", "act_goals"]].to_string(index=False))
