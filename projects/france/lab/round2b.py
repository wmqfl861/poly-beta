from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import itertools, pandas as pd
from screen import screen
pd.set_option("display.width", 250)
rows = []
# 2a'：强弱模型细化
sup = {"F1": [({"goals": 0.7, "sot": 0.3}, 0.003, 1.5), ({"goals": 0.7, "sot": 0.3}, 0.003, 2.5),
              ({"goals": 0.6, "sot": 0.4}, 0.003, 1.0), ({"goals": 0.8, "sot": 0.2}, 0.003, 1.0),
              ({"goals": 0.7, "sot": 0.3}, 0.004, 1.5)],
       "F2": [({"goals": 0.5, "sot": 0.5}, 0.002, 2.5), ({"goals": 0.5, "sot": 0.5}, 0.002, 4.0),
              ({"goals": 0.6, "sot": 0.4}, 0.003, 2.5), ({"goals": 0.4, "sot": 0.6}, 0.003, 2.5),
              ({"goals": 0.5, "sot": 0.5}, 0.003, 3.5)]}
# 2b：总进球模型（看 ll_ou）
W = [{"goals": 0.2, "sot": 0.4, "shots": 0.2, "corners": 0.2}, {"goals": 0.1, "sot": 0.4, "shots": 0.3, "corners": 0.2}]
for lg in ("F1", "F2"):
    cfgs = [(f"sup2_{w}_xi{xi}_r{r}", {"weights": w, "xi": xi, "ridge": r}) for w, xi, r in sup[lg]]
    cfgs += [(f"tot_w{i}_xi{xi}_r{r}_lv{lv}", {"weights": w, "xi": xi, "ridge": r, "level_half_life": lv})
             for (i, w), xi, r, lv in itertools.product(enumerate(W), [0.002, 0.004, 0.008], [1.0, 3.0], [None, 180])]
    rows.append(screen(cfgs, leagues=(lg,), out=f"{DATA}/lab_screen.csv"))
df = pd.concat(rows)
print(df[df.name.str.startswith("sup2")].drop(columns=["kw"]).sort_values(["league", "ll1x2"]).to_string(index=False))
print(df[df.name.str.startswith("tot")].drop(columns=["kw"]).sort_values(["league", "ll_ou"]).to_string(index=False))
