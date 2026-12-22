from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import pandas as pd
from screen import screen
pd.set_option("display.width", 250)
base = {"F1": dict(xi=0.003, ridge=1.0), "F2": dict(xi=0.005, ridge=2.5)}
W = {
    "g1": {"goals": 1.0},
    "g3s7": {"goals": 0.3, "sot": 0.7},
    "g2s5sh3": {"goals": 0.2, "sot": 0.5, "shots": 0.3},
    "g2s4sh2c2": {"goals": 0.2, "sot": 0.4, "shots": 0.2, "corners": 0.2},
    "g15s45sh25c15": {"goals": 0.15, "sot": 0.45, "shots": 0.25, "corners": 0.15},
    "g1s5sh4": {"goals": 0.1, "sot": 0.5, "shots": 0.4},
    "g25s5c25": {"goals": 0.25, "sot": 0.5, "corners": 0.25},
}
rows = []
for lg in ("F1", "F2"):
    cfgs = [(f"{k}", {**base[lg], "weights": w}) for k, w in W.items()]
    rows.append(screen(cfgs, leagues=(lg,), out=f"{DATA}/lab_screen.csv"))
df = pd.concat(rows)
print(df.drop(columns=["kw"]).sort_values(["league", "ll1x2"]).to_string(index=False))
