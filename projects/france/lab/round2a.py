from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import itertools, pandas as pd
from screen import screen
pd.set_option("display.width", 250)
rows = []
grid = {"F1": dict(weights=[{"goals": 1.0}, {"goals": 0.7, "sot": 0.3}], xi=[0.002, 0.003, 0.005], ridge=[0.3, 0.6, 1.0]),
        "F2": dict(weights=[{"goals": 0.3, "sot": 0.7}, {"goals": 0.5, "sot": 0.5}], xi=[0.003, 0.005, 0.008], ridge=[1.0, 2.5, 4.0])}
for lg, g in grid.items():
    cfgs = [(f"sup_w{i}_xi{xi}_r{r}", {"weights": w, "xi": xi, "ridge": r})
            for (i, w), xi, r in itertools.product(enumerate(g["weights"]), g["xi"], g["ridge"])]
    rows.append(screen(cfgs, leagues=(lg,), out=f"{DATA}/lab_screen.csv"))
df = pd.concat(rows)
print(df.drop(columns=["kw"]).sort_values(["league", "ll1x2"]).to_string(index=False))
