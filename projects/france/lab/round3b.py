from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import itertools, pandas as pd
from screen import screen as run_screen
pd.set_option("display.width", 250)
V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
cfgs = []
for b, ratio, r in itertools.product([0.3, 0.45, 0.6], [0.6, 0.9], [10.0, 20.0, 40.0]):
    cfgs.append((f"supV_b{b}_q{ratio}_r{r}", {"weights": {"goals": 0.7, "sot": 0.3}, "xi": 0.004, "ridge": r,
                                                "value_beta": (b, b * ratio), "values": V}))
df = run_screen(cfgs, leagues=("F1",), out=f"{DATA}/lab_screen.csv")
print(df.drop(columns=["kw"]).sort_values("ll1x2").to_string(index=False))
