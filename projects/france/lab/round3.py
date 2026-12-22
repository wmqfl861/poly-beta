"""身价先验：法甲强弱模型（看胜平负）与总进球模型（看大小球）。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import itertools, pandas as pd
import screen
from screen import screen as run_screen
pd.set_option("display.width", 250)
V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
cfgs = []
for b, r in itertools.product([0.0, 0.1, 0.2, 0.3], [1.5, 4.0, 10.0]):
    if b == 0 and r != 1.5:
        continue
    cfgs.append((f"supV_b{b}_r{r}", {"weights": {"goals": 0.7, "sot": 0.3}, "xi": 0.004, "ridge": r,
                                       "value_beta": (b, b), "values": V}))
for b, r in itertools.product([0.15, 0.3], [4.0, 10.0]):
    cfgs.append((f"supVa_b{b}_r{r}", {"weights": {"goals": 0.7, "sot": 0.3}, "xi": 0.004, "ridge": r,
                                        "value_beta": (b, b * 0.6), "values": V}))
df = run_screen(cfgs, leagues=("F1",), out=f"{DATA}/lab_screen.csv")
print(df.drop(columns=["kw"]).sort_values("ll1x2").to_string(index=False))
