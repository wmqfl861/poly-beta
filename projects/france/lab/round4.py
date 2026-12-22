from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import itertools, pandas as pd
from screen import screen as run_screen
pd.set_option("display.width", 250)
V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
PED = pd.read_pickle(f"{DATA}/pedigree_monthly.pkl")
TOT1 = {"weights": {"goals": 0.2, "sot": 0.4, "shots": 0.2, "corners": 0.2}, "xi": 0.004, "level_half_life": 180}
c1 = [(f"totV_b{b}_r{r}", {**TOT1, "ridge": r, "value_beta": (b, b * 0.6), "values": V})
      for b, r in itertools.product([0.3, 0.45], [10.0, 20.0])]
SUP2 = {"weights": {"goals": 0.6, "sot": 0.4}, "xi": 0.003}
TOT2 = {"weights": {"goals": 0.1, "sot": 0.4, "shots": 0.3, "corners": 0.2}, "xi": 0.002, "level_half_life": 180}
c2 = [(f"supP_b{b}_r{r}", {**SUP2, "ridge": r, "value_beta": (b, b * 0.6), "values": PED})
      for b, r in itertools.product([0.03, 0.06, 0.1], [2.5, 6.0, 12.0])]
c2 += [(f"totP_b{b}_r{r}", {**TOT2, "ridge": r, "value_beta": (b, b * 0.6), "values": PED})
       for b, r in itertools.product([0.03, 0.06], [3.0, 8.0])]
df = pd.concat([run_screen(c1, leagues=("F1",), out=f"{DATA}/lab_screen.csv"),
                run_screen(c2, leagues=("F2",), out=f"{DATA}/lab_screen.csv")])
print(df.drop(columns=["kw"]).sort_values(["league", "ll1x2"]).to_string(index=False))
