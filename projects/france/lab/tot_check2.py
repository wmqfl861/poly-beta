from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import pandas as pd
from screen import screen
V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
W_NEW = {"goals": 0.25, "sot": 0.35, "shots": 0.2, "corners": 0.2}
cfg = [("val+w_xi0.004", dict(weights=W_NEW, xi=0.004, ridge=10.0, level_half_life=180, value_beta=(0.6, 0.36), values=V)),
       ("val+w_xi0.005", dict(weights=W_NEW, xi=0.005, ridge=10.0, level_half_life=180, value_beta=(0.6, 0.36), values=V))]
rows = []
for per, (a, b) in (("dev", ("2016-08-01", "2022-07-01")), ("test", ("2022-08-01", "2026-12-08"))):
    df = screen(cfg, leagues=("F1",), start=a, end=b, refit=7)
    df["period"] = per
    rows.append(df)
print(pd.concat(rows).pivot_table(index="name", columns="period", values="ll_ou").round(5).to_string())
