from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import pandas as pd
from screen import screen
pd.set_option("display.width", 250)
V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
OLD = dict(weights={"goals": 0.167, "sot": 0.333, "shots": 0.25, "corners": 0.25}, xi=0.004, ridge=10.0,
           level_half_life=180, value_beta=(0.45, 0.27), values=V)
W_NEW = {"goals": 0.25, "sot": 0.35, "shots": 0.2, "corners": 0.2}
cfgs = [("old", OLD), ("xi0.008", {**OLD, "xi": 0.008}), ("weights", {**OLD, "weights": W_NEW}),
        ("value0.6", {**OLD, "value_beta": (0.6, 0.36)}), ("xi0.006", {**OLD, "xi": 0.006}),
        ("all_new", {**OLD, "xi": 0.008, "weights": W_NEW, "value_beta": (0.6, 0.36)})]
rows = []
for per, (a, b) in (("dev", ("2016-08-01", "2022-07-01")), ("test", ("2022-08-01", "2026-12-08"))):
    df = screen(cfgs, leagues=("F1",), start=a, end=b, refit=7)
    df["period"] = per
    rows.append(df)
d = pd.concat(rows)
print(d.pivot_table(index="name", columns="period", values="ll_ou").round(5).to_string())
