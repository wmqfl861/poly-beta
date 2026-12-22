from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import pandas as pd
from screen import screen
V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
B = dict(weights={"goals": 0.77, "sot": 0.23}, ridge=10.0, value_beta=(0.3, 0.18), values=V)
cfg = [("xi0.004", {**B, "xi": 0.004}), ("xi0.005", {**B, "xi": 0.005}), ("xi0.006", {**B, "xi": 0.006})]
rows = []
for per, (a, b) in (("dev", ("2016-08-01", "2022-07-01")), ("test", ("2022-08-01", "2026-12-08"))):
    df = screen(cfg, leagues=("F1",), start=a, end=b, refit=7)
    df["period"] = per
    rows.append(df)
print(pd.concat(rows).pivot_table(index="name", columns="period", values="ll1x2").round(5).to_string())
