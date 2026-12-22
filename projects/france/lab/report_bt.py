"""汇总：准确度（分赛季）、下注模拟（开盘/收盘价，分档）、分歧分布。用法：report_bt.py <前缀>"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import pandas as pd
from ligue_poly.research import model_lab as ml

pd.set_option("display.width", 220)
pre = sys.argv[1] if len(sys.argv) > 1 else "baseline"
for lg in ("F1", "F2"):
    bt = pd.read_pickle(f"{DATA}/lab_{pre}_{lg}.pkl")
    print(f"===== {lg} {pre} =====")
    rows = []
    for ss, g in bt.groupby("season"):
        a = ml.accuracy(g)
        rows.append({"season": ss, "n": a["1x2"]["n"], "1x2_model": a["1x2"]["model"], "1x2_open": a["1x2"]["open"],
                     "1x2_close": a["1x2"]["close"], "ou_n": a["ou25"]["n"], "ou_model": a["ou25"]["model"],
                     "ou_close": a["ou25"]["close"]})
    a = ml.accuracy(bt)
    rows.append({"season": "all", "n": a["1x2"]["n"], "1x2_model": a["1x2"]["model"], "1x2_open": a["1x2"]["open"],
                 "1x2_close": a["1x2"]["close"], "ou_n": a["ou25"]["n"], "ou_model": a["ou25"]["model"],
                 "ou_close": a["ou25"]["close"]})
    print(pd.DataFrame(rows).to_string(index=False))
    for at in ("open", "close"):
        r = ml.betting_report(bt[bt["season"] >= 2019], at)
        print(r[["at", "group", "min_edge", "bets", "hit_rate", "exp_hit_model", "exp_hit_market", "avg_cost", "roi",
                 "roi_ci95", "clv", "clv_pos"]].to_string(index=False))
    print("divergence |model - close|:", ml.divergence_quantiles(bt[bt["season"] >= 2019]))
