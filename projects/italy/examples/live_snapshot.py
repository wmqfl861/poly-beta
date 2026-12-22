"""纯市场模式扫描一份真实快照：用 Pinnacle 价格反推比分矩阵，给 Polymarket 全部全场盘口定价并比较。

运行：python examples/live_snapshot.py [快照文件]
快照里的价格是抓取那一刻的，盘口会一直变；这里演示方法，不是下注建议。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calcio_edge.data.odds_api import parse_event as parse_odds  # noqa: E402
from calcio_edge.live.scanner import ScanConfig, scan  # noqa: E402
from calcio_edge.model.market_implied import implied_rates_from_odds  # noqa: E402

pd.set_option("display.width", 200)
path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "snapshot_2026-12-07.json"
snap = json.loads(path.read_text(encoding="utf-8"))

print(snap.get("note", ""))
for ev in snap["odds_api"]["serie_a"]:
    o = parse_odds(ev)
    imp = implied_rates_from_odds(o["h2h"], o["over_under"], o["total_line"], free="rho")
    print(f"  {o['home']} vs {o['away']}：Pinnacle 1X2 {o['h2h']}，大小 {o['total_line']} {o['over_under']}"
          f" → λ={imp['lam']:.3f} μ={imp['mu']:.3f} ρ={imp['rho']:+.3f}（最大拟合误差 {imp['max_abs_err']:.4f}）")

sig = scan(None, snap["polymarket"], None, snap["odds_api"], ScanConfig(bankroll=1000), now=pd.Timestamp("2026-12-07 04:10"))
sig["中间价"] = (sig["买一"] + sig["卖一"]) / 2
sig["偏差(公允-中间)"] = sig["公允价"] - sig["中间价"]
cols = ["主队", "客队", "盘口", "方向", "公允价", "买一", "卖一", "偏差(公允-中间)", "优势", "动作", "挂单价", "建议金额"]
yes = sig[sig["方向"] == "YES"].sort_values(["主队", "盘口"])
print("\n全部盘口（YES 一侧；NO 一侧的公允价 = 1 − YES）")
print(yes[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
act = sig[sig["动作"] != "观望"]
print("\n达到门槛的机会（吃单门槛 3 个百分点，已含吃单手续费）")
print(act[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}") if not act.empty else "无")
out = Path("snapshot_signals.csv")
sig.to_csv(out, index=False)
print(f"\n完整结果：{out.resolve()}")
