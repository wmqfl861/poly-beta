"""读取最近一次扫描：信号、与博彩参考的分歧（标注）、每场三方对照（模型 / 博彩参考 / Polymarket 中间价）。"""
import json
import sqlite3
import sys

import pandas as pd

pd.set_option("display.width", 250)
run_json = json.load(open(sys.argv[1]))
run = run_json["run_id"]
con = sqlite3.connect("data/ligue_poly.sqlite")
sig = pd.read_sql(f"select * from signals where run_id='{run}'", con)
pred = pd.read_sql(f"select match_key, kickoff, payload from predictions where run_id='{run}' and variant='full'", con)
print("run", run, "| outcomes", len(sig), "| accepted", int(((sig.accepted == 1) & (sig.stake > 0)).sum()),
      "| flagged outcomes", int(sig["flag"].fillna(0).sum()))

acc = sig[(sig.accepted == 1) & (sig.stake > 0)]
if len(acc):
    print("\n=== 通过全部筛选的信号 ===")
    print(acc[["match_key", "market", "p_model", "p_ref", "p_used", "best_bid", "best_ask", "eff_price", "ev", "stake",
               "flag"]].to_string(index=False))

liq = sig.dropna(subset=["best_bid", "best_ask"]).copy()
liq["spread"] = liq.best_ask - liq.best_bid
liq = liq[liq.spread <= 0.05]
liq["mid"] = (liq.best_bid + liq.best_ask) / 2
liq["model_vs_mid"] = liq.p_model - liq.mid
liq["ref_vs_mid"] = liq.p_ref - liq.mid
liq["model_vs_ref"] = liq.p_model - liq.p_ref
print("\nliquid outcomes", len(liq),
      "| mean |model-mid|", round(liq.model_vs_mid.abs().mean(), 4), "max", round(liq.model_vs_mid.abs().max(), 4),
      "| mean |pinnacle-mid|", round(liq.ref_vs_mid.abs().mean(), 4), "max", round(liq.ref_vs_mid.abs().max(), 4))
cols = ["match_key", "market", "p_model", "p_ref", "mid", "best_ask", "eff_price", "ev", "model_vs_ref", "flag", "reason"]
print("\n=== 模型比 Polymarket 卖价高最多的 15 个份额 ===")
liq["edge_raw"] = liq.p_model - liq.eff_price
print(liq.sort_values("edge_raw", ascending=False)[cols].head(15).to_string(index=False))
print("\n=== 与博彩参考差距过大（⚠）的份额 ===")
print(liq[liq["flag"] == 1].sort_values("model_vs_ref", key=abs, ascending=False)[cols].head(20).to_string(index=False))

for r in pred.itertuples():
    d = json.loads(r.payload)
    det = d.get("details") or {}
    ref = det.get("reference") or {}
    res = det.get("residual") or {}
    x = d["markets"]["1x2"]
    items = {i["market"]: (i["model"], i["ref"], i["diff"], i["flag"]) for i in ref.get("items") or []}
    g = ref.get("goals") or {}
    print(f"\n{r.match_key} | 模型 1x2 {x['home']:.3f}/{x['draw']:.3f}/{x['away']:.3f} | o2.5 {d['markets']['totals']['2.5']:.3f}"
          f" | λ {d['lambda']['final']} | 修正层 {res.get('mult_home')}/{res.get('mult_away')}"
          f" | 参考 {ref.get('source')} 主胜 {items.get('主胜', ('-',) * 4)[1]} 进球 {g.get('ref')}"
          f" | {'⚠ ' + ', '.join(k for k, v in items.items() if v[3]) if ref.get('flag') else ''}"
          + (' 总进球⚠' if g.get('flag') else ''))
