"""审计 E1（WP-17）第 1 步：升降级球队的跨联赛评级延续 carry_beta，完整链路回测（离线）。

预先写下的规程（运行前固定，见 CHANGELOG_AUDIT.md 第 4 批）：
- 取值 β ∈ {0.3, 0.5, 0.7}，同一个 β 用于两个子模型（强弱 sup、总进球 tot），两个联赛同一次运行（修正层两联赛联合训练）；
- β 只在开发期（2016-17 ~ 2021-22）上选：每个联赛取开发期胜平负 ΔLL 最小的 β；
- 采用规则（每个联赛分别判断）：
  1. 开发期胜平负配对 ΔLL ≤ −0.0015 且区间上限 < 0；含升降级新面孔的比赛开发期 ΔLL ≤ −0.004（E1 的附加规则）；
  2. 验证期（2022-23 ~ 2024-25）ΔLL ≤ 0，且任何单个赛季（2016 起）不比基线差超过 +0.002；
  3. 下注层面 CLV 不变差：检验期、Pinnacle 入场价的 CLV 配对差区间不全在 0 以下；
  4. 只在开发期上选参数。
- 第 2 步（两个联赛联合拟合 + 联赛水平差）只在第 1 步达标时做。

用法：python lab/e1_carry.py regress | sweep | report
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import b4_common as bc

BETAS = (0.3, 0.5, 0.7)


def tag(beta: float) -> str:
    return f"e1_carry{int(round(beta * 10)):02d}"


def cfg_beta(cfg: dict, beta: float) -> dict:
    o = {"carry_beta": beta}
    return bc.variant(cfg, F1_sup=o, F1_tot=o, F2_sup=o, F2_tot=o)


def regress(cfg, inp):
    """新代码 + β = 0 必须与基线逐位相同（同时为之后的实验建好按联赛的核心缓存）。"""
    tab = bc.run_variant(cfg, inp, "e1_carry00")
    base = bc.load_table(bc.BASE_TAG)
    same = tab.index.equals(base.index)
    worst = max(float(np.nanmax(np.abs(tab[c].to_numpy(float) - base.loc[tab.index, c].to_numpy(float))))
                for c in ("lam_core", "mu_core", "rho", "mult_home", "mult_away", "p_h", "p_o25", "p_btts"))
    print(f"回归检查：索引相同 {same}，最大逐场差 {worst:.3g}")
    return same and worst == 0.0


def sweep(cfg, inp):
    for b in BETAS:
        bc.run_variant(cfg_beta(cfg, b), inp, tag(b))


def verdict(res: dict, seasons: list, bets: dict, lg: str) -> dict:
    rows = {(r["period"], r["segment"]): r for r in res["rows"] if r["league"] == lg}
    dev, devn, val = rows[("dev", "all")], rows[("dev", "newcomer")], rows[("val", "all")]
    worst = max((s["d1x2"] for s in seasons if s["league"] == lg and s["season"] >= 2016), default=np.nan)
    pin = bets["half_spread_0.005"]["pinnacle"]
    r1 = dev["d1x2"] <= -0.0015 and dev["d1x2_ci"][1] < 0
    r1b = devn["d1x2"] <= -0.004
    r2 = val["d1x2"] <= 0 and worst <= 0.002
    r3 = not (pin["diff_clv_ci"][1] < 0)
    return {"rule1_dev": bool(r1), "rule1b_dev_newcomer": bool(r1b), "rule2_val": bool(r2), "rule3_clv": bool(r3),
            "dev": dev["d1x2"], "dev_ci": dev["d1x2_ci"], "dev_newcomer": devn["d1x2"], "val": val["d1x2"],
            "worst_season": worst, "clv_diff": pin["diff_clv"], "clv_diff_ci": pin["diff_clv_ci"],
            "pass": bool(r1 and r1b and r2 and r3)}


def report(cfg, inp):
    base = bc.load_table(bc.BASE_TAG)
    out = {}
    for b in BETAS:
        t = bc.load_table(tag(b))
        res = bc.paired(t, base, inp["hist"])
        bets = bc.bets_compare(t, base, cfg)
        out[b] = {"paired": res, "bets": bets}
        print(f"\n===== β = {b}（{tag(b)} − {bc.BASE_TAG}；负 = 更好）")
        print(bc.fmt_rows(res))
        print(bc.fmt_bets(bets))
    sel = {}
    for lg in ("F1", "F2"):
        devs = {b: next(r["d1x2"] for r in out[b]["paired"]["rows"]
                        if r["league"] == lg and r["period"] == "dev" and r["segment"] == "all") for b in BETAS}
        best = min(devs, key=devs.get)
        v = verdict(out[best]["paired"], out[best]["paired"]["seasons"], out[best]["bets"], lg)
        sel[lg] = {"dev_by_beta": devs, "chosen_beta": best, **v}
        print(f"\n{lg}：开发期 ΔLL 按 β {devs} → 选 β = {best}；判定 {v}")
        ss = pd.DataFrame([s for s in out[best]["paired"]["seasons"] if s["league"] == lg])
        print(ss.to_string(index=False))
    bc.LAB_OUT.mkdir(parents=True, exist_ok=True)
    (bc.LAB_OUT / "e1_results.json").write_text(json.dumps(bc.harness.clean_json({"selection": sel, "by_beta": {
        str(b): {"rows": out[b]["paired"]["rows"], "seasons": out[b]["paired"]["seasons"]} for b in BETAS}}),
        ensure_ascii=False, indent=1), encoding="utf-8")
    return sel


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "report"
    cfg = bc.config()
    inp = bc.inputs(cfg)
    if step == "regress":
        sys.exit(0 if regress(cfg, inp) else 1)
    elif step == "sweep":
        sweep(cfg, inp)
    else:
        report(cfg, inp)
