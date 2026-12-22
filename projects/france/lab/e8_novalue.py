"""审计 E8（WP-19）：没有身价的球队的先验（模拟 2026-27 的 Le Mans、Troyes）。只动法甲统计核心的先验，修正层特征不变。

模拟：回测里把每个赛季法甲升班马（上赛季不在法甲）在该赛季（7 月 ~ 次年 6 月）的月度身价删掉（只给统计核心用，
harness.full_table(core_values=...)），其余球队的身价与相对 log 身价的去均值方式都和线上一样。

预先写下的规程（运行前固定，见 CHANGELOG_AUDIT.md 第 4 批）：
- 变体：(a) novalue = 现状（升班马退回通用先验、岭惩罚 10）；(b) 这些球队单独用岭惩罚 novalue_ridge ∈ {2.5, 5}；
  (c) E1 的跨联赛先验 carry_beta ∈ {0.3, 0.5, 0.7}（法甲两个子模型）；
- 比较对象 = (a)；只看含这些球队的法甲比赛（升班马的第一个法甲赛季）；
- 在开发期上选出最好的一个变体；采用规则：开发期胜平负配对 ΔLL ≤ −0.003 且区间上限 < 0，验证期方向一致（Δ ≤ 0）；
- 另报"只有升班马没有身价"本身的代价：(a) − 基线（有身价）。

用法：python lab/e8_novalue.py run [变体…] | report
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import b4_common as bc

VARIANTS = {"e8_a": {}, "e8_b25": {"novalue_ridge": 2.5}, "e8_b50": {"novalue_ridge": 5.0},
            "e8_c03": {"carry_beta": 0.3}, "e8_c05": {"carry_beta": 0.5}, "e8_c07": {"carry_beta": 0.7}}


def values_without_promoted(values: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    promo = bc.promoted_teams(hist, "F1")
    drop = np.zeros(len(values), bool)
    d = pd.to_datetime(values["date"])
    season = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)
    for ss, teams in promo.items():
        drop |= (season == ss) & values["team"].isin(teams).to_numpy()
    return values[~drop].copy()


def run(cfg, inp, names):
    vmod = values_without_promoted(inp["values"], inp["hist"])
    print(f"身价表：{len(inp['values'])} → {len(vmod)} 行（删掉升班马在其升级赛季的估值）")
    for name in names:
        o = VARIANTS[name]
        c = bc.variant(cfg, F1_sup=o, F1_tot=o) if o else cfg
        bc.run_variant(c, inp, name, core_values=vmod)


def promoted_mask(hist):
    promo = bc.promoted_teams(hist, "F1")

    def f(t):
        return np.array([r.league == "F1" and (r.home in promo.get(int(r.season), ()) or r.away in promo.get(int(r.season), ()))
                         for r in t[["league", "season", "home", "away"]].itertuples(index=False)])
    return f


def report(cfg, inp):
    hist = inp["hist"]
    seg = {"promoted": promoted_mask(hist)}
    base = bc.load_table(bc.BASE_TAG)
    a = bc.load_table("e8_a")
    out = {}

    def rows_of(res, lg="F1", s="promoted"):
        return {r["period"]: r for r in res["rows"] if r["league"] == lg and r["segment"] == s}

    cost = bc.paired(a, base, hist, segments=seg)
    out["cost_novalue"] = rows_of(cost)
    print("===== 代价：(a) 升班马没有身价 − 基线（有身价），法甲含升班马的比赛")
    print(pd.DataFrame(rows_of(cost).values()).to_string(index=False))
    dev = {}
    for name in VARIANTS:
        if name == "e8_a":
            continue
        try:
            t = bc.load_table(name)
        except FileNotFoundError:
            continue
        res = bc.paired(t, a, hist, segments=seg)
        out[name] = {"rows": rows_of(res), "all_f1": rows_of(res, s="all")}
        dev[name] = out[name]["rows"]["dev"]["d1x2"]
        print(f"\n===== {name} {VARIANTS[name]} − (a)：法甲含升班马的比赛（以及法甲全部比赛）")
        print(pd.DataFrame(out[name]["rows"].values()).to_string(index=False))
        print(pd.DataFrame(out[name]["all_f1"].values()).to_string(index=False))
    best = min(dev, key=dev.get)
    r = out[best]["rows"]
    ok = r["dev"]["d1x2"] <= -0.003 and r["dev"]["d1x2_ci"][1] < 0 and r["val"]["d1x2"] <= 0
    out["selection"] = {"dev_by_variant": dev, "chosen": best, "dev": r["dev"]["d1x2"], "dev_ci": r["dev"]["d1x2_ci"],
                        "val": r["val"]["d1x2"], "val_ci": r["val"]["d1x2_ci"], "pass": bool(ok)}
    print(f"\n开发期按变体 {dev} → 选 {best}；判定 {out['selection']}")
    (bc.LAB_OUT / "e8_results.json").write_text(json.dumps(bc.harness.clean_json(out), ensure_ascii=False, indent=1),
                                                encoding="utf-8")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "report"
    cfg = bc.config()
    inp = bc.inputs(cfg)
    if step == "run":
        run(cfg, inp, sys.argv[2:] or list(VARIANTS))
    else:
        report(cfg, inp)
