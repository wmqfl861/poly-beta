"""审计 E9（WP-19）：最近一轮只有比分（football-data.co.uk 的 CSV 延迟）时统计核心会不会抖；ESPN 的射门/射正/角球能不能补。

模拟：统计核心逐周前推里，每个重拟合日 d 把 [d − 7 天, d) 内比赛的统计列置空（residual.oos_core_predictions 的
train_hook，只供研究用）。只到核心这一层（计划写明"法乙检验期前推 3 次"）：λ、μ、ρ → 比分矩阵 → 胜平负、大小 2.5。

预先写下的规程（运行前固定，见 CHANGELOG_AUDIT.md 第 4 批）：
- (a) 完整统计（= 基线核心，逐周前推的同一批重拟合日）；(b) 置空射门/射正/角球/xG（现状最坏情况：最近一轮只有比分）；
  (c) 只置空 xG、保留射门/射正/角球（ESPN 赛后数据能补的部分）；
- 检验期（2022-23 起），法乙优先（总进球子模型的进球权重只有 0.05），法甲同样报告；
- 采用规则：(b) 相对 (a) 的大小 2.5 LL 变差且区间下限 > 0 → 启用 player_data.fill_stats_from_espn；(c) 应与 (a) 无显著差别
  （区间含 0）。否则保持关闭。
- 另外核对 ESPN 赛后统计与 CSV 同一场比赛的数值是否一致（补进去的数据和训练数据同口径才有意义）。

用法：python lab/e9_csv_lag.py run | report
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import b4_common as bc
from ligue_poly.model.cards import RedCardParams
from ligue_poly.model.markets import MarketPricer, score_matrix
from ligue_poly.model.residual import oos_core_predictions

ALL_STATS = ["hs", "as_", "hst", "ast", "hc", "ac", "hxg", "axg"]
XG = ["hxg", "axg"]
LAG_DAYS = 7
TRAIN_START = pd.Timestamp("2013-08-01")  # 与正式前推同一批重拟合日（每 7 天）


def aligned_start(day: str = "2022-07-01") -> pd.Timestamp:
    d = pd.Timestamp(day)
    k = int(np.ceil((d - TRAIN_START).days / 7))
    return TRAIN_START + pd.Timedelta(days=7 * k)


def make_hook(cols):
    def hook(train: pd.DataFrame, d: pd.Timestamp) -> pd.DataFrame:
        m = (train["date"] >= d - pd.Timedelta(days=LAG_DAYS)).to_numpy()
        if not m.any():
            return train
        out = train.copy()
        cs = [c for c in cols if c in out]
        out.loc[m, cs] = np.nan
        return out
    return hook


def _one(args):
    name, cols, league = args
    cfg = bc.config()
    inp = bc.inputs(cfg)
    out = oos_core_predictions(inp["hist"], cfg["model"]["split"], inp["values"], aligned_start(), leagues=(league,),
                               red=None, train_hook=make_hook(cols))
    return name, league, out[["lam", "mu", "rho"]]


def run():
    from concurrent.futures import ProcessPoolExecutor

    tasks = [(n, c, lg) for n, c in (("b", ALL_STATS), ("c", XG)) for lg in ("F2", "F1")]
    res = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for name, lg, df in ex.map(_one, tasks):
            res.setdefault(name, []).append(df)
            print(f"  {name} {lg}: {len(df)} 场", flush=True)
    for name, parts in res.items():
        pd.concat(parts).to_pickle(bc.LAB_OUT / f"e9_{name}.pkl")


def core_probs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        pr = MarketPricer(score_matrix(r.lam, r.mu, r.rho, 10))
        rows.append({"p_h": pr.home_win, "p_d": pr.draw, "p_a": pr.away_win, "p_o25": pr.total_over(2.5)})
    return pd.DataFrame(rows, index=df.index)


def espn_vs_csv(cfg, hist) -> dict:
    """已缓存的 ESPN 赛后统计 vs CSV 同一场比赛（射门、射正、角球）。"""
    from ligue_poly.data.espn import Espn, summary_team_stats

    import glob
    import json as _json
    from pathlib import Path

    es_dir = Path(cfg["data_dir"]) / "cache" / "espn"
    rows = []
    for f in glob.glob(str(es_dir / "fra.*_summary_event-*.json")):
        try:
            d = _json.loads(Path(f).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        d = d.get("data", d) if isinstance(d, dict) else d
        st = summary_team_stats(d)
        if not st:
            continue
        rows.append({"league": "F1" if "fra.1_" in f else "F2", **st})
    if not rows:
        return {"n": 0}
    es = pd.DataFrame(rows)
    es["date"] = pd.to_datetime(es["date"]).dt.tz_convert("Europe/Paris").dt.tz_localize(None).dt.normalize()
    h = hist[["league", "date", "home", "away", "hs", "as_", "hst", "ast", "hc", "ac"]].dropna()
    m = es.merge(h, on=["league", "date", "home", "away"], suffixes=("_espn", ""))
    out = {"n": int(len(m))}
    for c in ("hs", "as_", "hst", "ast", "hc", "ac"):
        a, b = m[f"{c}_espn"].astype(float), m[c].astype(float)
        out[c] = {"mean_espn": round(float(a.mean()), 3), "mean_csv": round(float(b.mean()), 3),
                  "exact_share": round(float((a == b).mean()), 3), "mean_abs_diff": round(float((a - b).abs().mean()), 3),
                  "corr": round(float(np.corrcoef(a, b)[0, 1]), 3)}
    return out


def report(cfg):
    inp = bc.inputs(cfg)
    hist = inp["hist"]
    base = bc.load_table(bc.BASE_TAG)
    start = aligned_start()
    a = base[pd.to_datetime(base["date"]) >= start][["league", "season", "date", "home", "away", "hg", "ag",
                                                      "lam_core", "mu_core", "rho"]]
    a = a.rename(columns={"lam_core": "lam", "mu_core": "mu"})
    pa = core_probs(a)
    out = {"start": str(start.date())}
    for name in ("b", "c"):
        v = pd.read_pickle(bc.LAB_OUT / f"e9_{name}.pkl")
        v = v.loc[v.index.intersection(a.index)]
        pv = core_probs(v)
        idx = pv.index
        t_a = a.loc[idx].join(pa.loc[idx])
        t_v = a.loc[idx, ["league", "season", "date", "home", "away", "hg", "ag"]].join(pv)
        res = bc.paired(t_v, t_a, hist)
        rows = [r for r in res["rows"] if r["segment"] == "all" and r["period"] in ("test", "val", "recent")]
        moved = (pv.loc[idx, "p_o25"] - pa.loc[idx, "p_o25"]).abs()
        out[name] = {"rows": rows, "moved_o25_mean_pp": round(100 * float(moved.mean()), 3),
                     "moved_o25_max_pp": round(100 * float(moved.max()), 3)}
        print(f"\n===== ({name}) − (a)：核心层，{start.date()} 起（负 = 更好）；大 2.5 概率逐场变化 均值 "
              f"{out[name]['moved_o25_mean_pp']}pp、最大 {out[name]['moved_o25_max_pp']}pp")
        print(pd.DataFrame(rows).to_string(index=False))
    get = lambda n, lg: next(r for r in out[n]["rows"] if r["league"] == lg and r["period"] == "test")  # noqa: E731
    verdict = {}
    for lg in ("F2", "F1"):
        b, c = get("b", lg), get("c", lg)
        verdict[lg] = {"b_worse_sig": bool(b["dou"] > 0 and b["dou_ci"][0] > 0),
                       "c_no_sig_diff": bool(c["dou_ci"][0] <= 0 <= c["dou_ci"][1]),
                       "b_dou": b["dou"], "b_dou_ci": b["dou_ci"], "c_dou": c["dou"], "c_dou_ci": c["dou_ci"]}
        verdict[lg]["enable_fill"] = verdict[lg]["b_worse_sig"] and verdict[lg]["c_no_sig_diff"]
    out["verdict"] = verdict
    print(f"\n判定（检验期）：{verdict}")
    out["espn_vs_csv"] = espn_vs_csv(cfg, hist)
    print(f"ESPN 赛后统计 vs CSV（同一场）：{out['espn_vs_csv']}")
    (bc.LAB_OUT / "e9_results.json").write_text(json.dumps(bc.harness.clean_json(out), ensure_ascii=False, indent=1),
                                                encoding="utf-8")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "report"
    if step == "run":
        run()
    else:
        report(bc.config())
