"""第 4 批实验（审计 E1、E5、E8、E9）的共用工具：离线、不联网、key 全部置空，路径都相对仓库根目录。

- inputs(cfg)：离线历史（CSV + 已缓存的 ESPN 比分 + 历史 xG）、欧战/杯赛（只读缓存）、月度身价表——与
  `python -m ligue_poly evaluate --full --offline` 完全相同的输入；第一次运行后缓存在 data/eval/lab/inputs.pkl
  （按历史数据指纹校验）；
- run_variant(...)：完整链路（harness.full_table：核心逐周前推 → 修正层按赛季前推 → 风格 → 红牌 → 定价），
  结果存 data/eval/lab/<tag>.pkl；
- paired(...)：与基线逐场配对的 log loss 差（新 − 基线，负 = 更好）与 95% bootstrap 区间，按 联赛 × 分期 × 分段、
  以及逐赛季；分段 = 全部 / 含升降级新面孔的比赛 / 8–10 月（审计 E1 的度量）。
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ligue_poly.config import load_config  # noqa: E402
from ligue_poly.research import harness  # noqa: E402
from ligue_poly.research import model_lab as ml  # noqa: E402

LAB_OUT = ROOT / "data" / "eval" / "lab"
BASE_TAG = "b4base"  # 第 4 批的基线：HEAD 2ad6fe5（确定性修正层 + 第 2/3 批修复），与 wp22 逐位相同
N_BOOT = harness.N_BOOT


def config(path: str | Path | None = None) -> dict:
    """读 config.yaml（默认仓库根目录），把 data_dir 解析成绝对路径，并把所有 key 置空（实验从不联网）。"""
    cfg = load_config(Path(path) if path else ROOT / "config.yaml")
    dd = Path(cfg["data_dir"])
    cfg["data_dir"] = str(dd if dd.is_absolute() else (ROOT / dd).resolve())
    for sec, k in (("odds_api", "key"), ("llm", "api_key"), ("football_data_org", "token"), ("api_football", "key")):
        if isinstance(cfg.get(sec), dict):
            cfg[sec][k] = ""
    return cfg


def variant(cfg: dict, **split_overrides) -> dict:
    """复制配置并改 model.split：variant(cfg, F1_sup={"carry_beta": 0.5}, F2_tot={...})。"""
    c = copy.deepcopy(cfg)
    for k, v in split_overrides.items():
        lg, sub = k.split("_")
        c["model"]["split"][lg][sub] = {**c["model"]["split"][lg][sub], **v}
    return c


def inputs(cfg: dict, refresh: bool = False) -> dict:
    """离线输入（与 evaluate --full --offline 相同）。缓存按历史数据指纹校验，数据变了就重建。"""
    from ligue_poly.model.residual import monthly_values, other_events
    from ligue_poly.pipeline import Engine

    path = LAB_OUT / "inputs.pkl"
    t = time.time()
    hist = Engine(cfg).load_history(download=False)
    fp = harness.frame_fingerprint(hist, harness.HIST_COLS)
    if path.exists() and not refresh:
        d = pd.read_pickle(path)
        if d.get("fingerprint") == fp:
            d["hist"] = hist
            return d
    values = monthly_values(cfg, hist["date"].min())
    years = range(int(hist["date"].min().year), int(hist["date"].max().year) + 2)
    other = other_events(cfg, years, cache_only=True)
    d = {"fingerprint": fp, "values": values, "other": other}
    LAB_OUT.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(d, path)
    d["hist"] = hist
    print(f"输入：{len(hist)} 场历史（指纹 {fp}），{len(other)} 场欧战/杯赛，{len(values)} 行身价（{time.time() - t:.0f} 秒）")
    return d


def run_variant(cfg: dict, inp: dict, tag: str, core_values=None, jobs: int = 2, save: bool = True) -> pd.DataFrame:
    t = time.time()
    tab, meta = harness.full_table(cfg, inp["hist"], inp["other"], inp["values"], jobs=jobs, core_values=core_values,
                                   progress=lambda m: print(f"  [{tag}] {m}", flush=True))
    meta["history_fingerprint"] = inp["fingerprint"]
    if save:
        LAB_OUT.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"meta": meta, "table": tab}, LAB_OUT / f"{tag}.pkl")
    print(f"  [{tag}] 完成：{len(tab)} 场，{time.time() - t:.0f} 秒（核心缓存 {meta['core']['cache']}）", flush=True)
    return tab


def load_table(tag: str) -> pd.DataFrame:
    p = LAB_OUT / f"{tag}.pkl"
    if p.exists():
        return pd.read_pickle(p)["table"]
    return harness.load_eval({"data_dir": str(ROOT / "data")}, tag)["table"]


# ---------------------------------------------------------------- 分段
def newcomer_flags(tab: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
    """本场主队或客队上赛季不在同一联赛（升班马 / 降级队 / 从更低级别升上来的球队）。"""
    teams = {(lg, int(ss)): set(g["home"]) | set(g["away"]) for (lg, ss), g in hist.groupby(["league", "season"])}
    out = []
    for r in tab[["league", "season", "home", "away"]].itertuples(index=False):
        prev = teams.get((r.league, int(r.season) - 1))
        out.append(bool(prev) and (r.home not in prev or r.away not in prev))
    return pd.Series(out, index=tab.index)


def promoted_teams(hist: pd.DataFrame, league: str = "F1") -> dict:
    """{赛季: 本季新进入该联赛的球队}（上赛季不在该联赛）。"""
    teams = {int(ss): set(g["home"]) | set(g["away"]) for ss, g in hist[hist["league"] == league].groupby("season")}
    return {ss: t - teams[ss - 1] for ss, t in teams.items() if ss - 1 in teams}


def _ll_1x2(t: pd.DataFrame) -> np.ndarray:
    y = ml.outcome_index(t)
    P = t[["p_h", "p_d", "p_a"]].to_numpy(float)
    return ml._ll(P[np.arange(len(t)), y])


def _ll_ou(t: pd.DataFrame) -> np.ndarray:
    over = (t["hg"] + t["ag"] > 2.5).to_numpy()
    p = t["p_o25"].to_numpy(float)
    return ml._ll(np.where(over, p, 1 - p))


def aligned(new: pd.DataFrame, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a, b = harness._keyed(new), harness._keyed(base)
    common = a.index.intersection(b.index)
    a, b = a.loc[common].reset_index(), b.loc[common].reset_index()
    ok = a[["hg", "ag"]].notna().all(axis=1).to_numpy()
    return a[ok].reset_index(drop=True), b[ok].reset_index(drop=True)


def paired(new: pd.DataFrame, base: pd.DataFrame, hist: pd.DataFrame, n_boot: int = N_BOOT,
           segments: dict | None = None) -> dict:
    """逐场配对 ΔLL（新 − 基线）。返回 {"rows": [...], "seasons": [...]}。segments：额外的 {名字: 掩码函数(tab) -> bool 数组}。"""
    a, b = aligned(new, base)
    newc = newcomer_flags(a, hist).to_numpy()
    aug_oct = pd.to_datetime(a["date"]).dt.month.isin([8, 9, 10]).to_numpy()
    segs = {"all": np.ones(len(a), bool), "newcomer": newc, "aug_oct": aug_oct}
    for k, f in (segments or {}).items():
        segs[k] = np.asarray(f(a), bool)
    d1 = _ll_1x2(a) - _ll_1x2(b)
    d2 = _ll_ou(a) - _ll_ou(b)
    rows, seasons = [], []
    for lg in sorted(a["league"].unique()):
        L = (a["league"] == lg).to_numpy()
        for per in harness.PERIODS:
            P = harness.period_mask(a, per)
            for sname, S in segs.items():
                m = L & P & S
                if not m.any():
                    continue
                v1 = harness.cluster_ci(d1[m], n_boot=n_boot)
                v2 = harness.cluster_ci(d2[m], n_boot=n_boot)
                rows.append({"league": lg, "period": per, "segment": sname, "n": int(m.sum()),
                             "d1x2": round(v1[0], 5), "d1x2_ci": [round(v1[1], 5), round(v1[2], 5)],
                             "dou": round(v2[0], 5), "dou_ci": [round(v2[1], 5), round(v2[2], 5)]})
        for ss in sorted(a.loc[L, "season"].unique()):
            m = L & (a["season"] == ss).to_numpy()
            v1 = harness.cluster_ci(d1[m], n_boot=n_boot)
            seasons.append({"league": lg, "season": int(ss), "n": int(m.sum()), "d1x2": round(v1[0], 5),
                            "d1x2_ci": [round(v1[1], 5), round(v1[2], 5)], "dou": round(float(d2[m].mean()), 5)})
    return {"rows": rows, "seasons": seasons, "n": int(len(a))}


def bets_compare(new: pd.DataFrame, base: pd.DataFrame, cfg: dict, n_boot: int = N_BOOT) -> dict:
    """下注层面（检验期 2022-23 起，E0 规程）：配对的 CLV / ROI 差，Pinnacle 入场价与全部来源 × 两套成本。"""
    cmp = harness.compare_tables(new, base, cfg, n_boot=n_boot)
    return cmp["bets"]


def fmt_rows(res: dict, segments=("all", "newcomer", "aug_oct"), periods=("dev", "val", "recent", "test")) -> str:
    df = pd.DataFrame(res["rows"])
    df = df[df["segment"].isin(segments) & df["period"].isin(periods)]
    df["d1x2_ci"] = df["d1x2_ci"].map(lambda x: f"[{x[0]:+.5f},{x[1]:+.5f}]")
    df["dou_ci"] = df["dou_ci"].map(lambda x: f"[{x[0]:+.5f},{x[1]:+.5f}]")
    return df.to_string(index=False)


def fmt_bets(bets: dict) -> str:
    lines = []
    for cost, rows in bets.items():
        for scope, r in rows.items():
            lines.append(f"  {cost:18s} {scope:11s}: 基线 {r['base'].get('bets')} 注 CLV {r['base'].get('clv')} | "
                         f"新 {r['new'].get('bets')} 注 CLV {r['new'].get('clv')} | 差 CLV {r['diff_clv']:+.4f} "
                         f"[{r['diff_clv_ci'][0]:+.4f},{r['diff_clv_ci'][1]:+.4f}]，ROI {r['diff_roi']:+.4f} "
                         f"[{r['diff_roi_ci'][0]:+.4f},{r['diff_roi_ci'][1]:+.4f}]")
    return "\n".join(lines)
