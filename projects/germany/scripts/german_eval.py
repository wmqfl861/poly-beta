"""评估 german_bt.py 的四个版本：准确度（整体、升降级球队、杯赛前后）、按赛前赔率下注。"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from blpoly.data import pokal
from blpoly.data.football_data_uk import load_history
from blpoly.model.goal_glm import season_of
from blpoly.model.markets import MarketSpec, one_x_two, price
from blpoly.model.score_matrix import score_matrix
from eval_rules import bets_from

REP = ROOT / "reports"
TAGS = {"base": "_gbase", "cup": "_gcup", "joint": "_gjoint", "joint_cup": "_gjointcup"}
NAMES = {"base": "现在的模型", "cup": "+德国杯", "joint": "+德甲德乙一起建模", "joint_cup": "两项都加"}
EPS = 1e-6
rng = np.random.default_rng(2026)

# 子集标记：升降级球队（本季新进这个联赛）前 10 轮；杯赛前后 5 天
hist = load_history(("D1", "D2"), list(range(2022, 2027)), ROOT / "data/raw", refresh_current=False)
hist["sk"] = hist["date"].map(season_of)
teams = {(lg, s): set(g["home"]) | set(g["away"]) for (lg, s), g in hist.groupby(["league", "sk"])}
P = pokal.load(range(2023, 2027), ROOT / "data/raw/pokal")
cups = pokal.team_dates(P, teams)
cupd = {t: np.sort(g["date"].values.astype("datetime64[D]")) for t, g in cups.groupby("team")}


def near_cup(team, date, w=5):
    a = cupd.get(team)
    if a is None:
        return False
    d = np.datetime64(pd.Timestamp(date).date(), "D")
    return bool(np.any(np.abs((a - d).astype(int)) <= w))


def probs(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    out = []
    for r in d.itertuples(index=False):
        m = score_matrix(r.lam_h, r.lam_a, r.rho)
        h, dr, a = one_x_two(m)
        out.append((h, dr, a, price(m, MarketSpec("total_over", 2.5))["p_win"], price(m, MarketSpec("btts_yes"))["p_win"]))
    d[["model_h", "model_d", "model_a", "model_over25", "model_btts"]] = np.array(out)
    return d


def ll_rows(d: pd.DataFrame) -> pd.DataFrame:
    y = np.select([d.hg > d.ag, d.hg == d.ag], [0, 1], 2)
    P1 = d[["model_h", "model_d", "model_a"]].to_numpy()
    ll1 = -np.log(np.clip(P1[np.arange(len(d)), y], EPS, 1))
    yo = (d.hg + d.ag > 2.5).astype(float).to_numpy()
    po = np.clip(d["model_over25"].to_numpy(), EPS, 1 - EPS)
    llo = -(yo * np.log(po) + (1 - yo) * np.log(1 - po))
    yb = ((d.hg > 0) & (d.ag > 0)).astype(float).to_numpy()
    pb = np.clip(d["model_btts"].to_numpy(), EPS, 1 - EPS)
    llb = -(yb * np.log(pb) + (1 - yb) * np.log(1 - pb))
    return pd.DataFrame({"ll_1x2": ll1, "ll_ou": llo, "ll_btts": llb})


D = {}
for v, tag in TAGS.items():
    parts = []
    for lg in ("BL1", "BL2"):
        d = probs(pd.read_csv(REP / f"eval_pred_{lg}{tag}.csv", parse_dates=["date"]))
        d["league"] = lg
        parts.append(pd.concat([d.reset_index(drop=True), ll_rows(d).reset_index(drop=True)], axis=1))
    D[v] = pd.concat(parts, ignore_index=True)

base = D["base"]
# 子集
cnt = {}
mover, early, cupflag = [], [], []
for r in base.sort_values("date").itertuples(index=False):
    s = r.season
    for t in (r.home, r.away):
        cnt[(s, t)] = cnt.get((s, t), 0) + 1
for r in base.itertuples(index=False):
    prev = teams.get((r.league, r.season - 1), set())
    mover.append((r.home not in prev) or (r.away not in prev))
    cupflag.append(near_cup(r.home, r.date) or near_cup(r.away, r.date))
base["mover"] = mover
base["cup"] = cupflag
key = ["league", "date", "home", "away"]
base = base.sort_values(key).reset_index(drop=True)
md = base.groupby(["league", "season"])["date"].rank(method="dense")
# 前 10 轮：按每季日期排序的前 ~10 个比赛周近似（用各队已赛场数更准，这里用日期分位）
first10 = []
seen = {}
for r in base.sort_values("date").itertuples():
    k1, k2 = (r.league, r.season, r.home), (r.league, r.season, r.away)
    n = max(seen.get(k1, 0), seen.get(k2, 0))
    first10.append((r.Index, n < 10))
    seen[k1] = seen.get(k1, 0) + 1
    seen[k2] = seen.get(k2, 0) + 1
f10 = dict(first10)
base["first10"] = [f10[i] for i in base.index]


def paired(v: str, mask=None, col="ll_1x2"):
    a = D[v].sort_values(key).reset_index(drop=True)
    b = base
    diff = (a[col] - b[col]).to_numpy()
    if mask is not None:
        diff = diff[mask]
    if len(diff) == 0:
        return "—"
    bs = [rng.choice(diff, len(diff)).mean() for _ in range(3000)]
    return f"{diff.mean():+.4f}（{np.percentile(bs, 2.5):+.4f}~{np.percentile(bs, 97.5):+.4f}）n={len(diff)}"


print("== 1. 整体准确度（对数损失，越低越准）")
rows = []
for v in TAGS:
    d = D[v]
    for lg in ("BL1", "BL2"):
        g = d[d.league == lg]
        rows.append({"版本": NAMES[v], "联赛": lg, "胜平负": g["ll_1x2"].mean(), "大小2.5": g["ll_ou"].mean(), "双进": g["ll_btts"].mean()})
print(pd.DataFrame(rows).round(4).to_string(index=False))

print("\n== 2. 和现在的模型比（新 − 旧，负数=更准；括号里是 95% 区间）")
for v in ("cup", "joint", "joint_cup"):
    print(f"-- {NAMES[v]}")
    for lg in ("BL1", "BL2"):
        lm = (base["league"] == lg).to_numpy()
        print(f"   {lg} 胜平负 全部：{paired(v, lm)}")
        print(f"   {lg} 大小2.5 全部：{paired(v, lm, 'll_ou')}")
        print(f"   {lg} 双进 全部：{paired(v, lm, 'll_btts')}")
        print(f"   {lg} 胜平负 有升降级队的前10轮：{paired(v, lm & base['mover'].to_numpy() & base['first10'].to_numpy())}")
        print(f"   {lg} 胜平负 杯赛前后5天：{paired(v, lm & base['cup'].to_numpy())}")

print("\n== 3. 按赛前赔率下注（EV ≥ 4%，胜平负 + 大小 2.5）")


def fmt(b):
    if b.empty:
        return "0 注"
    b = b.assign(mk=b["date"].astype(str) + b["home"] + b["away"])
    by = b.groupby("mk")["pnl"].agg(["sum", "size"])
    s, n = by["sum"].to_numpy(), by["size"].to_numpy()
    idx = rng.integers(0, len(by), size=(3000, len(by)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return f"{len(b)} 注 收益率 {b['pnl'].mean():+.1%}（{np.percentile(bs, 2.5):+.0%}~{np.percentile(bs, 97.5):+.0%}） CLV {b['clv'].mean():+.1%}"


for v in TAGS:
    for lg in ("BL1", "BL2"):
        b = bets_from(D[v][D[v].league == lg])
        print(f"{NAMES[v]} {lg}：全部 {fmt(b)} | 模型概率35–65% {fmt(b[b['q'].between(0.35, 0.65)])}")
