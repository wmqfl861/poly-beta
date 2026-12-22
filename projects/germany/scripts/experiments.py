"""第一轮模型改进实验（事后在滚动回测的预测上做，不重拟合 DC）：

- 让球强度拉伸 s：主客预期进球差 S = λ主 − λ客 乘以 s（模型偏「平」时 s>1）
- 总进球校准 t：T = λ主 + λ客 向训练期实际场均进球收缩，T' = 实际均值 + t·(T − 模型均值)（修正德乙总进球偏高、大小球波动过大）
- Elo 融合 w：用比赛结果算的 Elo 给出另一份「主客强弱差」，S = w·S_DC + (1−w)·S_Elo

参数只在训练期（2022/23–2023/24）选，测试期（2024/25 至今）只看一次。比较对象是赛前赔率（下注时可见）。
"""
from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from blpoly.backtest.walkforward import rps  # noqa: E402
from blpoly.data.football_data_uk import load_history  # noqa: E402
from blpoly.model.markets import MarketSpec, one_x_two, price  # noqa: E402
from blpoly.model.score_matrix import score_matrix  # noqa: E402

REP = Path("reports")
OVER = MarketSpec("total_over", 2.5)


def season_of(d):
    return d.year if d.month >= 7 else d.year - 1


def elo_table(h: pd.DataFrame, k: float = 20, hfa: float = 65, regress: float = 0.2) -> pd.DataFrame:
    """单个联赛的赛前 Elo 差（含主场优势，除以 400）。新赛季向均值回归；升级队取被替换球队的平均分。"""
    h = h.sort_values("date")
    h = h.assign(season=h["date"].map(season_of))
    teams_by_season = {s: set(g["home"]) | set(g["away"]) for s, g in h.groupby("season")}
    R: dict[str, float] = {}
    out, cur, prev = [], None, set()
    for r in h.itertuples(index=False):
        if r.season != cur:
            present = teams_by_season[r.season]
            leavers = [t for t in prev - present if t in R]
            base = float(np.mean([R[t] for t in leavers])) if leavers else (float(np.mean(list(R.values()))) - 50 if R else 1500.0)
            for t in present - set(R):
                R[t] = base
            for t in present - prev:
                if t in R and prev:
                    R[t] = base
            m = float(np.mean([R[t] for t in present]))
            for t in present:
                R[t] = m + (1 - regress) * (R[t] - m)
            cur, prev = r.season, present
        d = (R[r.home] + hfa - R[r.away]) / 400
        out.append((r.date, r.home, r.away, d))
        e = 1 / (1 + 10 ** (-d))
        w = 1.0 if r.hg > r.ag else 0.5 if r.hg == r.ag else 0.0
        gd = abs(r.hg - r.ag)
        g = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        R[r.home] += k * g * (w - e)
        R[r.away] -= k * g * (w - e)
    return pd.DataFrame(out, columns=["date", "home", "away", "elo_d"])


def probs(lh, la, rho):
    m = score_matrix(float(lh), float(la), float(rho))
    h, d, a = one_x_two(m)
    return h, d, a, price(m, OVER)["p_win"]


def apply(df: pd.DataFrame, s=1.0, t=1.0, w=1.0, beta=0.0, mu_goals=None, mu_T=None) -> pd.DataFrame:
    T = df["lam_h"] + df["lam_a"]
    S = df["lam_h"] - df["lam_a"]
    if w < 1.0:
        S = w * S + (1 - w) * beta * df["elo_d"]
    S = s * S
    if mu_goals is not None:
        T = mu_goals + t * (T - mu_T)
    lh = np.maximum((T + S) / 2, 0.12)
    la = np.maximum((T - S) / 2, 0.12)
    P = np.array([probs(a, b, r) for a, b, r in zip(lh, la, df["rho"])])
    return pd.DataFrame({"h": P[:, 0], "d": P[:, 1], "a": P[:, 2], "o": P[:, 3]}, index=df.index)


def scores(df: pd.DataFrame, P: pd.DataFrame) -> dict:
    y = np.sign(df["hg"] - df["ag"]).map({1: 0, 0: 1, -1: 2}).to_numpy()
    M = P[["h", "d", "a"]].to_numpy()
    o = ((df["hg"] + df["ag"]) > 2.5).to_numpy().astype(int)
    q = P["o"].clip(1e-6, 1 - 1e-6).to_numpy()
    return {"rps": float(np.mean([rps(p, k) for p, k in zip(M, y)])),
            "ll1x2": float(-np.mean(np.log(np.clip(M[np.arange(len(y)), y], 1e-9, 1)))),
            "llou": float(-np.mean(o * np.log(q) + (1 - o) * np.log(1 - q)))}


def bets(df: pd.DataFrame, P: pd.DataFrame, min_ev=0.04) -> dict:
    rows = []
    for (i, r), p in zip(df.iterrows(), P.itertuples(index=False)):
        q = {"h": p.h, "d": p.d, "a": p.a, "over": p.o, "under": 1 - p.o}
        close = {"h": r.mkt_h, "d": r.mkt_d, "a": r.mkt_a, "over": r.get("mkt_over25", np.nan)}
        close["under"] = 1 - close["over"] if close["over"] == close["over"] else np.nan
        won = {"h": r.hg > r.ag, "d": r.hg == r.ag, "a": r.hg < r.ag, "over": r.hg + r.ag > 2.5, "under": r.hg + r.ag < 2.5}
        for k in q:
            o = r.get(f"px_{k}", np.nan)
            if not (o == o and o > 1 and 0.05 <= 1 / o <= 0.95):
                continue
            if q[k] * o - 1 >= min_ev:
                rows.append({"won": won[k], "pnl": (o - 1) if won[k] else -1.0,
                             "clv": o * close[k] - 1 if close[k] == close[k] else np.nan, "m": "1x2" if k in "hda" else "ou"})
    b = pd.DataFrame(rows)
    if b.empty:
        return {"n": 0}
    return {"n": len(b), "hit": b["won"].mean(), "roi": b["pnl"].mean(), "clv": b["clv"].mean(), "clv_pos": (b["clv"] > 0).mean(),
            "n_1x2": int((b["m"] == "1x2").sum()), "clv_1x2": b.loc[b["m"] == "1x2", "clv"].mean(), "clv_ou": b.loc[b["m"] == "ou", "clv"].mean()}


def main():
    hist = load_history(("D1", "D2"), list(range(2017, 2027)), Path("data/raw"), refresh_current=False)
    for lg in ("BL1", "BL2"):
        tr = pd.read_csv(REP / f"backtest_{lg}_train.csv", parse_dates=["date"]).dropna(subset=["pre_h", "pre_over25"]).reset_index(drop=True)
        te = pd.read_csv(REP / f"eval_pred_{lg}.csv", parse_dates=["date"]).dropna(subset=["pre_h", "pre_over25"]).reset_index(drop=True)
        H = hist[hist["league"] == lg][["date", "home", "away", "hg", "ag"]]
        mu_goals = float((tr["hg"] + tr["ag"]).mean())
        mu_T = float((tr["lam_h"] + tr["lam_a"]).mean())
        # 市场基准
        mk = lambda d: pd.DataFrame({"h": d.pre_h, "d": d.pre_d, "a": d.pre_a, "o": d.pre_over25})  # noqa: E731
        res = []
        base_tr, base_te = apply(tr), apply(te)
        res.append(("赛前赔率（参考）", scores(tr, mk(tr)), scores(te, mk(te)), None))
        res.append(("现有模型", scores(tr, base_tr), scores(te, base_te), bets(te, base_te)))
        # 1) 拉伸 s 与总进球校准 t：训练期网格
        best = None
        for s, t in itertools.product([1.0, 1.05, 1.1, 1.15, 1.2, 1.3], [0.4, 0.6, 0.8, 1.0]):
            sc = scores(tr, apply(tr, s=s, t=t, mu_goals=mu_goals, mu_T=mu_T))
            key = sc["ll1x2"] + sc["llou"]
            if best is None or key < best[0]:
                best = (key, s, t)
        _, s_b, t_b = best
        P_tr = apply(tr, s=s_b, t=t_b, mu_goals=mu_goals, mu_T=mu_T)
        P_te = apply(te, s=s_b, t=t_b, mu_goals=mu_goals, mu_T=mu_T)
        res.append((f"+拉伸 s={s_b} +总进球校准 t={t_b}", scores(tr, P_tr), scores(te, P_te), bets(te, P_te)))
        # 2) Elo 融合（Elo 参数与权重也只在训练期选）
        best_e = None
        for k, hfa in itertools.product([15, 20, 30], [50, 70]):
            E = elo_table(H, k=k, hfa=hfa)
            trE = tr.merge(E, on=["date", "home", "away"], how="left").dropna(subset=["elo_d"])
            gd = (trE["hg"] - trE["ag"]).to_numpy()
            beta = float(np.dot(trE["elo_d"], gd) / np.dot(trE["elo_d"], trE["elo_d"]))
            for w in (0.5, 0.7, 0.85):
                sc = scores(trE, apply(trE, s=s_b, t=t_b, w=w, beta=beta, mu_goals=mu_goals, mu_T=mu_T))
                key = sc["ll1x2"] + sc["llou"]
                if best_e is None or key < best_e[0]:
                    best_e = (key, k, hfa, w, beta)
        _, k_b, hfa_b, w_b, beta_b = best_e
        E = elo_table(H, k=k_b, hfa=hfa_b)
        trE = tr.merge(E, on=["date", "home", "away"], how="left").dropna(subset=["elo_d"]).reset_index(drop=True)
        teE = te.merge(E, on=["date", "home", "away"], how="left").dropna(subset=["elo_d"]).reset_index(drop=True)
        kw = dict(s=s_b, t=t_b, w=w_b, beta=beta_b, mu_goals=mu_goals, mu_T=mu_T)
        P_teE = apply(teE, **kw)
        res.append((f"+Elo 融合 w={w_b}（K={k_b}, 主场 {hfa_b}）", scores(trE, apply(trE, **kw)), scores(teE, P_teE), bets(teE, P_teE)))
        print(f"\n===== {lg}：训练 {len(tr)} 场 / 测试 {len(te)} 场；训练期实际场均进球 {mu_goals:.2f}，模型场均 {mu_T:.2f}")
        for name, a, b, bt in res:
            line = (f"{name:34s} 训练 RPS {a['rps']:.4f} LL {a['ll1x2']:.4f} 大小 {a['llou']:.4f} | "
                    f"测试 RPS {b['rps']:.4f} LL {b['ll1x2']:.4f} 大小 {b['llou']:.4f}")
            if bt and bt.get("n"):
                line += (f" | 测试下注 {bt['n']} 注 命中 {bt['hit']:.1%} 收益 {bt['roi']:+.1%} CLV {bt['clv']:+.1%}"
                         f"（胜平负 {bt['clv_1x2']:+.1%}，大小 {bt['clv_ou']:+.1%}）")
            print(line)


if __name__ == "__main__":
    main()
