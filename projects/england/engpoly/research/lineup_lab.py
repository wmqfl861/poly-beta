"""M7：英超首发阵容实力（docs/模型改进计划.md 第 3 节第 7 步，只能检验“首发已知”版本）。

数据：vaastav/Fantasy-Premier-League 的球员逐场表（2022/23 起有 `starts`；FPL 从 2022-11-12 起才有 xG、xA）。
每队每场两个指标，只用开球之前的数据：
- 进攻比 A = log(首发 11 人的进攻值之和 / 常规首发 11 人的进攻值之和)，截在 ±0.5。
  球员进攻值 = 每 90 分钟 (xG + xA)，按位置均值收缩（先验 450 分钟）；只累计有 xG 数据的场次。
- 缺阵比例 C = 常规首发里没首发的人，按他们近 6 场的出场分钟占比加权，除以 11。
常规首发 = 该队前 6 场出场分钟最多的 11 人。
调整：log λ(本队进球) += βa·A(本队) + βc·C(对手)。不用 FPL 的 xP、身价、持有率、转会量。
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from engpoly.model.score_matrix import dc_matrix
from engpoly.research import fpl_xg
from engpoly.research.model_lab import DIFF, MAXG, OVER

PRIOR_MIN = 450.0
N_RECENT = 6


def player_rows(data_dir: Path, resolver, seasons: list[str] | None = None) -> pd.DataFrame:
    out = []
    for s in seasons or fpl_xg.SEASONS:
        p = Path(data_dir) / "research" / "fpl_vaastav" / s / "merged_gw.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, low_memory=False, usecols=["name", "position", "fixture", "was_home", "kickoff_time", "minutes",
                                                      "starts", "expected_goals", "expected_assists"])
        fx = fpl_xg.season_team_xg(p, resolver)[["fixture", "kickoff", "home", "away", "hxg", "axg"]]
        d["was_home"] = d["was_home"].astype(str).str.lower().isin(["true", "1"])
        d = d.merge(fx, on="fixture", how="inner")
        d["team"] = np.where(d["was_home"], d["home"], d["away"])
        d["has_xg"] = (d["hxg"] + d["axg"]) > 0
        d["season"] = s
        for c in ("minutes", "starts", "expected_goals", "expected_assists"):
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        out.append(d[["season", "fixture", "kickoff", "home", "away", "team", "was_home", "name", "position", "minutes",
                      "starts", "expected_goals", "expected_assists", "has_xg"]])
    return pd.concat(out, ignore_index=True).sort_values(["kickoff", "fixture"]).reset_index(drop=True)


def lineup_features(rows: pd.DataFrame) -> pd.DataFrame:
    """每队每场（按开球时间顺序）的进攻比 A、缺阵比例 C；只用这场之前的数据。"""
    pv_xa = defaultdict(float)          # 球员累计 xG + xA（只算有 xG 的场次）
    pv_min = defaultdict(float)         # 同上的出场分钟
    pos_xa, pos_min = defaultdict(float), defaultdict(float)
    recent = defaultdict(lambda: deque(maxlen=N_RECENT))   # 球队 → 最近几场 {球员: 分钟}
    feats = []
    for (ko, fxid), g in rows.groupby(["kickoff", "fixture"], sort=True):
        # 先用之前的数据算指标
        for team, tg in g.groupby("team"):
            starters = tg[tg["starts"] > 0]
            hist = recent[team]
            a_idx = c_idx = 0.0
            ok = len(hist) >= 3 and len(starters) >= 10
            if ok:
                mins = defaultdict(float)
                for mm in hist:
                    for name, mn in mm.items():
                        mins[name] += mn
                reg = sorted(mins, key=mins.get, reverse=True)[:11]
                pos_of = dict(zip(tg["name"], tg["position"]))

                def val(name, pos):
                    pm = pos_xa[pos] / pos_min[pos] if pos_min[pos] > 0 else 0.1 / 90
                    return (pv_xa[name] + PRIOR_MIN * pm) / (pv_min[name] + PRIOR_MIN) * 90

                xi = list(starters["name"])
                s_xi = sum(val(nm, pos_of.get(nm, "MID")) for nm in xi)
                s_reg = sum(val(nm, pos_of.get(nm, "MID")) for nm in reg)
                if s_xi > 0 and s_reg > 0:
                    a_idx = float(np.clip(np.log(s_xi / s_reg), -0.5, 0.5))
                xi_set = set(xi)
                c_idx = float(sum(min(mins[nm] / (90.0 * len(hist)), 1.0) for nm in reg if nm not in xi_set) / 11.0)
            feats.append({"fixture": fxid, "season": g["season"].iloc[0], "kickoff": ko, "team": team,
                          "is_home": bool(tg["was_home"].iloc[0]), "A": a_idx, "C": c_idx, "ok": ok})
        # 再把这场计入历史
        for team, tg in g.groupby("team"):
            recent[team].append({nm: mn for nm, mn in zip(tg["name"], tg["minutes"]) if mn > 0})
        xg_rows = g[g["has_xg"] & (g["minutes"] > 0)]
        for nm, pos, mn, xg, xa in zip(xg_rows["name"], xg_rows["position"], xg_rows["minutes"],
                                       xg_rows["expected_goals"], xg_rows["expected_assists"]):
            pv_xa[nm] += xg + xa
            pv_min[nm] += mn
            pos_xa[pos] += xg + xa
            pos_min[pos] += mn
    f = pd.DataFrame(feats)
    h = f[f["is_home"]].rename(columns={"team": "home", "A": "A_h", "C": "C_h", "ok": "ok_h"})
    a = f[~f["is_home"]].rename(columns={"team": "away", "A": "A_a", "C": "C_a", "ok": "ok_a"})
    out = h[["fixture", "season", "kickoff", "home", "A_h", "C_h", "ok_h"]].merge(
        a[["fixture", "season", "away", "A_a", "C_a", "ok_a"]], on=["fixture", "season"])
    out["date"] = pd.to_datetime(out["kickoff"]).dt.normalize()
    # 缺阵比例减去此前所有场次的平均（轮换是常态，只看比平常多缺多少）
    out = out.sort_values("kickoff").reset_index(drop=True)
    both = (out["C_h"] + out["C_a"]) / 2
    prev_mean = both.expanding().mean().shift(1).fillna(both.iloc[0])
    out["C_h"] = out["C_h"] - prev_mean
    out["C_a"] = out["C_a"] - prev_mean
    return out


def adjust(pred: pd.DataFrame, feats: pd.DataFrame, beta_a: float, beta_c: float) -> pd.DataFrame:
    """给逐场预测（model_lab.predict_segment 的输出）加首发调整，重算各盘概率。"""
    p = pred.copy()
    p["day"] = pd.to_datetime(p["date"]).dt.normalize()
    j = p.merge(feats[["date", "home", "away", "A_h", "C_h", "A_a", "C_a"]].rename(columns={"date": "day"}),
                on=["day", "home", "away"], how="left").fillna({"A_h": 0.0, "C_h": 0.0, "A_a": 0.0, "C_a": 0.0})
    j["lam_h"] = j["lam_h"] * np.exp(beta_a * j["A_h"] + beta_c * j["C_a"])
    j["lam_a"] = j["lam_a"] * np.exp(beta_a * j["A_a"] + beta_c * j["C_h"])
    cols = {k: [] for k in ("p_home_win", "p_draw", "p_away_win", "p_over_2.5", "p_btts", "p_home_o15", "p_away_o15",
                            "p_home_m15")}
    for lh, la, rho in zip(j["lam_h"], j["lam_a"], j["rho"]):
        M = dc_matrix(lh, la, rho, MAXG)
        cols["p_home_win"].append(float(np.tril(M, -1).sum()))
        cols["p_draw"].append(float(np.trace(M)))
        cols["p_away_win"].append(float(np.triu(M, 1).sum()))
        cols["p_over_2.5"].append(float(M[OVER].sum()))
        cols["p_btts"].append(float(M[1:, 1:].sum()))
        cols["p_home_o15"].append(float(M[2:, :].sum()))
        cols["p_away_o15"].append(float(M[:, 2:].sum()))
        cols["p_home_m15"].append(float(M[DIFF >= 2].sum()))
    for k, v in cols.items():
        j[k] = v
    return j.drop(columns=["day"])
