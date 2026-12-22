"""用历史数据估计“缺阵影响”系数 β_att、β_def（estimate-betas 命令）。

数据：API-Football 2022–2024 赛季的伤停名单（每条伤停对应具体比赛）+ 球员赛季出场数据（算重要度）。
基准：同一批比赛的滚动前推模型 λ（只用赛前数据拟合，不含伤停信息）。
模型：进球 ~ Poisson(λ_base · exp(−β_att·M_att_本队 + β_def·M_def_对手))，带 L2 收缩。
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from ..data.apifootball import APIFootball
from ..teams import TeamRegistry
from . import player_impact as PI
from .adjustments import estimate_lineup_betas

log = logging.getLogger(__name__)

POS = {"Goalkeeper": "GK", "Defender": "D", "Midfielder": "M", "Attacker": "F"}
INJ_WEIGHT = {"Missing Fixture": 1.0, "Questionable": 0.5}


def team_importance(players: list, fixtures: list, att_w: dict, def_w: dict) -> dict[int, dict[int, tuple[float, float]]]:
    """返回 {team_id: {player_id: (att_imp, def_imp)}}。"""
    played = defaultdict(int)
    for f in fixtures:
        if (f.get("fixture", {}).get("status", {}) or {}).get("short") in ("FT", "AET", "PEN"):
            played[f["teams"]["home"]["id"]] += 1
            played[f["teams"]["away"]["id"]] += 1
    rows = []
    for p in players:
        pid = (p.get("player") or {}).get("id")
        for st in p.get("statistics") or []:
            tid = (st.get("team") or {}).get("id")
            g = st.get("games") or {}
            minutes = g.get("minutes") or 0
            if not pid or not tid or not minutes:
                continue
            goals = st.get("goals") or {}
            rows.append({"team": tid, "player": pid, "pos": POS.get(g.get("position"), "M"), "minutes": float(minutes),
                         "ga": float((goals.get("total") or 0) + (goals.get("assists") or 0))})
    out: dict[int, dict[int, tuple[float, float]]] = {}
    if not rows:
        return out
    df = pd.DataFrame(rows).groupby(["team", "player", "pos"], as_index=False).sum()
    for tid, t in df.groupby("team"):
        n = max(played.get(tid, 0), 1)
        t = t.copy()
        t["minutes_share"] = (t["minutes"] / (n * 90.0)).clip(0, 1)
        per90 = t["ga"] / (t["minutes"].clip(lower=1) / 90.0)
        reg = t["minutes"] >= 450
        base = per90[reg].mean() if reg.any() else per90.mean()
        q = (per90 / base).clip(0.2, 3.0) if base and base > 0 else None
        sh = PI._shares(t[["player", "pos", "minutes_share"]], att_w, def_w, q)
        out[tid] = {int(r["player"]): (float(r["att_imp"]), float(r["def_imp"])) for _, r in sh.iterrows()}
    return out


def build_samples(af: APIFootball, reg: TeamRegistry, league_id: int, season: int, att_w: dict, def_w: dict) -> pd.DataFrame:
    fixtures = af.fixtures(league_id, season)
    injuries = af.injuries(league_id, season)
    if not injuries:
        log.warning("API-Football 联赛 %s 赛季 %s 没有伤停数据", league_id, season)
        return pd.DataFrame()
    players = af.players_all(league_id, season)
    imp = team_importance(players, fixtures, att_w, def_w)
    miss = defaultdict(lambda: [0.0, 0.0])
    for inj in injuries:
        fid = (inj.get("fixture") or {}).get("id")
        tid = (inj.get("team") or {}).get("id")
        pl = inj.get("player") or {}
        w = INJ_WEIGHT.get(pl.get("type"), 0.0)
        a, d = imp.get(tid, {}).get(pl.get("id"), (0.0, 0.0))
        if fid and tid and w:
            miss[(fid, tid)][0] += w * a
            miss[(fid, tid)][1] += w * d
    rows = []
    for f in fixtures:
        fx = f.get("fixture") or {}
        if (fx.get("status") or {}).get("short") not in ("FT", "AET", "PEN"):
            continue
        th, ta = f["teams"]["home"], f["teams"]["away"]
        gh, ga = (f.get("goals") or {}).get("home"), (f.get("goals") or {}).get("away")
        if gh is None or ga is None:
            continue
        home, away = reg.canon_or_raw(th["name"]), reg.canon_or_raw(ta["name"])
        date = pd.to_datetime(fx.get("date"), utc=True).tz_convert(None).normalize()
        mh, ma = miss[(fx["id"], th["id"])], miss[(fx["id"], ta["id"])]
        rows.append({"date": date, "home": home, "away": away, "side": "home", "goals": gh,
                     "m_att_own": min(mh[0], 0.6), "m_def_opp": min(ma[1], 0.6)})
        rows.append({"date": date, "home": home, "away": away, "side": "away", "goals": ga,
                     "m_att_own": min(ma[0], 0.6), "m_def_opp": min(mh[1], 0.6)})
    return pd.DataFrame(rows)


def fit_betas(samples: pd.DataFrame, preds: pd.DataFrame, ridge: float = 2.0) -> dict:
    """samples 与滚动前推预测（含 lh, la）按（日期±1 天, 主, 客）合并后估计 β。"""
    if samples.empty or preds.empty:
        return {"n": 0}
    p = preds[["date", "home", "away", "lh", "la"]].rename(columns={"date": "p_date"})
    m = samples.merge(p, on=["home", "away"], how="inner")
    m = m[(m["p_date"] - m["date"]).abs() <= pd.Timedelta(days=1)]
    m = m.drop_duplicates(["date", "home", "away", "side"])
    if len(m) < 200:
        return {"n": int(len(m)), "note": "样本太少，不更新系数"}
    lam = np.where(m["side"] == "home", m["lh"], m["la"])
    ba, bd = estimate_lineup_betas(m["goals"].to_numpy(float), lam, m["m_att_own"].to_numpy(float),
                                   m["m_def_opp"].to_numpy(float), ridge)
    return {"beta_att": round(ba, 4), "beta_def": round(bd, 4), "n": int(len(m)),
            "share_with_missing": round(float(((m["m_att_own"] > 0) | (m["m_def_opp"] > 0)).mean()), 3),
            "mean_m_att": round(float(m["m_att_own"].mean()), 4)}
