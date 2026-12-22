"""实际首发 vs 常规阵容：每场每队“缺了多少主力”。

对每支球队按比赛顺序，用指数加权（半衰期 hl 场）算出每名球员此前的出场分钟占比 share（只用这场之前的比赛）。
本场的“常规首发” = share 最高的 11 人；缺口按位置加权：

    M_att = 1 − Σ_首发 share·w_att / Σ_常规11人 share·w_att      （进攻端缺了多少）
    M_def = 1 − Σ_首发 share·w_def / Σ_常规11人 share·w_def      （防守端缺了多少）

新转会来的球员 share 从 0 开始，打几场后才算主力。位置用该球员首发时最常见的位置（G/D/M/F）。
模型里：log λ_本队 += −β_att·M_att(本队) + β_def·M_def(对手)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATT_W = {"G": 0.0, "D": 0.4, "M": 0.9, "F": 1.4}
DEF_W = {"G": 1.6, "D": 1.3, "M": 0.8, "F": 0.3}


def pos_group(abbr: str | None) -> str | None:
    if not abbr or abbr == "SUB":
        return None
    a = abbr.upper()
    if a.startswith("G"):
        return "G"
    if a in ("D", "SW") or a.startswith("CD") or a.startswith("CB") or a.endswith("B"):
        return "D"
    if a in ("F", "ST", "SS", "LW", "RW", "LF", "RF") or a.startswith("CF") or a.startswith("ST"):
        return "F"
    return "M"


def usual_positions(lineups: pd.DataFrame) -> dict[str, str]:
    """每名球员首发时最常见的位置组。"""
    s = lineups[lineups["starter"]].assign(g=lambda d: d["position"].map(pos_group)).dropna(subset=["g"])
    return s.groupby("player_id")["g"].agg(lambda x: x.value_counts().index[0]).to_dict()


def team_match_strength(lineups: pd.DataFrame, events: pd.DataFrame, half_life_matches: float = 6.0,
                        min_history: int = 3) -> pd.DataFrame:
    """返回每场每队一行：event_id, team, side, kickoff, n_hist, m_att, m_def, xi_share（首发 share 之和 / 常规 11 人）。

    events 需要 event_id, kickoff；lineups 需要 event_id, team, player_id, starter, minutes, position。
    """
    pos = usual_positions(lineups)
    ko = events.set_index("event_id")["kickoff"]
    L = lineups[lineups["player_id"] != ""].copy()
    L["kickoff"] = L["event_id"].map(ko)
    L = L.dropna(subset=["kickoff"])
    L["g"] = L["player_id"].map(pos).fillna("M")
    w = 0.5 ** (1.0 / half_life_matches)
    out = []
    for team, g in L.groupby("team"):
        order = g.drop_duplicates("event_id").sort_values("kickoff")[["event_id", "kickoff", "side"]]
        evs = list(order["event_id"])
        players = sorted(g["player_id"].unique())
        pidx = {p: i for i, p in enumerate(players)}
        eidx = {e: i for i, e in enumerate(evs)}
        mins = np.zeros((len(evs), len(players)))
        start = np.zeros((len(evs), len(players)), dtype=bool)
        r = g["event_id"].map(eidx).to_numpy()
        c = g["player_id"].map(pidx).to_numpy()
        mins[r, c] = g["minutes"].to_numpy(dtype=float) / 90.0
        start[r, c] = g["starter"].to_numpy(dtype=bool)
        gp = pd.Series(players).map(lambda p: pos.get(p, "M"))
        wa = gp.map(ATT_W).to_numpy()
        wd = gp.map(DEF_W).to_numpy()
        S = np.zeros(len(players))
        N = 0.0
        for k, (eid, kick, side) in enumerate(order.itertuples(index=False)):
            if N > 0 and k >= min_history:
                share = S / N
                top = np.argsort(-share)[:11]
                st = start[k]
                ea, ed = (share[top] * wa[top]).sum(), (share[top] * wd[top]).sum()
                aa, ad = (share[st] * wa[st]).sum(), (share[st] * wd[st]).sum()
                m_att = 1 - aa / ea if ea > 0 else np.nan
                m_def = 1 - ad / ed if ed > 0 else np.nan
                xi = share[st].sum() / max(share[top].sum(), 1e-9)
            else:
                m_att = m_def = xi = np.nan
            out.append({"event_id": eid, "team": team, "side": side, "kickoff": kick, "n_hist": k,
                        "m_att": m_att, "m_def": m_def, "xi_share": xi, "n_starters": int(start[k].sum())})
            S = w * S + mins[k]
            N = w * N + 1.0
    return pd.DataFrame(out)


def attach_to_results(results: pd.DataFrame, events: pd.DataFrame, strength: pd.DataFrame) -> pd.DataFrame:
    """把每队的 m_att/m_def 接到赛果表（按 联赛、主客队、日期 ±1 天 匹配 ESPN 比赛）。"""
    ev = events[["event_id", "div", "kickoff", "home", "away"]].copy()
    ev["d"] = pd.to_datetime(ev["kickoff"]).dt.tz_convert("Europe/Madrid").dt.tz_localize(None).dt.normalize()
    st = strength.set_index(["event_id", "side"])[["m_att", "m_def", "xi_share", "n_hist"]]
    res = results.copy()
    res["_d"] = pd.to_datetime(res["date"]).dt.normalize()
    key = res[["div", "home", "away", "_d"]].reset_index()
    best = {}
    for shift in (0, -1, 1):
        e2 = ev.assign(_d=ev["d"] + pd.Timedelta(days=shift))
        m = key.merge(e2[["div", "home", "away", "_d", "event_id"]], on=["div", "home", "away", "_d"], how="inner")
        for i, eid in zip(m["index"], m["event_id"]):
            best.setdefault(i, eid)
    res["espn_event"] = pd.Series(best)
    for side, pre in (("home", "h"), ("away", "a")):
        idx = [(e, side) if isinstance(e, str) else None for e in res["espn_event"]]
        vals = [st.loc[k] if k is not None and k in st.index else None for k in idx]
        for col in ("m_att", "m_def", "xi_share", "n_hist"):
            res[f"{pre}_{col}"] = [v[col] if v is not None else np.nan for v in vals]
    return res.drop(columns=["_d"])
