"""赛前特征（只用开赛前已知的数据）：近期状态、赛季至今的攻防统计、积分榜与"战意"、赛程密度、身价。

用于修正层（model/residual.py）：在统计核心的 λ/μ 之上学乘法修正。训练（历史比赛）与预测（未赛的赛程）
走同一套函数：未赛比赛的比分为空，只作为"目标行"，不参与任何统计。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATS = [("gf", "hg", "ag"), ("sf", "hs", "as_"), ("stf", "hst", "ast"), ("cf", "hc", "ac")]


def team_log(hist: pd.DataFrame) -> pd.DataFrame:
    """每场比赛拆成两行（每队一行）：进球/射门/射正/角球的得与失、积分。未赛比赛保留（统计为空）。"""
    h = hist
    rows = []
    for side, opp_side in (("home", "away"), ("away", "home")):
        d = pd.DataFrame({"mid": h.index, "league": h["league"].to_numpy(), "season": h["season"].to_numpy(),
                          "date": h["date"].to_numpy(), "team": h[side].to_numpy(), "opp": h[opp_side].to_numpy(),
                          "is_home": side == "home"})
        for name, hc, ac in STATS:
            own, oth = (hc, ac) if side == "home" else (ac, hc)
            d[name] = h[own].to_numpy(float) if own in h else np.nan
            d[name.replace("f", "a", 1) if name != "gf" else "ga"] = h[oth].to_numpy(float) if oth in h else np.nan
        rows.append(d)
    log = pd.concat(rows, ignore_index=True)
    log = log.rename(columns={"sa": "sa", "sta": "sta", "ca": "ca"})
    log["pts"] = np.where(log["gf"] > log["ga"], 3.0, np.where(log["gf"] == log["ga"], 1.0, 0.0))
    log.loc[log["gf"].isna() | log["ga"].isna(), "pts"] = np.nan
    return log.sort_values(["team", "date", "mid"]).reset_index(drop=True)


def form_features(log: pd.DataFrame, windows=(5, 10)) -> pd.DataFrame:
    """每行（每队每场）开赛前的状态：此前 n 场已赛比赛的均值、本赛季至今均值、已赛场次、休息天数。

    只用已赛比赛统计；未赛的目标行（还没踢的赛程）取该队最近一场已赛比赛之后的状态。
    """
    cols = [c for c in ["gf", "ga", "sf", "sa", "stf", "sta", "cf", "ca", "pts"] if c in log]
    keys = ["mid", "team", "is_home", "league", "season", "date"]
    played = log[log["gf"].notna() & log["ga"].notna()].copy()
    target = log[~(log["gf"].notna() & log["ga"].notna())].copy()
    g = played.groupby("team", group_keys=False)
    gs = played.groupby(["team", "season"], group_keys=False)
    pre, post = played[keys].copy(), played[["team", "season", "date"]].copy()
    for n in windows:
        mp = max(2, n // 2)
        r_pre = g[cols].apply(lambda x: x.shift(1).rolling(n, min_periods=mp).mean())
        r_post = g[cols].apply(lambda x: x.rolling(n, min_periods=mp).mean())
        for c in cols:
            pre[f"{c}_l{n}"] = r_pre[c]
            post[f"{c}_l{n}"] = r_post[c]
    c_pre = gs[cols].apply(lambda x: x.shift(1).expanding().mean())
    c_post = gs[cols].apply(lambda x: x.expanding().mean())
    for c in cols:
        pre[f"{c}_ssn"] = c_pre[c]
        post[f"{c}_ssn"] = c_post[c]
    pre["n_ssn"] = gs.cumcount()
    post["n_ssn"] = gs.cumcount() + 1
    pre["rest"] = g["date"].diff().dt.days.clip(upper=30)
    post["last_date"] = played["date"]
    feat = [c for c in pre.columns if c not in keys]
    if target.empty:
        return pre
    t = target[keys].sort_values("date")
    po = post.sort_values("date").rename(columns={"season": "_season"})
    m = pd.merge_asof(t, po, on="date", by="team", direction="backward", allow_exact_matches=False)
    new_season = m["_season"] != m["season"]
    for c in feat:
        if c.endswith("_ssn"):
            m.loc[new_season, c] = np.nan
    m.loc[new_season, "n_ssn"] = 0
    m["rest"] = ((m["date"] - m["last_date"]).dt.days).clip(upper=30)
    out = pd.concat([pre, m[keys + feat]], ignore_index=True)
    return out


ZONES = {"F1": {"up": [1, 4, 6], "down_from_bottom": 3}, "F2": {"up": [2, 5], "down_from_bottom": 3}}


def table_features(hist: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """每场比赛开赛前的积分榜：名次、剩余场次、离上一档目标/保级线的分差、是否"无欲无求"。

    fixtures：完整赛程（含未赛），用来确定本赛季球队数与总场次。
    """
    out = []
    for (lg, ss), g in hist.groupby(["league", "season"]):
        fx = fixtures[(fixtures["league"] == lg) & (fixtures["season"] == ss)]
        teams = sorted(set(fx["home"]) | set(fx["away"]) | set(g["home"]) | set(g["away"]))
        n_teams = len(teams)
        total = 2 * (n_teams - 1)
        z = ZONES.get(lg, ZONES["F1"])
        down_rank = n_teams - z["down_from_bottom"] + 1  # 第一个降级（含附加赛）名次
        pts = {t: 0 for t in teams}
        gd = {t: 0 for t in teams}
        gp = {t: 0 for t in teams}
        for date, day in g.sort_values("date").groupby("date"):
            order = sorted(teams, key=lambda t: (-pts[t], -gd[t]))
            rank = {t: i + 1 for i, t in enumerate(order)}
            pts_at = [pts[t] for t in order]
            for idx, m in day.iterrows():
                row = {"mid": idx}
                for side in ("home", "away"):
                    t = m[side]
                    rem = total - gp[t]
                    r = rank[t]
                    ups = [u for u in z["up"] if u < r]
                    gap_up = (pts_at[max(ups) - 1] - pts[t]) if ups else 0
                    safe_rank = down_rank - 1
                    gap_down = pts[t] - pts_at[down_rank - 1] if r < down_rank else -(pts_at[safe_rank - 1] - pts[t])
                    alive_up = bool(ups) and gap_up <= 3 * rem
                    danger = gap_down <= 3 * rem
                    row.update({f"{side}_rank": r / n_teams, f"{side}_rem": rem, f"{side}_gap_up": gap_up,
                                f"{side}_gap_down": gap_down, f"{side}_alive_up": int(alive_up),
                                f"{side}_danger": int(danger),
                                f"{side}_nothing": int((not alive_up) and (not danger) and rem <= 10)})
                out.append(row)
            for _, m in day.iterrows():
                h_, a_ = m["home"], m["away"]
                if h_ not in pts or a_ not in pts or pd.isna(m["hg"]) or pd.isna(m["ag"]):
                    continue
                gp[h_] += 1
                gp[a_] += 1
                gd[h_] += m["hg"] - m["ag"]
                gd[a_] += m["ag"] - m["hg"]
                if m["hg"] > m["ag"]:
                    pts[h_] += 3
                elif m["hg"] < m["ag"]:
                    pts[a_] += 3
                else:
                    pts[h_] += 1
                    pts[a_] += 1
    return pd.DataFrame(out).set_index("mid")


def match_features(hist: pd.DataFrame, fixtures: pd.DataFrame | None = None) -> pd.DataFrame:
    """每场比赛一行：主客两队的近期/赛季特征 + 积分榜特征。索引与 hist 相同。"""
    fixtures = hist if fixtures is None else fixtures
    log = team_log(hist)
    ff = form_features(log)
    feat_cols = [c for c in ff.columns if c not in ("mid", "team", "is_home", "league", "season", "date")]
    home = ff[ff["is_home"]].set_index("mid")[feat_cols].add_prefix("h_")
    away = ff[~ff["is_home"]].set_index("mid")[feat_cols].add_prefix("a_")
    tf = table_features(hist, fixtures)
    out = home.join(away, how="outer").join(tf, how="left")
    # 差值特征
    for c in feat_cols:
        if c.startswith(("pts", "gf", "ga", "stf", "sta")):
            out[f"d_{c}"] = out[f"h_{c}"] - out[f"a_{c}"]
    return out


EURO = ("uefa.champions", "uefa.europa", "uefa.europa.conf", "uefa.champions_qual", "uefa.europa_qual",
        "uefa.europa.conf_qual")


def _paris_dates(kickoff: pd.Series) -> pd.Series:
    k = pd.to_datetime(kickoff, utc=True)
    return pd.to_datetime(k.dt.tz_convert("Europe/Paris").dt.date)


def congestion_features(hist: pd.DataFrame, other: pd.DataFrame, schedule: pd.DataFrame | None = None) -> pd.DataFrame:
    """赛程密度（含欧战、杯赛）：距上一场/下一场（任何赛事）天数、下一场是否欧战、近 21 天场次。

    other：ESPN 的非联赛比赛（kickoff、home、away、league=赛事 slug），球队名已统一。下一场的日期赛前已知，不算未来信息。
    schedule：还没踢的联赛赛程（kickoff、home、away），只在扫描时传（ESPN）：训练表里整个赛季都在，下一场联赛总是已知；
    扫描时 hist 只有已赛比赛 + 正在定价的这几场，不补赛程的话 next_any 恒为缺失，修正层乘数被无故挪动（审计 P1-2）。
    它只作为"下一场/上一场"的事件参与计算，不产生特征行，也不进积分榜等其它特征。
    schedule.attrs["until"]（赛程覆盖到哪一天）：该日期前都没有下一场时 next_any 记 30（与训练表的截断值一致，
    例如赛季最后一轮：训练表里下一场是下赛季首轮、截断为 30；扫描时 ESPN 还没有下赛季赛程）。
    """
    teams = set(hist["home"]) | set(hist["away"])
    ev = []
    for side in ("home", "away"):
        x = hist[["date", side]].rename(columns={side: "team"})
        x = x.assign(comp="league", mid=hist.index)
        ev.append(x)
    o = other.copy()
    o["date"] = pd.to_datetime(o["kickoff"].dt.tz_convert("Europe/Paris").dt.date)
    for side in ("home", "away"):
        x = o.loc[o[side].isin(teams), ["date", side, "league"]].rename(columns={side: "team", "league": "comp"})
        x["mid"] = -1
        ev.append(x)
    until = None
    if schedule is not None and len(schedule):
        until = schedule.attrs.get("until")
        until = pd.Timestamp(until).tz_localize(None).normalize() if until is not None else None
        s = schedule.assign(date=_paris_dates(schedule["kickoff"]))
        have = {(t, d) for side in ("home", "away") for t, d in zip(hist[side], pd.to_datetime(hist["date"]))}
        for side in ("home", "away"):
            x = s.loc[s[side].isin(teams), ["date", side]].rename(columns={side: "team"})
            x = x[[(t, d) not in have for t, d in zip(x["team"], x["date"])]]  # hist 里已有的（正在定价的比赛）不重复
            ev.append(x.assign(comp="league", mid=-1))
    ev = pd.concat(ev, ignore_index=True).dropna(subset=["team"]).sort_values(["team", "date"])
    ev = ev.drop_duplicates(["team", "date", "comp"])
    rows = []
    for team, g in ev.groupby("team"):
        d = g["date"].to_numpy()
        comp = g["comp"].to_numpy()
        mid = g["mid"].to_numpy()
        for k in np.nonzero(mid >= 0)[0]:
            prev = d[k - 1] if k > 0 else None
            nxt = d[k + 1] if k + 1 < len(d) else None
            rest = (d[k] - prev) / np.timedelta64(1, "D") if prev is not None else np.nan
            nxt_days = (nxt - d[k]) / np.timedelta64(1, "D") if nxt is not None else np.nan
            if nxt is None and until is not None and (until - pd.Timestamp(d[k])).days >= 30:
                nxt_days = 30.0  # 赛程覆盖的 30 天内都没有下一场：与训练表的截断值一致
            n21 = int(((d[:k] >= d[k] - np.timedelta64(21, "D"))).sum())
            rows.append({"mid": mid[k], "team": team, "rest_any": min(rest, 30) if np.isfinite(rest) else np.nan,
                         "next_any": min(nxt_days, 30) if np.isfinite(nxt_days) else np.nan,
                         "next_euro": int(nxt is not None and comp[k + 1] in EURO and nxt_days <= 5),
                         "prev_euro": int(prev is not None and comp[k - 1] in EURO and rest <= 5),
                         "prev_cup": int(prev is not None and comp[k - 1] not in EURO and comp[k - 1] != "league"
                                         and rest <= 5),
                         "n21": n21})
    c = pd.DataFrame(rows)
    out = pd.DataFrame(index=hist.index)
    for side, pre in (("home", "h_"), ("away", "a_")):
        m = hist[[side]].reset_index().rename(columns={"index": "mid", side: "team"})
        j = m.merge(c, on=["mid", "team"], how="left").set_index("mid")
        for col in ("rest_any", "next_any", "next_euro", "prev_euro", "prev_cup", "n21"):
            out[pre + col] = j[col]
    return out


def value_features(hist: pd.DataFrame, values: pd.DataFrame | None, min_players: int = 12) -> pd.DataFrame:
    """主客两队开赛当月的相对 log 身价（同联赛同赛季、有身价的球队之间去均值）。values：月度身价表。"""
    out = pd.DataFrame(index=hist.index, columns=["h_val", "a_val"], dtype=float)
    if values is None or values.empty:
        return out
    tab = {}
    for d, g in values[values["n_players"] >= min_players].groupby("date"):
        tab[pd.Timestamp(d)] = dict(zip(g["team"], np.log(g["value"].clip(lower=1e5))))
    for (lg, ss), g in hist.groupby(["league", "season"]):
        teams = set(g["home"]) | set(g["away"])
        for i, m in g.iterrows():
            d = tab.get(pd.Timestamp(m["date"].year, m["date"].month, 1), {})
            vals = {t: d[t] for t in teams if t in d}
            if len(vals) < 6:
                continue
            mean = float(np.mean(list(vals.values())))
            out.at[i, "h_val"] = vals.get(m["home"], np.nan) - mean
            out.at[i, "a_val"] = vals.get(m["away"], np.nan) - mean
    return out


def all_features(hist: pd.DataFrame, other: pd.DataFrame | None = None,
                 values: pd.DataFrame | None = None, schedule: pd.DataFrame | None = None) -> pd.DataFrame:
    """修正层用的全部特征（索引同 hist；hist 可含未赛比赛）。schedule：扫描时补上的未赛联赛赛程（只用于赛程密度）。"""
    f = match_features(hist, hist)
    if other is not None and len(other):
        f = f.join(congestion_features(hist, other, schedule))
    f = f.join(value_features(hist, values))
    return f
