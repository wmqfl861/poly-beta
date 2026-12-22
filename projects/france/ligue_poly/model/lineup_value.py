"""首发身价（法甲）：用 Transfermarkt 球员估值衡量"这一场实际派出的阵容"有多强。

三种口径（每场、每队）：
- act：本场实际首发（开球前约 1 小时公布）；
- prev：上一场联赛首发（赛前就知道，用来代表"预计首发"）；
- typ：近 5 场联赛首发次数最多的 11 人（"常规首发"，作为本队的基准）。

每名球员的"当前实力值" = ln(估值) − γ_young·max(0, 24 − 年龄) + γ_old·max(0, 年龄 − 29)：
法甲是卖人的联赛，年轻球员的身价里有大量转会溢价，老将身价低于实际作用，所以按年龄校正。

特征（相对值，单位 = ln 身价）：
- att / def：中前场（中场 + 锋线）与后场（后卫 + 门将，门将权重 2）首发的平均实力值；
- *_dev = 本场口径 − 常规首发（轮换、伤停、停赛、国家队抽调都体现在这里）；
- typ_rel = 常规首发 − 联赛同期平均（球队"真实阵容强度"，补充球队整体身价）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GK = ("Goalkeeper",)
DEF_KEYS = ("Back", "Defender", "Sweeper", "Defence")
ATT_KEYS = ("Midfield", "Winger", "Forward", "Striker", "Attack")


def position_group(pos) -> str:
    p = str(pos or "")
    if p in GK:
        return "GK"
    if any(k in p for k in DEF_KEYS):
        return "DEF"
    if any(k in p for k in ATT_KEYS):
        return "ATT"
    return "ATT"


def ability(value, age, young: float = 0.15, old: float = 0.10, young_age: float = 24.0, old_age: float = 29.0):
    v = np.log(np.clip(np.asarray(value, dtype=float), 2.5e4, None))
    a = np.asarray(age, dtype=float)
    a = np.where(np.isfinite(a), a, 26.0)
    return v - young * np.clip(young_age - a, 0, None) + old * np.clip(a - old_age, 0, None)


def xi_strength(players: pd.DataFrame) -> tuple[float, float, float]:
    """players：11 名首发（含 group、ab）。返回（整体、中前场、后场）平均实力值；门将在后场里算 2 份。"""
    ab = players["ab"].to_numpy(float)
    grp = players["group"].to_numpy()
    att = ab[grp == "ATT"]
    dmask = (grp == "DEF") | (grp == "GK")
    w = np.where(grp[dmask] == "GK", 2.0, 1.0)
    de = ab[dmask]
    return (float(np.nanmean(ab)) if len(ab) else np.nan,
            float(np.nanmean(att)) if len(att) else np.nan,
            float(np.average(de, weights=w)) if len(de) else np.nan)


def expected_xi(prev_xi: pd.DataFrame, squad: pd.DataFrame) -> pd.DataFrame:
    """预计首发 = 上一场首发里本场仍在大名单（首发或替补）的人；不在的按同位置组、实力值最高的
    大名单球员补上（伤停、停赛、国家队抽调在赛前一天的大名单里就能看到）。"""
    keep = prev_xi[prev_xi["player_id"].isin(set(squad["player_id"]))]
    need = prev_xi[~prev_xi["player_id"].isin(set(squad["player_id"]))]
    if need.empty:
        return keep
    pool = squad[~squad["player_id"].isin(set(keep["player_id"]))].sort_values("ab", ascending=False)
    picks = []
    for grp in need["group"]:
        cand = pool[(pool["group"] == grp) & ~pool["player_id"].isin(picks)]
        if cand.empty:
            cand = pool[~pool["player_id"].isin(picks)]
        if cand.empty:
            break
        picks.append(cand["player_id"].iloc[0])
    return pd.concat([keep, pool[pool["player_id"].isin(picks)]])


def team_match_table(lu: pd.DataFrame, young: float = 0.15, old: float = 0.10, n_typ: int = 5) -> pd.DataFrame:
    """lu：首发名单（列 mid、date、team、side、player_id、type、position、value、age）。
    返回每场每队一行：act / exp / prev / typ 四种口径的（整体、中前场、后场）实力值。"""
    lu = lu.copy()
    lu["group"] = lu["position"].map(position_group)
    lu["ab"] = ability(lu["value"].fillna(lu.groupby("team")["value"].transform("min")), lu["age"], young, old)
    squads = {k: x for k, x in lu.groupby(["mid", "team"])}
    st = lu[lu["type"] == "starting_lineup"].sort_values(["team", "date", "mid"])
    rows = []
    for team, g in st.groupby("team", sort=False):
        matches = [(mid, d, x) for (mid, d), x in g.groupby(["mid", "date"], sort=True)]
        hist_players: list[pd.DataFrame] = []
        for k, (mid, d, x) in enumerate(matches):
            act = xi_strength(x)
            prev = typ = exp = exq = (np.nan, np.nan, np.nan)
            if hist_players:
                last = hist_players[-1]
                if (d - last["date"].iloc[0]).days <= 120:  # 跨赛季太久的不算"上一场"
                    prev = xi_strength(last.assign(ab=_current_ab(last, x, g)))
                    squad = squads.get((mid, team))
                    if squad is not None:
                        exp = xi_strength(expected_xi(last, squad))
                recent = pd.concat(hist_players[-n_typ:])
                if (d - recent["date"].max()).days <= 120:
                    cnt = recent.groupby("player_id").agg(n=("mid", "size"), last=("date", "max"))
                    top = cnt.sort_values(["n", "last"], ascending=False).head(11).index
                    pool = recent.sort_values("date").groupby("player_id").tail(1).set_index("player_id").loc[top]
                    typ = xi_strength(pool.reset_index().assign(ab=_current_ab(pool.reset_index(), x, g)))
                    squad = squads.get((mid, team))
                    if squad is not None:  # 以常规首发为底的预计首发：不在本场大名单的按同位置最强替补补上
                        exq = xi_strength(expected_xi(pool.reset_index(), squad))
            rows.append({"mid": mid, "team": team, "side": x["side"].iloc[0], "date": d,
                         "act_all": act[0], "act_att": act[1], "act_def": act[2],
                         "exp_all": exp[0], "exp_att": exp[1], "exp_def": exp[2],
                         "prev_all": prev[0], "prev_att": prev[1], "prev_def": prev[2],
                         "exq_all": exq[0], "exq_att": exq[1], "exq_def": exq[2],
                         "typ_all": typ[0], "typ_att": typ[1], "typ_def": typ[2]})
            hist_players.append(x)
    return pd.DataFrame(rows)


def _current_ab(players: pd.DataFrame, current: pd.DataFrame, team_hist: pd.DataFrame) -> np.ndarray:
    """沿用各球员最近一次出场时的实力值（估值几个月才更新一次，差别很小）。"""
    return players["ab"].to_numpy(float)


def match_features(tm: pd.DataFrame, league_window_days: int = 90) -> pd.DataFrame:
    """每场一行（索引 = mid）：h_/a_ 前缀的 act/prev 偏离常规首发（_dev）与常规首发相对联赛（typ_rel）。"""
    tm = tm.sort_values("date").copy()
    # 联赛同期平均：此前 90 天内所有球队常规首发（没有就用本场首发）的整体实力值均值
    base = tm["typ_all"].fillna(tm["act_all"])
    dates = tm["date"].to_numpy()
    vals = base.to_numpy(float)
    ref = np.full(len(tm), np.nan)
    j0 = 0
    csum = np.concatenate([[0.0], np.nancumsum(vals)])
    ccnt = np.concatenate([[0], np.cumsum(np.isfinite(vals))])
    lo = np.searchsorted(dates, dates - np.timedelta64(league_window_days, "D"), side="left")
    hi = np.searchsorted(dates, dates, side="left")
    n = ccnt[hi] - ccnt[lo]
    ref = np.where(n > 20, (csum[hi] - csum[lo]) / np.maximum(n, 1), np.nan)
    tm["league_ref"] = ref
    for v in ("act", "exp", "prev", "exq"):
        tm[f"{v}_att_dev"] = tm[f"{v}_att"] - tm["typ_att"]
        tm[f"{v}_def_dev"] = tm[f"{v}_def"] - tm["typ_def"]
        tm[f"{v}_all_dev"] = tm[f"{v}_all"] - tm["typ_all"]
    tm["typ_rel"] = tm["typ_all"] - tm["league_ref"]
    tm["typ_att_rel"] = tm["typ_att"] - tm["league_ref"]
    tm["typ_def_rel"] = tm["typ_def"] - tm["league_ref"]
    cols = [c for c in tm.columns if c.endswith(("_dev", "_rel"))]
    out = []
    for side, pre in (("home", "h_xi_"), ("away", "a_xi_")):
        x = tm[tm["side"] == side].set_index("mid")[cols].add_prefix(pre)
        out.append(x)
    return out[0].join(out[1], how="outer")


# ---------------- 实盘：ESPN 本赛季名单 + Transfermarkt 估值 ----------------
# 系数：法甲 2016–2025 十个赛季（3,400 余场）拟合，"预计首发"口径；官方首发公布后用同一组系数。
# 检验（对数损失，负 = 更好）：留一赛季 1X2 −0.0005 / 大小球 −0.0007（各 7/10 个赛季改进），
# 开发期→检验期 −0.0006 / −0.0009；官方首发 −0.0007 / −0.0015（7/10），−0.0013 / −0.0004。
K_ATT, K_DEF = 0.096, 0.050


def team_inputs(rows: pd.DataFrame, team: str, before, n_typ: int = 5, n_pool: int = 5) -> dict | None:
    """该队开球前的常规首发（近 n_typ 场首发次数最多的 11 人）、上一场首发、近 n_pool 场大名单。"""
    t = rows[rows["team"] == team]
    if t.empty:
        return None
    b = pd.Timestamp(before)
    b = b.tz_convert("UTC") if b.tzinfo else b.tz_localize("UTC")
    t = t[pd.to_datetime(t["date"], utc=True) < b]
    if t.empty:
        return None
    t = t.assign(_d=pd.to_datetime(t["date"], utc=True), starter=t["starter"].fillna(False).astype(bool))
    evs = t.groupby("event_id")["_d"].max().sort_values()
    st = t[t["starter"]]
    prev = st[st["event_id"] == evs.index[-1]]["player_id"].tolist()
    recent = st[st["event_id"].isin(evs.index[-n_typ:])]
    cnt = recent.groupby("player_id").agg(n=("event_id", "size"), last=("_d", "max"))
    typ = cnt.sort_values(["n", "last"], ascending=False).head(11).index.tolist()
    pool = t[t["event_id"].isin(evs.index[-n_pool:])]["player_id"].unique().tolist()
    if len(prev) < 11 or len(typ) < 11:
        return None
    return {"typ": [int(x) for x in typ], "prev": [int(x) for x in prev], "pool": [int(x) for x in pool],
            "last_match": evs.iloc[-1].isoformat()}


def _frame(slots: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(slots, columns=["group", "ab"])


PARTIAL_UNKNOWN = 3  # 官方首发里有这么多人本赛季从没出场过：修正按 (11 − n)/11 缩小，source = official_partial


def xi_adjustment(inputs: dict, players: dict, availability: dict | None = None, lineup: list | None = None,
                  rotation_mult: float = 1.0, k_att: float = K_ATT, k_def: float = K_DEF, cap: float = 0.08) -> dict:
    """本场首发（官方名单；没有就用"上一场首发 + 出场概率 + 同位置替补"的期望）相对常规首发的攻防修正。

    players：{ESPN 球员 id: {"ab", "group", "name"}}——该队本赛季出场过的全部球员（不只近 5 场大名单：
    伤愈复出的主力、冬窗新援的实力值都要认得）；availability：{id: 出场概率}（伤停、停赛、新闻）。
    官方首发里仍然不认识的球员（本赛季从没出场过）按中性处理：不计入任何位置组的均值；
    这样的人 ≥ 3 名时 source = "official_partial"，两项修正都乘 (11 − n)/11。
    预计首发里缺阵者没有同位置组的替补时，按该组本队（近期名单里）的最低实力值补位，不跨位置找替补。
    返回 {"d_att", "d_def", "dev_att", "dev_def", "source", "changes", "unknown_starters"}（d_* 为对数尺度，已封顶 ±cap）。"""
    availability = availability or {}
    # 各位置组的"最低实力值"只看近期名单（常规首发、上一场首发、近 5 场大名单），与以前只传这些球员时一致
    recent = set(inputs["typ"]) | set(inputs["prev"]) | set(inputs.get("pool") or [])
    floor = {}
    for v in ([players[p] for p in recent if p in players] or list(players.values())):
        floor[v["group"]] = min(floor.get(v["group"], np.inf), v["ab"])
    lo = min(floor.values()) if floor else 13.0
    info = lambda pid: players.get(pid) or {"ab": lo, "group": "ATT", "name": f"未知球员 {pid}"}
    typ = _frame([(info(p)["group"], info(p)["ab"]) for p in inputs["typ"]])
    changes = []
    unknown = 0
    if lineup:
        starters = list(lineup[:11])
        known = [p for p in starters if p in players]
        unknown = len(starters) - len(known)
        source = "official_partial" if unknown >= PARTIAL_UNKNOWN else "official"
        xi = _frame([(players[p]["group"], players[p]["ab"]) for p in known])
        out = [p for p in inputs["typ"] if p not in set(lineup)]
        changes = [{"out": info(p)["name"], "pi": 0.0} for p in out]
    else:
        source = "expected"
        prev = inputs["prev"]
        regular_pi = lambda p: float(availability.get(p, 1.0)) * (rotation_mult if p in inputs["typ"] else 1.0)
        pis = {p: min(1.0, max(0.0, regular_pi(p))) for p in prev}
        bench = sorted([p for p in inputs["pool"] if p not in set(prev) and p in players
                        and float(availability.get(p, 1.0)) >= 0.5], key=lambda p: -players[p]["ab"])
        slots, used = [], set()
        for p in sorted(prev, key=lambda q: pis[q]):
            me = info(p)
            if pis[p] >= 0.999:
                slots.append((me["group"], me["ab"]))
                continue
            # 只找同位置组的替补；没有就按该组最低实力值补位（以前退到任意替补：前锋缺阵由替补门将顶上）
            rep = next((q for q in bench if q not in used and players[q]["group"] == me["group"]), None)
            r_ab = players[rep]["ab"] if rep is not None else floor.get(me["group"], lo)
            if rep is not None:
                used.add(rep)
            slots.append((me["group"], pis[p] * me["ab"] + (1 - pis[p]) * r_ab))
            changes.append({"out": me["name"], "pi": round(pis[p], 2),
                            "in": players[rep]["name"] if rep is not None else None})
        for p in inputs["typ"]:  # 常规首发但上一场没首发：有伤停/停赛信息的给出场概率，否则只注明
            if p not in set(prev):
                changes.append({"out": info(p)["name"], "pi": round(float(availability[p]), 2)} if p in availability
                               else {"out": f"{info(p)['name']}（常规首发，上一场未首发）", "pi": None})
        xi = _frame(slots)
    _, xa, xd = xi_strength(xi)
    _, ta, td = xi_strength(typ)
    dev_att = 0.0 if not np.isfinite(xa - ta) else float(xa - ta)
    dev_def = 0.0 if not np.isfinite(xd - td) else float(xd - td)
    scale = (11 - unknown) / 11 if unknown >= PARTIAL_UNKNOWN else 1.0
    return {"d_att": float(np.clip(k_att * dev_att, -cap, cap)) * scale,
            "d_def": float(np.clip(k_def * dev_def, -cap, cap)) * scale,
            "dev_att": round(dev_att, 3), "dev_def": round(dev_def, 3), "source": source, "changes": changes,
            "unknown_starters": unknown}
