"""常规首发缺阵：球员重要度与缺阵份额（和 2026-12-08 西班牙回测完全同一套定义，β 才能直接用）。

常规首发：本队本赛季联赛（7 月 1 日起算）里，按出场分钟的指数加权（半衰期 6 场）份额最高的 11 人；
本赛季不足 3 场时连上赛季一起算。位置加权：进攻 G0 / D0.4 / M0.9 / F1.4，防守 G1.6 / D1.3 / M0.8 / F0.3。

    att_imp_i = share_i·w_att_i / Σ_常规11人 share·w_att      （常规 11 人以外的球员 = 0）
    M_att = Σ p_out_i·att_imp_i，M_def 同理（p_out = 该球员进不了比赛大名单的概率）
    log λ_本队 += −β_att·M_att(本队) + β_def·M_def(对手)

回测（2019–2026，5703 场，ESPN 比赛大名单）：没进大名单的常规首发，赛前一天看大名单 / 伤停新闻就能知道；
β_att = 0.15±0.07、β_def = 0.36±0.06；样本外胜平负 RPS −0.63±0.22、对数损失 −1.96±0.66（×10⁻³）。
进了名单没首发（坐替补，多半是轮换）的影响只有没进大名单的一到两成（进攻 9%±36%、防守 19%±19%），
不显著，加进去样本外反而略差，不计入；新闻里“可能被轮换”因此只按 0.05 计（2026-12-09 由 0.4 改）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..util.text import norm, ratio
from .lineup_strength import ATT_W, DEF_W, pos_group

HALF_LIFE_MATCHES = 6.0


def season_start(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    y = t.year if t.month >= 7 else t.year - 1
    return pd.Timestamp(year=y, month=7, day=1)


def usual_xi(lineups: pd.DataFrame, team: str, as_of, half_life: float = HALF_LIFE_MATCHES,
             min_matches: int = 3) -> pd.DataFrame | None:
    """lineups：ESPN 历史名单（event_id, team, player_id, player, position, starter, minutes, kickoff）。
    返回该队全部近期球员：player, player_id, pos, share, in_xi, att_imp, def_imp；数据不够返回 None。"""
    if lineups is None or lineups.empty:
        return None
    t = lineups[lineups["team"] == team]
    if t.empty:
        return None
    ko = pd.to_datetime(t["kickoff"], utc=True).dt.tz_localize(None)
    cut = pd.Timestamp(as_of)
    if cut.tzinfo is not None:
        cut = cut.tz_convert("UTC").tz_localize(None)
    t = t.assign(_ko=ko)[ko < cut]
    if t.empty:
        return None
    s0 = season_start(cut)
    cur = t[t["_ko"] >= s0]
    if cur["event_id"].nunique() < min_matches:          # 赛季初：连上赛季一起算
        cur = t[t["_ko"] >= s0 - pd.DateOffset(years=1)]
    if cur["event_id"].nunique() < min_matches:
        return None
    order = cur.drop_duplicates("event_id").sort_values("_ko")["event_id"].tolist()
    n = len(order)
    age = {e: n - 1 - i for i, e in enumerate(order)}            # 最近一场 = 0
    w = 0.5 ** (1.0 / half_life)
    cur = cur.assign(_w=cur["event_id"].map(age).map(lambda a: w ** a))
    norm_w = sum(w ** a for a in range(n))
    cur = cur.assign(_m=cur["minutes"].astype(float) / 90.0 * cur["_w"])
    g = cur.groupby("player_id").agg(player=("player", "last"), share=("_m", "sum")).reset_index()
    g["share"] = g["share"] / norm_w
    starts = cur[cur["starter"]].assign(_g=lambda d: d["position"].map(pos_group)).dropna(subset=["_g"])
    pos = starts.groupby("player_id")["_g"].agg(lambda x: x.value_counts().index[0])
    g["pos"] = g["player_id"].map(pos).fillna("M")
    g = g.sort_values("share", ascending=False).reset_index(drop=True)
    g["in_xi"] = g.index < 11
    wa, wd = g["pos"].map(ATT_W), g["pos"].map(DEF_W)
    ea = (g["share"] * wa)[g["in_xi"]].sum()
    ed = (g["share"] * wd)[g["in_xi"]].sum()
    g["att_imp"] = np.where(g["in_xi"], g["share"] * wa / ea if ea > 0 else 0.0, 0.0)
    g["def_imp"] = np.where(g["in_xi"], g["share"] * wd / ed if ed > 0 else 0.0, 0.0)
    return g[["player", "player_id", "pos", "share", "in_xi", "att_imp", "def_imp"]]


def match_player(table: pd.DataFrame | None, name: str, min_ratio: float = 0.86) -> dict | None:
    """新闻 / 伤停网站上的名字 → 名单里的球员。“Catena” 对得上 “Alejandro Catena”；
    同队两人都对得上（同姓）时取整体最像的；仍分不出就放弃，宁可不调整也不错扣。"""
    if table is None or table.empty or not name:
        return None
    p = norm(name)
    if not p:
        return None
    pt = set(p.split())
    exact, subset, fuzzy = [], [], []
    for _, row in table.iterrows():
        n = norm(row["player"])
        if not n:
            continue
        nt = set(n.split())
        if n == p:
            exact.append(row)
        elif pt <= nt or nt <= pt:
            subset.append((ratio(n, p), row))
        else:
            r = ratio(n, p)
            if r >= min_ratio:
                fuzzy.append((r, row))
    if exact:
        row = exact[0]
    elif subset:
        # P0-3：只有一个词的名字（如 “ARNAU”“LOPEZ”）按“子集”对上两人以上时直接放弃——以前取“整体更像”的，
        # 也就是名字更短的那个，没有依据（“ARNAU” 被对成了门将 Arnau Tenas）
        if len(pt) == 1 and len(subset) > 1:
            return None
        subset.sort(key=lambda x: -x[0])
        if len(subset) > 1 and abs(subset[0][0] - subset[1][0]) < 0.05:
            return None
        row = subset[0][1]
    elif fuzzy:
        fuzzy.sort(key=lambda x: -x[0])
        if len(fuzzy) > 1 and abs(fuzzy[0][0] - fuzzy[1][0]) < 0.03:
            return None
        row = fuzzy[0][1]
    else:
        return None
    return {"player": row["player"], "player_id": row.get("player_id"), "att_imp": float(row["att_imp"]),
            "def_imp": float(row["def_imp"]), "in_xi": bool(row["in_xi"]), "share": float(row["share"]),
            "pos": row["pos"]}


def squad_absences(lineups: pd.DataFrame, events: pd.DataFrame, half_life: float = HALF_LIFE_MATCHES) -> pd.DataFrame:
    """回测用：每场每队 sq_att / sq_def（常规首发里没进大名单的份额），
    以及 bn_att / bn_def（常规首发进了大名单但没首发、坐替补席的份额）。和 usual_xi 同一定义（逐场滚动）。"""
    ko = events.set_index("event_id")["kickoff"]
    L = lineups[lineups["player_id"] != ""].copy()
    L["kickoff"] = pd.to_datetime(L["event_id"].map(ko), utc=True)
    L = L.dropna(subset=["kickoff"])
    starts = L[L["starter"]].assign(_g=lambda d: d["position"].map(pos_group)).dropna(subset=["_g"])
    pos = starts.groupby("player_id")["_g"].agg(lambda x: x.value_counts().index[0]).to_dict()
    w = 0.5 ** (1.0 / half_life)
    out = []
    for team, g in L.groupby("team"):
        order = g.drop_duplicates("event_id").sort_values("kickoff")[["event_id", "kickoff", "side"]]
        evs = list(order["event_id"])
        players = sorted(g["player_id"].unique())
        pidx = {p: i for i, p in enumerate(players)}
        eidx = {e: i for i, e in enumerate(evs)}
        mins = np.zeros((len(evs), len(players)))
        insq = np.zeros((len(evs), len(players)), bool)
        start = np.zeros((len(evs), len(players)), bool)
        r = g["event_id"].map(eidx).to_numpy(); c = g["player_id"].map(pidx).to_numpy()
        mins[r, c] = g["minutes"].to_numpy(float) / 90.0
        insq[r, c] = True
        start[r, c] = g["starter"].to_numpy(bool)
        gp = pd.Series(players).map(lambda p: pos.get(p, "M"))
        wa, wd = gp.map(ATT_W).to_numpy(), gp.map(DEF_W).to_numpy()
        S = np.zeros(len(players)); N = 0.0; season = None; k = 0
        for i, (eid, kick, side) in enumerate(order.itertuples(index=False)):
            ss = season_start(kick)
            if ss != season:
                S = np.zeros(len(players)); N = 0.0; season = ss; k = 0
            row = {"event_id": eid, "team": team, "side": side, "sq_att": np.nan, "sq_def": np.nan,
                   "bn_att": np.nan, "bn_def": np.nan}
            if N > 0 and k >= 3:
                share = S / N
                top = np.argsort(-share)[:11]
                mask = np.zeros(len(players), bool); mask[top] = True
                absent = mask & ~insq[i]
                bench = mask & insq[i] & ~start[i]
                ea, ed = (share[top] * wa[top]).sum(), (share[top] * wd[top]).sum()
                if ea > 0:
                    row["sq_att"] = (share[absent] * wa[absent]).sum() / ea
                    row["bn_att"] = (share[bench] * wa[bench]).sum() / ea
                if ed > 0:
                    row["sq_def"] = (share[absent] * wd[absent]).sum() / ed
                    row["bn_def"] = (share[bench] * wd[bench]).sum() / ed
            out.append(row)
            S = w * S + mins[i]; N = w * N + 1.0; k += 1
    return pd.DataFrame(out)


def _official_tokens(player_full: str) -> tuple[list[str], list[str]]:
    """RFEF 公告里的全名 “PUIGMAL MARTINEZ, ARNAU” → (姓 [puigmal, martinez], 名 [arnau])。没有逗号时全算姓。"""
    if "," in (player_full or ""):
        sur, given = player_full.split(",", 1)
    else:
        sur, given = player_full or "", ""
    return [t for t in norm(sur).split() if t], [t for t in norm(given).split() if t]


def _name_compatible(a: str, b: str) -> bool:
    """名相同或互为前缀（至少 3 个字母）：Fran / Francisco、Manu / Manuel、Alex / Alejandro / Alexandre。"""
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    if len(short) < 3:
        return False
    if long_.startswith(short):
        return True
    return short in ("alex",) and long_.startswith("ale")      # Álex = Alejandro / Alexandre


def match_official(table: pd.DataFrame | None, player_full: str, nick: str | None = None) -> dict | None:
    """官方全名（姓, 名）+ 昵称 → 名单里的球员（P0-3）。候选：表里名字的所有词都出现在“全名 ∪ 昵称”的词里；
    或者至少一个姓相同、并且名相同或互为前缀。候选多于一个取重合词最多的；并列返回 None（宁可不对，也不对错人）。"""
    if table is None or table.empty or not player_full:
        return None
    surnames, given = _official_tokens(player_full)
    pool = set(surnames) | set(given) | set(norm(nick or "").split())
    cands = []
    for _, row in table.iterrows():
        toks = norm(row["player"]).split()
        if not toks:
            continue
        ts = set(toks)
        ok = ts <= pool
        if not ok and set(toks) & set(surnames):
            first = toks[0]
            ok = any(_name_compatible(first, g) for g in given) and first not in surnames
        if ok:
            cands.append((len(ts & pool), row))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    if len(cands) > 1 and cands[0][0] == cands[1][0]:
        return None
    row = cands[0][1]
    return {"player": row["player"], "player_id": row.get("player_id"), "att_imp": float(row["att_imp"]),
            "def_imp": float(row["def_imp"]), "in_xi": bool(row["in_xi"]), "share": float(row["share"]),
            "pos": row["pos"]}
