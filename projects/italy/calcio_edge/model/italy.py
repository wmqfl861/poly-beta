"""意甲 / 意乙特有的比赛因素（都只用开赛前就知道的信息）。

- 地理：两队城市之间的距离；跨海客场（撒丁岛的卡利亚里、西西里的巴勒莫 / 特拉帕尼和本土之间）
- 德比：同城（米兰、罗马、都灵、热那亚、维罗纳）、同大区
- 赛程：距离上一场联赛的天数（意乙周中轮次多）
- 升降级：意甲升班马；意乙的意甲降级队、意丙升上来的球队
- 赛季末动力：按当时积分榜，最后 8 轮里已经上不去也掉不下来（冠军、欧战、升级、附加赛、保级都已经定了）的球队

这些因素对进球率的影响在 `italy_effects` 里按联赛从历史比赛中估计（滚动、只用过去）。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# 球队 → (城市, 大区, 纬度, 经度, 所在岛屿)。FeralpiSalò 2023/24 意乙主场在皮亚琴察。
CLUBS: dict[str, tuple[str, str, float, float, str]] = {
    "Alessandria": ("Alessandria", "Piemonte", 44.91, 8.61, ""),
    "Arezzo": ("Arezzo", "Toscana", 43.46, 11.88, ""),
    "Ascoli": ("Ascoli Piceno", "Marche", 42.85, 13.58, ""),
    "Atalanta": ("Bergamo", "Lombardia", 45.71, 9.68, ""),
    "Avellino": ("Avellino", "Campania", 40.91, 14.79, ""),
    "Bari": ("Bari", "Puglia", 41.08, 16.84, ""),
    "Benevento": ("Benevento", "Campania", 41.13, 14.78, ""),
    "Bologna": ("Bologna", "Emilia-Romagna", 44.49, 11.31, ""),
    "Brescia": ("Brescia", "Lombardia", 45.57, 10.23, ""),
    "Cagliari": ("Cagliari", "Sardegna", 39.20, 9.14, "Sardegna"),
    "Carrarese": ("Carrara", "Toscana", 44.04, 10.05, ""),
    "Catanzaro": ("Catanzaro", "Calabria", 38.91, 16.59, ""),
    "Cesena": ("Cesena", "Emilia-Romagna", 44.14, 12.25, ""),
    "Chievo": ("Verona", "Veneto", 45.44, 10.97, ""),
    "Cittadella": ("Cittadella", "Veneto", 45.65, 11.79, ""),
    "Como": ("Como", "Lombardia", 45.81, 9.07, ""),
    "Cosenza": ("Cosenza", "Calabria", 39.30, 16.25, ""),
    "Cremonese": ("Cremona", "Lombardia", 45.14, 10.03, ""),
    "Crotone": ("Crotone", "Calabria", 39.08, 17.13, ""),
    "Empoli": ("Empoli", "Toscana", 43.73, 10.96, ""),
    "FeralpiSalo": ("Piacenza", "Emilia-Romagna", 45.04, 9.68, ""),
    "Fiorentina": ("Firenze", "Toscana", 43.78, 11.28, ""),
    "Frosinone": ("Frosinone", "Lazio", 41.63, 13.32, ""),
    "Genoa": ("Genova", "Liguria", 44.42, 8.95, ""),
    "Inter": ("Milano", "Lombardia", 45.48, 9.12, ""),
    "Juve Stabia": ("Castellammare di Stabia", "Campania", 40.70, 14.48, ""),
    "Juventus": ("Torino", "Piemonte", 45.11, 7.64, ""),
    "Lazio": ("Roma", "Lazio", 41.93, 12.45, ""),
    "Lecce": ("Lecce", "Puglia", 40.36, 18.21, ""),
    "Lecco": ("Lecco", "Lombardia", 45.86, 9.40, ""),
    "Livorno": ("Livorno", "Toscana", 43.53, 10.31, ""),
    "Mantova": ("Mantova", "Lombardia", 45.15, 10.79, ""),
    "Milan": ("Milano", "Lombardia", 45.48, 9.12, ""),
    "Modena": ("Modena", "Emilia-Romagna", 44.65, 10.93, ""),
    "Monza": ("Monza", "Lombardia", 45.58, 9.31, ""),
    "Napoli": ("Napoli", "Campania", 40.83, 14.19, ""),
    "Padova": ("Padova", "Veneto", 45.42, 11.84, ""),
    "Palermo": ("Palermo", "Sicilia", 38.15, 13.34, "Sicilia"),
    "Parma": ("Parma", "Emilia-Romagna", 44.79, 10.34, ""),
    "Perugia": ("Perugia", "Umbria", 43.09, 12.36, ""),
    "Pescara": ("Pescara", "Abruzzo", 42.45, 14.22, ""),
    "Pisa": ("Pisa", "Toscana", 43.72, 10.41, ""),
    "Pordenone": ("Pordenone", "Friuli-Venezia Giulia", 45.96, 12.66, ""),
    "Reggiana": ("Reggio Emilia", "Emilia-Romagna", 44.71, 10.65, ""),
    "Reggina": ("Reggio Calabria", "Calabria", 38.11, 15.65, ""),
    "Roma": ("Roma", "Lazio", 41.93, 12.45, ""),
    "Salernitana": ("Salerno", "Campania", 40.65, 14.82, ""),
    "Sampdoria": ("Genova", "Liguria", 44.42, 8.95, ""),
    "Sassuolo": ("Reggio Emilia", "Emilia-Romagna", 44.71, 10.65, ""),
    "Spal": ("Ferrara", "Emilia-Romagna", 44.84, 11.63, ""),
    "Spezia": ("La Spezia", "Liguria", 44.11, 9.81, ""),
    "Sudtirol": ("Bolzano", "Trentino-Alto Adige", 46.49, 11.35, ""),
    "Ternana": ("Terni", "Umbria", 42.56, 12.65, ""),
    "Torino": ("Torino", "Piemonte", 45.04, 7.65, ""),
    "Trapani": ("Trapani", "Sicilia", 38.02, 12.53, "Sicilia"),
    "Udinese": ("Udine", "Friuli-Venezia Giulia", 46.08, 13.20, ""),
    "Venezia": ("Venezia", "Veneto", 45.43, 12.36, ""),
    "Verona": ("Verona", "Veneto", 45.44, 10.97, ""),
    "Vicenza": ("Vicenza", "Veneto", 45.55, 11.55, ""),
    "Virtus Entella": ("Chiavari", "Liguria", 44.32, 9.33, ""),
}
# 区间边界（排名在边界两侧意味着不同的结局）：意甲 冠军 / 欧冠 / 欧联 / 欧协联 / 保级；意乙 直接升级 / 附加赛 / 保级 / 附加降级赛
ZONE_BOUNDS = {"serie_a": (1, 4, 6, 7, 17), "serie_b": (2, 8, 15, 17)}
GAMES = 38
LATE = 8  # 最后几轮才看“是否已经没有目标”
FEATURES = ("dist", "island", "derby_city", "derby_region", "short_h", "short_a", "prom_h", "prom_a",
            "releg_h", "releg_a", "newc_h", "newc_a", "settled_h", "settled_a")


def season_of(d: pd.Timestamp) -> str:
    y = d.year if d.month >= 7 else d.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def _km(a: str, b: str) -> float:
    if a not in CLUBS or b not in CLUBS:
        return float("nan")
    _, _, la1, lo1, _ = CLUBS[a]
    _, _, la2, lo2, _ = CLUBS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    dl = math.radians(lo2 - lo1)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def _table(res: pd.DataFrame, teams) -> pd.DataFrame:
    """res：本赛季已结束的比赛（home, away, hg, ag）→ 积分榜（按积分、净胜球、进球排序）。"""
    t = pd.DataFrame(0, index=sorted(teams), columns=["pts", "gd", "gf", "pl"], dtype=float)
    for h, a, hg, ag in res[["home", "away", "hg", "ag"]].itertuples(index=False):
        for team, gf, ga in ((h, hg, ag), (a, ag, hg)):
            if team not in t.index:
                t.loc[team] = 0.0
            t.loc[team, "pl"] += 1
            t.loc[team, "gf"] += gf
            t.loc[team, "gd"] += gf - ga
            t.loc[team, "pts"] += 3 if gf > ga else (1 if gf == ga else 0)
    t = t.sort_values(["pts", "gd", "gf"], ascending=False)
    t["pos"] = np.arange(1, len(t) + 1)
    return t


def _settled(t: pd.DataFrame, league: str) -> dict[str, bool]:
    """最后 LATE 轮里：每条区间边界都已经够不着（追不上上面的、也不会被下面的追上）→ 没有目标了。"""
    out = {}
    pts, pos, rem = t["pts"], t["pos"], GAMES - t["pl"]
    by_pos = t.reset_index().set_index("pos")
    for team in t.index:
        if rem[team] > LATE:
            out[team] = False
            continue
        alive = False
        for b in ZONE_BOUNDS[league]:
            if b >= len(t):
                continue
            above, below = by_pos.loc[b], by_pos.loc[b + 1]
            if pos[team] <= b:  # 在边界上方：会不会被边界下方第一名追上
                alive |= pts[team] - below["pts"] <= 3 * (GAMES - below["pl"])
            else:  # 在边界下方：还能不能追上边界上方最后一名
                alive |= above["pts"] - pts[team] <= 3 * rem[team]
        out[team] = not alive
    return out


def match_features(history: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """fixtures：要算特征的比赛（date, league, home, away；可以是未来的比赛）。
    history：已结束的比赛（date, league, season, home, away, hg, ag），只用每场比赛之前的部分。返回和 fixtures 同索引。"""
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    if "season" not in h:
        h["season"] = h["date"].map(season_of)
    fx = fixtures.copy()
    fx["date"] = pd.to_datetime(fx["date"])
    fx["season"] = fx["date"].map(season_of)
    out = pd.DataFrame(index=fx.index)
    out["dist"] = [(_km(a, b) / 100.0) if a in CLUBS and b in CLUBS else 0.0 for a, b in zip(fx["home"], fx["away"])]
    out["island"] = [float(a in CLUBS and b in CLUBS and CLUBS[a][4] != CLUBS[b][4]) for a, b in zip(fx["home"], fx["away"])]
    out["derby_city"] = [float(a in CLUBS and b in CLUBS and CLUBS[a][0] == CLUBS[b][0]) for a, b in zip(fx["home"], fx["away"])]
    out["derby_region"] = [float(a in CLUBS and b in CLUBS and CLUBS[a][1] == CLUBS[b][1] and CLUBS[a][0] != CLUBS[b][0])
                           for a, b in zip(fx["home"], fx["away"])]
    # 休息天数：上一场联赛（任一联赛）到这场的天数
    apps = pd.concat([h[["date", "home"]].rename(columns={"home": "team"}), h[["date", "away"]].rename(columns={"away": "team"})])
    by_team = {t: np.sort(g["date"].to_numpy()) for t, g in apps.groupby("team")}

    def rest(team, d):
        arr = by_team.get(team)
        if arr is None:
            return 14.0
        i = np.searchsorted(arr, np.datetime64(d), side="left")
        if i == 0:
            return 14.0
        r = (np.datetime64(d) - arr[i - 1]) / np.timedelta64(1, "D")
        return float(min(r, 14.0))

    rh = np.array([rest(t, d) for t, d in zip(fx["home"], fx["date"])])
    ra = np.array([rest(t, d) for t, d in zip(fx["away"], fx["date"])])
    out["short_h"], out["short_a"] = (rh <= 3.5).astype(float), (ra <= 3.5).astype(float)
    # 升降级：上赛季在哪个联赛
    prev_lg = {(t, s): lg for (t, s), lg in pd.concat([
        h[["home", "season", "league"]].rename(columns={"home": "team"}),
        h[["away", "season", "league"]].rename(columns={"away": "team"})]).drop_duplicates(["team", "season"]).set_index(["team", "season"])["league"].items()}
    seasons = sorted(h["season"].unique())

    def prev_season(s):
        y = int(s[:2])
        return f"{(y - 1) % 100:02d}{y % 100:02d}"

    first = seasons[0] if seasons else None
    for side, col in (("h", "home"), ("a", "away")):
        p = [prev_lg.get((t, prev_season(s))) for t, s in zip(fx[col], fx["season"])]
        known = np.array([s != first for s in fx["season"]])
        out[f"prom_{side}"] = [float(k and lg == "serie_a" and q == "serie_b") for k, lg, q in zip(known, fx["league"], p)]
        out[f"releg_{side}"] = [float(k and lg == "serie_b" and q == "serie_a") for k, lg, q in zip(known, fx["league"], p)]
        out[f"newc_{side}"] = [float(k and lg == "serie_b" and q is None) for k, lg, q in zip(known, fx["league"], p)]
    # 赛季末是否已经没有目标（按比赛日之前的积分榜）
    sh, sa = np.zeros(len(fx)), np.zeros(len(fx))
    for (lg, s), g in fx.groupby(["league", "season"]):
        hs = h[(h["league"] == lg) & (h["season"] == s)]
        teams = set(hs["home"]) | set(hs["away"]) | set(g["home"]) | set(g["away"])
        for d, gg in g.groupby("date"):
            done = hs[hs["date"] < d]
            if len(done) / max(len(teams) / 2, 1) < GAMES - LATE - 2:  # 还没到最后 10 轮：不用算积分榜
                continue
            st = _settled(_table(done, teams), lg)
            for i in gg.index:
                k = fx.index.get_loc(i)
                sh[k], sa[k] = float(st.get(fx.at[i, "home"], False)), float(st.get(fx.at[i, "away"], False))
    out["settled_h"], out["settled_a"] = sh, sa
    return out[list(FEATURES)]
