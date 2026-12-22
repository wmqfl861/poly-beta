"""带特征的进球回归（泊松 GLM）：在 DC 模型之外，用两队近期状态、Elo 等特征直接预测每队进球数。

回测（2024/25 至 2026-12-06，测试期不参与调参）：
- 德甲胜平负对数损失 0.998（DC）→ 0.986，大小球 0.652 → 0.643；德乙胜平负持平、大小球更准。
- 对照 Polymarket 历史价格：双方都进球、单队进球数上比 Polymarket 开球前 24 小时价格更准。

特征（都只用赛前信息）：
- 两队指数加权状态（半衰期 5 场、15 场）：进球、失球、射门、被射门、射正、被射正、角球、被角球、射门代理 xG、积分
- Elo 强弱差（含主场）、DC 模型的预期进球（滚动拟合，作为特征）
- 休息天数、是否升班马、上赛季场均积分、本赛季第几场、主客场
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

HL = {"s": 5, "l": 15}
STATS = ["gf", "ga", "sf", "sa", "tf", "ta", "cf", "ca", "xf", "xa", "pts"]


def season_of(d: pd.Timestamp) -> int:
    return d.year if d.month >= 7 else d.year - 1


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


CUP_WINDOW = 5  # 德国杯比赛在联赛前后几天内算「刚踢完杯赛」/「马上要踢杯赛」


def cup_index(cups: pd.DataFrame | None) -> dict[str, np.ndarray]:
    """cups：每队每场杯赛一行（team, date）→ {队名: 排好序的日期数组}。"""
    if cups is None or cups.empty:
        return {}
    d = cups.dropna(subset=["team", "date"])
    return {t: np.sort(pd.to_datetime(g["date"]).values.astype("datetime64[D]")) for t, g in d.groupby("team")}


EU_BEFORE, EU_AFTER = 5, 4  # 联赛前 5 天内踢过欧战 / 联赛后 4 天内要踢欧战


def europe_features(idx: dict[str, np.ndarray], ko_idx: dict[str, np.ndarray], team: str, date: pd.Timestamp,
                    rest: float) -> dict:
    """欧战（欧冠、欧联、欧协联及资格赛）：刚踢完、马上要踢（是否淘汰赛），以及算上欧战的休息天数。"""
    out = {"eu_recent": 0.0, "eu_next": 0.0, "eu_next_ko": 0.0, "rest_all": rest}
    arr = idx.get(team)
    if arr is None or len(arr) == 0:
        return out
    d = np.datetime64(pd.Timestamp(date).date(), "D")
    i = int(np.searchsorted(arr, d, side="left"))
    if i > 0:
        gap = int((d - arr[i - 1]).astype(int))
        out["eu_recent"] = 1.0 if gap <= EU_BEFORE else 0.0
        out["rest_all"] = float(gap) if rest != rest else float(min(rest, gap))
    j = int(np.searchsorted(arr, d, side="right"))
    if j < len(arr):
        nxt = arr[j]
        if int((nxt - d).astype(int)) <= EU_AFTER:
            out["eu_next"] = 1.0
            k = ko_idx.get(team)
            out["eu_next_ko"] = 1.0 if k is not None and len(k) and bool(np.any(k == nxt)) else 0.0
    return out


def cup_features(idx: dict[str, np.ndarray], team: str, date: pd.Timestamp, rest_league: float) -> dict:
    """杯赛体能和轮换：前 5 天内踢过杯赛、后 5 天内要踢杯赛、算上杯赛的休息天数。"""
    out = {"cup_recent": 0.0, "cup_next": 0.0, "rest_all": rest_league}
    arr = idx.get(team)
    if arr is None or len(arr) == 0:
        return out
    d = np.datetime64(pd.Timestamp(date).date(), "D")
    i = int(np.searchsorted(arr, d, side="left"))
    if i > 0:
        gap = int((d - arr[i - 1]).astype(int))
        out["cup_recent"] = 1.0 if gap <= CUP_WINDOW else 0.0
        out["rest_all"] = float(gap) if rest_league != rest_league else float(min(rest_league, gap))
    j = int(np.searchsorted(arr, d, side="right"))
    if j < len(arr):
        out["cup_next"] = 1.0 if int((arr[j] - d).astype(int)) <= CUP_WINDOW else 0.0
    return out


@dataclass
class FeatureBuilder:
    """按时间顺序处理一个联赛的比赛：每场先给出两队赛前特征，再用比分和技术统计更新状态。"""

    elo_k: float = 20.0
    elo_hfa: float = 60.0
    elo_regress: float = 0.2
    state: dict = field(default_factory=dict)
    last_date: dict = field(default_factory=dict)
    md: dict = field(default_factory=dict)
    ppg: dict = field(default_factory=dict)
    teams_by_season: dict = field(default_factory=dict)
    elo: dict = field(default_factory=dict)
    cups: pd.DataFrame | None = None  # 德国杯：每队每场一行（team, date）；None = 不用杯赛特征
    europe: pd.DataFrame | None = None  # 欧战：每队每场一行（team, date, ko）；None = 不用欧战特征
    europe_from: int = 2012           # 这个赛季以前没有完整的欧战数据，欧战特征记为缺失
    _season: int | None = None
    _season_pts: dict = field(default_factory=dict)
    _cup_idx: dict | None = None
    _eu_idx: dict | None = None
    _eu_ko: dict | None = None

    def _start_season(self, season: int, teams: set[str]) -> None:
        if self._season is not None:
            for t, v in self._season_pts.items():
                self.ppg[(self._season, t)] = float(np.mean(v))
        prev = self.teams_by_season.get(season - 1, set())
        leavers = [t for t in prev - teams if t in self.elo]
        if leavers:
            base = float(np.mean([self.elo[t] for t in leavers]))
        elif self.elo:
            base = float(np.mean(list(self.elo.values()))) - 50
        else:
            base = 1500.0
        for t in teams:
            if t not in self.elo or (prev and t not in prev):
                self.elo[t] = base
        m = float(np.mean([self.elo[t] for t in teams]))
        for t in teams:
            self.elo[t] = m + (1 - self.elo_regress) * (self.elo[t] - m)
        self.teams_by_season[season] = set(teams)
        self._season, self._season_pts = season, {}

    def side_features(self, team: str, date: pd.Timestamp, season: int) -> dict:
        st = self.state.get(team, {})
        out = {f"{s}_{k}": st.get(f"{s}_{k}", np.nan) for k in HL for s in STATS}
        out["n"] = st.get("n", 0)
        out["rest"] = (date - self.last_date[team]).days if team in self.last_date else np.nan
        prev = self.teams_by_season.get(season - 1, set())
        out["promoted"] = float(bool(prev) and team not in prev)
        out["prev_ppg"] = self.ppg.get((season - 1, team), np.nan)
        out["md"] = self.md.get((season, team), 0) + 1
        if self.cups is not None:
            if self._cup_idx is None:
                self._cup_idx = cup_index(self.cups)
            out.update(cup_features(self._cup_idx, team, date, out["rest"]))
        if self.europe is not None:
            if self._eu_idx is None:
                self._eu_idx = cup_index(self.europe)
                self._eu_ko = cup_index(self.europe[self.europe["ko"].astype(bool)]) if "ko" in self.europe else {}
            if season < self.europe_from:
                out.update({"eu_recent": np.nan, "eu_next": np.nan, "eu_next_ko": np.nan})
                out.setdefault("rest_all", out["rest"])
            else:
                out.update(europe_features(self._eu_idx, self._eu_ko, team, date, out.get("rest_all", out["rest"])))
        return out

    def elo_diff(self, home: str, away: str) -> float:
        base = float(np.mean(list(self.elo.values()))) if self.elo else 1500.0
        return (self.elo.get(home, base) + self.elo_hfa - self.elo.get(away, base)) / 400

    def process(self, h: pd.DataFrame) -> pd.DataFrame:
        """h：一个联赛的已赛比赛（date, home, away, hg, ag, hs, as_, hst, ast, hc, ac, hxg, axg）。返回逐场赛前特征。"""
        h = h.sort_values("date").reset_index(drop=True)
        seasons = h["date"].map(season_of)
        teams = {s: set(g["home"]) | set(g["away"]) for s, g in h.groupby(seasons)}
        rows = []
        for r, season in zip(h.itertuples(index=False), seasons):
            if season != self._season:
                self._start_season(season, teams[season])
            rec = {"date": r.date, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag, "season": season,
                   "elo_d": self.elo_diff(r.home, r.away)}
            for side, t in (("h", r.home), ("a", r.away)):
                for k, v in self.side_features(t, r.date, season).items():
                    rec[f"{side}_{k}"] = v
            rows.append(rec)
            self._update(r, season)
        return pd.DataFrame(rows)

    def _update(self, r, season: int) -> None:
        g = lambda name: _num(getattr(r, name, None))  # noqa: E731
        ph = 3 if r.hg > r.ag else 1 if r.hg == r.ag else 0
        pa = 3 if r.ag > r.hg else 1 if r.hg == r.ag else 0
        vals = {
            r.home: {"gf": r.hg, "ga": r.ag, "sf": g("hs"), "sa": g("as_"), "tf": g("hst"), "ta": g("ast"), "cf": g("hc"),
                     "ca": g("ac"), "xf": g("hxg"), "xa": g("axg"), "pts": ph},
            r.away: {"gf": r.ag, "ga": r.hg, "sf": g("as_"), "sa": g("hs"), "tf": g("ast"), "ta": g("hst"), "cf": g("ac"),
                     "ca": g("hc"), "xf": g("axg"), "xa": g("hxg"), "pts": pa},
        }
        alpha = {k: 1 - 0.5 ** (1 / v) for k, v in HL.items()}
        for t, v in vals.items():
            st = self.state.setdefault(t, {"n": 0})
            for s, x in v.items():
                x = _num(x)
                if x is None:
                    continue
                for k, a in alpha.items():
                    key = f"{s}_{k}"
                    st[key] = x if key not in st else st[key] + a * (x - st[key])
            st["n"] += 1
            self.last_date[t] = r.date
            self.md[(season, t)] = self.md.get((season, t), 0) + 1
            self._season_pts.setdefault(t, []).append(vals[t]["pts"])
        # Elo（按净胜球加权）
        d = self.elo_diff(r.home, r.away)
        e = 1 / (1 + 10 ** (-d))
        w = 1.0 if r.hg > r.ag else 0.5 if r.hg == r.ag else 0.0
        gd = abs(r.hg - r.ag)
        mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        self.elo[r.home] += self.elo_k * mult * (w - e)
        self.elo[r.away] -= self.elo_k * mult * (w - e)

    def upcoming(self, fixtures: list[tuple[str, str, pd.Timestamp]]) -> pd.DataFrame:
        """未赛比赛的赛前特征（基于已处理的全部比赛）。fixtures：(主队, 客队, 开球日期)。"""
        rows = []
        for home, away, date in fixtures:
            season = season_of(date)
            if season != self._season:
                self._start_season(season, set(self.teams_by_season.get(season, set())) | {home, away})
            rec = {"date": date, "home": home, "away": away, "hg": np.nan, "ag": np.nan, "season": season,
                   "elo_d": self.elo_diff(home, away)}
            for side, t in (("h", home), ("a", away)):
                for k, v in self.side_features(t, date, season).items():
                    rec[f"{side}_{k}"] = v
            rows.append(rec)
        return pd.DataFrame(rows)


OTHER = {"BL1": "BL2", "BL2": "BL1"}


@dataclass
class JointFeatureBuilder:
    """德甲、德乙放在一起按时间顺序处理，让升降级球队的实力能跨联赛换算。

    和分联赛的 FeatureBuilder 相比：
    - Elo 是同一把尺子：数据第一季德乙整体比德甲低 bl2_offset 分，之后球队升降时分数直接带过去；
    - 两队近期状态（进球、射门……的指数加权）也带过去，并按历史上升降级球队前后各 trans_n 场的比例折算
      （比例只用当时已经发生过的升降级估计，不偷看未来）；
    - 从德丙升上来、或很久没在这两个联赛出现的球队：Elo 用上季从德乙降下去那几队的平均，状态用往年德丙升班马
      前 trans_n 场的平均；
    - 新特征 up / down / new3：本季从德乙升上来、从德甲降下来、从德丙升上来，随本季已赛场数衰减。
    """

    elo_k: float = 20.0
    elo_hfa: float = 60.0
    elo_regress: float = 0.2
    bl2_offset: float = 200.0
    move_decay: float = 10.0
    trans_n: int = 15
    min_moves: int = 5
    cups: pd.DataFrame | None = None
    state: dict = field(default_factory=dict)
    last_date: dict = field(default_factory=dict)
    md: dict = field(default_factory=dict)
    ppg: dict = field(default_factory=dict)
    pts: dict = field(default_factory=dict)
    teams: dict = field(default_factory=dict)
    elo: dict = field(default_factory=dict)
    moved: dict = field(default_factory=dict)
    recent: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    pool: dict = field(default_factory=lambda: {"up": [], "down": [], "new3": []})
    started: set = field(default_factory=set)
    _cup_idx: dict | None = None

    # —— 换算系数 ——
    def _mean_stats(self, items: list[dict]) -> dict:
        out = {}
        for s in STATS:
            v = [x[s] for x in items if x.get(s) is not None]
            if v:
                out[s] = float(np.mean(v))
        return out

    def factors(self, direction: str) -> dict:
        pairs = self.pool[direction]
        if len(pairs) < self.min_moves:
            return {}
        f = {}
        for s in STATS:
            b = [p[0][s] for p in pairs if s in p[0] and s in p[1]]
            a = [p[1][s] for p in pairs if s in p[0] and s in p[1]]
            if len(b) >= self.min_moves and sum(b) > 0:
                f[s] = sum(a) / sum(b)
        return f

    def _translate(self, team: str, direction: str) -> None:
        f, st = self.factors(direction), self.state.get(team)
        if not f or not st:
            return
        for key in list(st):
            stat = key.rsplit("_", 1)[0]
            if key != "n" and stat in f:
                st[key] = st[key] * f[stat]

    def _init_new3(self, team: str) -> None:
        afters = [p[1] for p in self.pool["new3"]]
        st = {"n": 0}
        if len(afters) >= self.min_moves:
            tpl = self._mean_stats(afters)
            for s, v in tpl.items():
                for k in HL:
                    st[f"{s}_{k}"] = v
        self.state[team] = st

    def _default_elo(self, league: str) -> float:
        cur = [self.elo[t] for (lg, s), T in self.teams.items() if lg == league and (lg, s) in self.started for t in T
               if t in self.elo]
        if cur:
            return float(np.mean(cur)) - 50
        return 1500.0 if league == "BL1" else 1500.0 - self.bl2_offset

    # —— 赛季 ——
    def _start_season(self, league: str, season: int) -> None:
        prevT = self.teams.get((league, season - 1), set())
        prevO = self.teams.get((OTHER[league], season - 1), set())
        for t in prevT:
            v = self.pts.get((league, season - 1, t))
            if v:
                self.ppg[(league, season - 1, t)] = float(np.mean(v))
        T = self.teams.get((league, season), set())
        first_season = not prevT and not prevO
        if league == "BL2":
            leavers = [t for t in prevT if t not in T and t not in self.teams.get(("BL1", season), set()) and t in self.elo]
        else:
            leavers = []
        base = float(np.mean([self.elo[t] for t in leavers])) if leavers else None
        for t in T:
            if t in prevT:
                continue
            if t in prevO:
                d = "up" if league == "BL1" else "down"
                self.moved[(league, season, t)] = d
                self._translate(t, d)
                self.pending[(t, season)] = {"dir": d, "before": self._mean_stats(list(self.recent.get(t, []))), "after": []}
                if t not in self.elo:
                    self.elo[t] = self._default_elo(league)
            elif first_season:
                self.elo[t] = 1500.0 if league == "BL1" else 1500.0 - self.bl2_offset
            else:
                self.moved[(league, season, t)] = "new3"
                self.elo[t] = base if base is not None else self._default_elo(league)
                self._init_new3(t)
                self.pending[(t, season)] = {"dir": "new3", "before": {}, "after": []}
        if T:
            m = float(np.mean([self.elo[t] for t in T]))
            for t in T:
                self.elo[t] = m + (1 - self.elo_regress) * (self.elo[t] - m)
        self.started.add((league, season))

    def side_features(self, league: str, team: str, date: pd.Timestamp, season: int) -> dict:
        st = self.state.get(team, {})
        out = {f"{s}_{k}": st.get(f"{s}_{k}", np.nan) for k in HL for s in STATS}
        out["n"] = st.get("n", 0)
        out["rest"] = (date - self.last_date[team]).days if team in self.last_date else np.nan
        prev = self.teams.get((league, season - 1), set())
        out["promoted"] = float(bool(prev) and team not in prev)
        out["prev_ppg"] = self.ppg.get((league, season - 1, team), np.nan)
        k = self.md.get((league, season, team), 0)
        out["md"] = k + 1
        mv, w = self.moved.get((league, season, team)), float(np.exp(-k / self.move_decay))
        out["up"] = w if mv == "up" else 0.0
        out["down"] = w if mv == "down" else 0.0
        out["new3"] = w if mv == "new3" else 0.0
        if self.cups is not None:
            if self._cup_idx is None:
                self._cup_idx = cup_index(self.cups)
            out.update(cup_features(self._cup_idx, team, date, out["rest"]))
        return out

    def elo_diff(self, home: str, away: str) -> float:
        base = float(np.mean(list(self.elo.values()))) if self.elo else 1500.0
        return (self.elo.get(home, base) + self.elo_hfa - self.elo.get(away, base)) / 400

    def process(self, h: pd.DataFrame) -> pd.DataFrame:
        """h：德甲、德乙两个联赛的已赛比赛（含 league 列）。返回逐场赛前特征（含 league 列）。"""
        h = h.sort_values(["date", "league", "home"], kind="mergesort").reset_index(drop=True)
        seasons = h["date"].map(season_of)
        for (lg, s), g in h.groupby([h["league"], seasons]):
            self.teams[(lg, s)] = set(self.teams.get((lg, s), set())) | set(g["home"]) | set(g["away"])
        rows = []
        for r, s in zip(h.itertuples(index=False), seasons):
            lg = r.league
            if (lg, s) not in self.started:
                self._start_season(lg, s)
            rec = {"date": r.date, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag, "season": s, "league": lg,
                   "elo_d": self.elo_diff(r.home, r.away)}
            for side, t in (("h", r.home), ("a", r.away)):
                for k, v in self.side_features(lg, t, r.date, s).items():
                    rec[f"{side}_{k}"] = v
            rows.append(rec)
            self._update(r, lg, s)
        return pd.DataFrame(rows)

    def _update(self, r, league: str, season: int) -> None:
        g = lambda name: _num(getattr(r, name, None))  # noqa: E731
        ph = 3 if r.hg > r.ag else 1 if r.hg == r.ag else 0
        pa = 3 if r.ag > r.hg else 1 if r.hg == r.ag else 0
        vals = {
            r.home: {"gf": r.hg, "ga": r.ag, "sf": g("hs"), "sa": g("as_"), "tf": g("hst"), "ta": g("ast"), "cf": g("hc"),
                     "ca": g("ac"), "xf": g("hxg"), "xa": g("axg"), "pts": ph},
            r.away: {"gf": r.ag, "ga": r.hg, "sf": g("as_"), "sa": g("hs"), "tf": g("ast"), "ta": g("hst"), "cf": g("ac"),
                     "ca": g("hc"), "xf": g("axg"), "xa": g("hxg"), "pts": pa},
        }
        alpha = {k: 1 - 0.5 ** (1 / v) for k, v in HL.items()}
        for t, v in vals.items():
            clean = {s: _num(x) for s, x in v.items()}
            st = self.state.setdefault(t, {"n": 0})
            for s, x in clean.items():
                if x is None:
                    continue
                for k, a in alpha.items():
                    key = f"{s}_{k}"
                    st[key] = x if key not in st else st[key] + a * (x - st[key])
            st["n"] += 1
            self.last_date[t] = r.date
            self.md[(league, season, t)] = self.md.get((league, season, t), 0) + 1
            self.pts.setdefault((league, season, t), []).append(v["pts"])
            rec = self.recent.setdefault(t, [])
            rec.append(clean)
            if len(rec) > self.trans_n:
                del rec[0]
            p = self.pending.get((t, season))
            if p is not None:
                p["after"].append(clean)
                if len(p["after"]) >= self.trans_n:
                    self.pool[p["dir"]].append((p["before"], self._mean_stats(p["after"])))
                    del self.pending[(t, season)]
        d = self.elo_diff(r.home, r.away)
        e = 1 / (1 + 10 ** (-d))
        w = 1.0 if r.hg > r.ag else 0.5 if r.hg == r.ag else 0.0
        gd = abs(r.hg - r.ag)
        mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        self.elo[r.home] += self.elo_k * mult * (w - e)
        self.elo[r.away] -= self.elo_k * mult * (w - e)

    def upcoming(self, fixtures: list[tuple[str, str, str, pd.Timestamp]],
                 teams: dict[tuple[str, int], set[str]] | None = None) -> pd.DataFrame:
        """未赛比赛的赛前特征。fixtures：(联赛, 主队, 客队, 开球日期)；teams：新赛季刚开始时各联赛的球队名单（可选）。"""
        rows = []
        for lg, home, away, date in fixtures:
            s = season_of(date)
            if (lg, s) not in self.started:
                T = (teams or {}).get((lg, s)) or {x for f in fixtures if f[0] == lg and season_of(f[3]) == s for x in f[1:3]}
                self.teams[(lg, s)] = set(self.teams.get((lg, s), set())) | set(T)
                self._start_season(lg, s)
            rec = {"date": date, "home": home, "away": away, "hg": np.nan, "ag": np.nan, "season": s, "league": lg,
                   "elo_d": self.elo_diff(home, away)}
            for side, t in (("h", home), ("a", away)):
                for k, v in self.side_features(lg, t, date, s).items():
                    rec[f"{side}_{k}"] = v
            rows.append(rec)
        return pd.DataFrame(rows)


OPTIONAL = ("rest_all", "cup_recent", "cup_next", "up", "down", "new3", "eu_recent", "eu_next", "eu_next_ko")


def stack(F: pd.DataFrame) -> pd.DataFrame:
    """每场拆成两行：主队进攻（目标=主队进球）、客队进攻（目标=客队进球）。F 需含 lam_h / lam_a（DC 预期进球）。"""
    parts = []
    for att, dfn, home_flag in (("h", "a", 1), ("a", "h", 0)):
        d = pd.DataFrame({"date": F["date"].to_numpy(), "home": F["home"].to_numpy(), "away": F["away"].to_numpy(),
                          "season": F["season"].to_numpy(), "is_home": home_flag,
                          "y": (F["hg"] if att == "h" else F["ag"]).to_numpy()})
        for k in HL:
            for s in STATS:
                d[f"att_{s}_{k}"] = F[f"{att}_{s}_{k}"].to_numpy()
                d[f"def_{s}_{k}"] = F[f"{dfn}_{s}_{k}"].to_numpy()
        for c in ("n", "rest", "promoted", "prev_ppg", "md") + tuple(c for c in OPTIONAL if f"h_{c}" in F):
            d[f"att_{c}"] = F[f"{att}_{c}"].to_numpy()
            d[f"def_{c}"] = F[f"{dfn}_{c}"].to_numpy()
        d["elo"] = (F["elo_d"] if att == "h" else -F["elo_d"]).to_numpy()
        d["dc_lam"] = (F["lam_h"] if att == "h" else F["lam_a"]).to_numpy()
        d["dc_lam_opp"] = (F["lam_a"] if att == "h" else F["lam_h"]).to_numpy()
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def design(S: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=S.index)
    X["log_dc"] = np.log(S["dc_lam"].clip(lower=0.05))
    X["log_dc_opp"] = np.log(S["dc_lam_opp"].clip(lower=0.05))
    X["elo"] = S["elo"]
    X["is_home"] = S["is_home"]
    for c in [c for c in S.columns if c.startswith(("att_", "def_")) and c.split("_")[-1] in HL]:
        X[c] = S[c]
    for c in ("att_promoted", "def_promoted", "att_prev_ppg", "def_prev_ppg"):
        X[c] = S[c]
    rest = "rest_all" if "att_rest_all" in S else "rest"  # 有德国杯数据时，休息天数把杯赛也算上
    X["att_rest"] = S[f"att_{rest}"].clip(2, 14)
    X["def_rest"] = S[f"def_{rest}"].clip(2, 14)
    for c in ("cup_recent", "cup_next", "up", "down", "new3", "eu_recent", "eu_next", "eu_next_ko"):
        if f"att_{c}" in S:
            X[f"att_{c}"] = S[f"att_{c}"]
            X[f"def_{c}"] = S[f"def_{c}"]
    return X


@dataclass
class GoalGLM:
    alpha: float = 0.1
    max_iter: int = 3000
    cols_: list | None = None
    means_: pd.Series | None = None
    miss_cols_: list | None = None
    center_: pd.Series | None = None
    scale_: pd.Series | None = None
    model_: PoissonRegressor | None = None

    def _prep(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if fit:
            self.cols_ = [c for c in X.columns if X[c].notna().any()]  # 训练期全缺的列（如没有射门数据）不用
            X = X[self.cols_]
            self.means_ = X.mean()
            miss = X.isna()
            self.miss_cols_ = [c for c in X.columns if miss[c].any()]
        else:
            X = X[self.cols_]
        Xi = X.fillna(self.means_)
        for c in self.miss_cols_:
            Xi[f"{c}_na"] = X[c].isna().astype(float)
        if fit:
            self.center_ = Xi.mean()
            self.scale_ = Xi.std().replace(0, 1).fillna(1)
        return (Xi - self.center_) / self.scale_

    def fit(self, S: pd.DataFrame) -> "GoalGLM":
        S = S[S["y"].notna()]
        Z = self._prep(design(S), fit=True)
        self.model_ = PoissonRegressor(alpha=self.alpha, max_iter=self.max_iter).fit(Z, S["y"])
        return self

    def predict(self, S: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._prep(design(S), fit=False))


def glm_lambdas(played: pd.DataFrame, dc_hist: pd.DataFrame, fixtures: list[tuple[str, str, pd.Timestamp]],
                dc_upcoming: dict[tuple[str, str], tuple[float, float]], alpha: float = 0.1,
                train_start: str = "2009-08-01") -> dict[tuple[str, str], tuple[float, float]]:
    """用全部已赛比赛训练，返回未赛比赛的 (λ主, λ客)。

    played：一个联赛的已赛比赛（含技术统计与射门代理 xG）；dc_hist：这些比赛的 DC 滚动预测（date, home, away, lam_h, lam_a）；
    dc_upcoming：未赛比赛的 DC 预期进球（当前拟合的模型给出）。
    """
    fb = FeatureBuilder()
    F = fb.process(played)
    F = F.merge(dc_hist[["date", "home", "away", "lam_h", "lam_a"]], on=["date", "home", "away"], how="left")
    F = F[(F["date"] >= pd.Timestamp(train_start)) & F["lam_h"].notna()]
    glm = GoalGLM(alpha=alpha).fit(stack(F))
    U = fb.upcoming(fixtures)
    U["lam_h"] = [dc_upcoming[(h, a)][0] for h, a in zip(U["home"], U["away"])]
    U["lam_a"] = [dc_upcoming[(h, a)][1] for h, a in zip(U["home"], U["away"])]
    S = stack(U)
    pred = glm.predict(S)
    n = len(U)
    return {(h, a): (float(pred[i]), float(pred[n + i])) for i, (h, a) in enumerate(zip(U["home"], U["away"]))}


DC_CACHE_VERSION = 1
HOLE_DAYS = 400        # 补洞只看最近这么多天（F23：同一天里晚进来的比赛、补赛）
HOLE_MAX_DATES = 10    # 一次运行最多补这么多个日期（每个日期一次拟合，约 1.5 秒）


class DCCacheMismatch(RuntimeError):
    """DC 滚动缓存是用另一组参数算的。不在扫描里当场重建（两个联赛从 2008 年起每周重拟合，要半个多小时，会被 timeout 杀掉、
    而且下次扫描又从头来），而是报错：特征模型这一步失败、退回 DC，F11 会让这些比赛不记账，报告顶部有错误。"""


def dc_fingerprint(params: dict, start: str = "2008-08-01", refit_days: int = 7) -> str:
    """DC 滚动缓存的参数指纹（F23 第 3 行）：半衰期、κ、xG 权重、起始日期、重拟合间隔。"""
    return (f"v{DC_CACHE_VERSION};hl={float(params['half_life_days']):g};k={float(params['kappa']):g};"
            f"xg={float(params['xg_weight']):g};start={start};step={int(refit_days)}")


def dc_history(hist: pd.DataFrame, league: str, cache: "Path", params: dict, now: pd.Timestamp,
               start: str = "2008-08-01") -> pd.DataFrame:
    """DC 模型对历史比赛的滚动预测（每周重拟合，只用当时之前的数据）。结果缓存，之后每次只补新比赛。

    F23 第 3 行：
    - 缓存文件多一列 fp（参数指纹）。指纹和现在的参数不一致 → 抛 DCCacheMismatch（见类的说明；重建方法见 README）。
      12-21 以前的旧文件没有这一列，当作和现在的参数一致（它就是用现在的参数算的），下次写盘时补上指纹。
    - 除了「历史里比缓存最后日期更新的比赛」，再补「历史里有、缓存里没有」的比赛（同一天里晚进来的、补赛），
      只补最近 HOLE_DAYS 天、一次最多 HOLE_MAX_DATES 个日期；已经缓存的预测一格不动。"""
    from pathlib import Path

    from ..backtest.walkforward import walk_forward
    from ..iosafe import atomic_to_csv

    cache = Path(cache)
    fp = dc_fingerprint(params, start)
    old = pd.read_csv(cache, parse_dates=["date"]) if cache.exists() else pd.DataFrame()
    if not old.empty and "fp" in old.columns:
        got = set(old["fp"].dropna().astype(str))
        if got and got != {fp}:
            raise DCCacheMismatch(f"{cache.name} 的参数指纹 {sorted(got)} 和现在的 {fp} 不一致：模型参数改过。"
                                  f"请在定时扫描之外删掉这个文件、跑一次比赛日脚本重建（约 20 分钟 / 联赛）")
    keep = ["date", "home", "away", "lam_h", "lam_a", "rho"]
    last = old["date"].max() if not old.empty else pd.Timestamp(start) - pd.Timedelta(days=1)
    H = hist[hist["league"] == league]
    played_max = H.loc[H["date"] < now, "date"].max()
    parts, changed = [], False
    if pd.notna(played_max) and played_max > last:
        new = walk_forward(hist, league, last + pd.Timedelta(days=1), now, 7, params["half_life_days"], params["kappa"],
                           params["xg_weight"])
        if not new.empty:
            parts.append(new[keep])
            changed = True
    if not old.empty:   # 补洞：历史里有、缓存里没有、日期不晚于缓存最后一天的比赛
        have = set(zip(old["date"], old["home"], old["away"]))
        recent = H[(H["date"] <= last) & (H["date"] < now) & (H["date"] >= max(pd.Timestamp(start), now - pd.Timedelta(days=HOLE_DAYS)))]
        holes = recent[[(d, h, a) not in have for d, h, a in zip(recent["date"], recent["home"], recent["away"])]]
        for d in sorted(holes["date"].unique())[:HOLE_MAX_DATES]:
            d = pd.Timestamp(d)
            w = walk_forward(hist, league, d, d, 7, params["half_life_days"], params["kappa"], params["xg_weight"])
            if w.empty:
                continue
            want = holes[holes["date"] == d][["date", "home", "away"]]
            w = w.merge(want, on=["date", "home", "away"])
            if not w.empty:
                parts.append(w[keep])
                changed = True
    if changed:
        base = old[keep] if not old.empty else None
        old = pd.concat([base] + parts, ignore_index=True).drop_duplicates(["date", "home", "away"], keep="first")
        old["fp"] = fp                       # 已有的行原样在前（值和顺序都不动），新算的追加在后
        atomic_to_csv(old, cache, index=False, float_format="%.5f")
    return old
