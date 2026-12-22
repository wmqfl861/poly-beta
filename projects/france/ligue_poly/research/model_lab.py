"""模型实验台：逐周前推（walk-forward）产生纯模型预测，和博彩价比准确度，并模拟在 Polymarket 上下注。

- 预测完全来自模型（不看当场赔率）；博彩去水价只用来：①比较 log loss；②近似 Polymarket 的成交价。
- Polymarket 价格近似：开盘/收盘去水公平价 + 半个买卖价差（默认 0.5 分）+ 吃单手续费 0.05·a·(1−a)。
  实测 2026-12 Polymarket 中间价与 Pinnacle 去水价平均只差约 0.6 个百分点，所以这是合理的代理。
- "开盘"是 football-data 在赛前 1–3 天采集的价格（周末比赛约周五），"收盘"是开球时的价格。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ..model.cards import RedCardParams, discipline_table, match_red_probs, red_card_mixture_matrix
from ..model.dixon_coles import effective_goals, fit_dixon_coles, newcomer_priors, team_origins
from ..model.market_blend import devig_power
from ..model.core import CoreSpec, fit_core
from ..model.markets import MarketPricer, score_matrix

MAX_GOALS = 10


# ---------------------------------------------------------------- 市场公平价
def _devig(vals) -> list[float]:
    v = [float(x) if x is not None and pd.notna(x) else np.nan for x in vals]
    if any(not np.isfinite(x) or x <= 1.0 for x in v):
        return [np.nan] * len(v)
    return list(devig_power(v))


def add_market_fair(df: pd.DataFrame) -> pd.DataFrame:
    """加上开/收盘的去水公平价：胜平负、大 2.5、亚盘主队（主队让球线 = ah_line_*）。"""
    out = df.copy()
    for pre in ("open", "close"):
        x = np.array([_devig(r) for r in out[[f"{pre}_h", f"{pre}_d", f"{pre}_a"]].to_numpy()])
        out[f"{pre}_ph"], out[f"{pre}_pd"], out[f"{pre}_pa"] = x[:, 0], x[:, 1], x[:, 2]
        o = np.array([_devig(r) for r in out[[f"{pre}_o25", f"{pre}_u25"]].to_numpy()])
        out[f"{pre}_po25"] = o[:, 0]
        a = np.array([_devig(r) for r in out[[f"{pre}_ahh", f"{pre}_aha"]].to_numpy()])
        out[f"{pre}_pahh"] = a[:, 0]
    return out


# ---------------------------------------------------------------- 预测器
@dataclass
class Forecast:
    lam: float
    mu: float
    rho: float
    matrix: np.ndarray | None = None  # 有红牌混合等时直接给矩阵


FitFn = Callable[[pd.DataFrame, str, pd.Timestamp], Callable[[str, str], Forecast]]


@dataclass
class DCSpec:
    """生产版统计核心（Dixon-Coles + 时间衰减 + 岭惩罚 + 有效进球 + 红牌混合）的可调版本。"""
    xi: float = 0.003
    ridge: float = 1.0
    omega: float = 0.5
    sot_weight: float = 0.7
    window_days: int = 1100
    use_red: bool = True
    red: RedCardParams = field(default_factory=RedCardParams)
    eff_fn: Callable | None = None  # 自定义"有效进球"：f(df_league) -> (heff, aeff)

    def fit(self, hist: pd.DataFrame, league: str, ref: pd.Timestamp):
        lg = hist[hist["league"] == league].copy()
        if self.eff_fn is not None:
            lg["heff"], lg["aeff"] = self.eff_fn(lg)
        else:
            xg_h = lg["hxg"] if "hxg" in lg and lg["hxg"].notna().any() else None
            xg_a = lg["axg"] if "axg" in lg and lg["axg"].notna().any() else None
            lg["heff"] = effective_goals(lg["hg"], xg_h, lg.get("hst"), self.omega, self.sot_weight)
            lg["aeff"] = effective_goals(lg["ag"], xg_a, lg.get("ast"), self.omega, self.sot_weight)
        season = ref.year if ref.month >= 7 else ref.year - 1
        priors = newcomer_priors(hist)
        origins = team_origins(hist_with_fixtures(hist, ref), league, season)
        pm = {t: priors.get((league, o), (0.0, 0.0)) for t, o in origins.items()}
        params = fit_dixon_coles(lg, ref, league, xi=self.xi, ridge=self.ridge, window_days=self.window_days,
                                 prior_means=pm, heff_col="heff", aeff_col="aeff")
        disc = discipline_table(lg, ref, params=self.red) if self.use_red else ({}, 0.0, 0.0)

        def predict(home: str, away: str) -> Forecast:
            lam, mu = params.expected_goals(home, away)
            if self.use_red and disc[0]:
                ph, pa = match_red_probs(home, away, disc[0], disc[1])
                P = red_card_mixture_matrix(lam, mu, params.rho, ph, pa, 1 - math.exp(-disc[1]), self.red, MAX_GOALS)
                return Forecast(lam, mu, params.rho, P)
            return Forecast(lam, mu, params.rho)

        predict.params = params
        return predict


_FIXTURES: pd.DataFrame | None = None


def hist_with_fixtures(hist: pd.DataFrame, ref: pd.Timestamp) -> pd.DataFrame:
    """确定"本赛季有哪些球队"时允许看本赛季的赛程（赛程赛前就公布，不算未来信息）。"""
    if _FIXTURES is None:
        return hist
    season = ref.year if ref.month >= 7 else ref.year - 1
    fx = _FIXTURES[_FIXTURES["season"] == season]
    return pd.concat([hist, fx[~fx.index.isin(hist.index)]], ignore_index=False)


def set_fixtures(all_matches: pd.DataFrame) -> None:
    global _FIXTURES
    _FIXTURES = all_matches[["league", "season", "date", "home", "away"]].assign(hg=np.nan, ag=np.nan)


# ---------------------------------------------------------------- 逐周前推
def walk_forward(all_hist: pd.DataFrame, league: str, start, end, fit: FitFn, refit_days: int = 7,
                 progress: bool = False) -> pd.DataFrame:
    """每 refit_days 天用当时之前的全部比赛（所有联赛）重新拟合，预测这段时间内 league 的比赛。"""
    played = all_hist.dropna(subset=["hg", "ag"]).sort_values("date")
    set_fixtures(all_hist)
    lg = played[played["league"] == league]
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    d = start
    while d < end:
        nxt = min(d + pd.Timedelta(days=refit_days), end)
        test = lg[(lg["date"] >= d) & (lg["date"] < nxt)]
        if test.empty:
            d = nxt
            continue
        train = played[played["date"] < d]
        try:
            pred = fit(train, league, d)
        except ValueError:
            d = nxt
            continue
        for idx, m in test.iterrows():
            f = pred(m["home"], m["away"])
            P = f.matrix if f.matrix is not None else score_matrix(f.lam, f.mu, f.rho, MAX_GOALS)
            rows.append({"idx": idx, **_probs(P, m), "lam": f.lam, "mu": f.mu, "rho": f.rho})
        if progress:
            print(league, d.date(), len(rows), flush=True)
        d = nxt
    out = pd.DataFrame(rows).set_index("idx")
    keep = [c for c in all_hist.columns if c not in out.columns]
    return all_hist.loc[out.index, keep].join(out)


def _probs(P: np.ndarray, m) -> dict:
    pr = MarketPricer(P)
    out = {"p_h": pr.home_win, "p_d": pr.draw, "p_a": pr.away_win, "p_o25": pr.total_over(2.5),
           "p_btts": pr.btts_yes}
    for pre in ("open", "close"):
        line = m.get(f"ah_line_{pre}")
        if line is not None and pd.notna(line):
            out[f"p_ahh_{pre}"] = ah_fair_home(P, float(line))
    return out


def ah_fair_home(P: np.ndarray, line: float) -> float:
    """亚盘主队（主队让球线 line，如 -0.75）的"公平赢率"：赢/(赢+输)，半赢半输按一半计。"""
    n = P.shape[0]
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    margin = (i - j).astype(float)

    def one(l):
        r = margin + l
        return float(P[r > 1e-9].sum()), float(P[r < -1e-9].sum())

    frac = round(line * 4) % 2  # 四分之一盘：拆成两个半注
    if frac:
        w1, l1 = one(line - 0.25)
        w2, l2 = one(line + 0.25)
        win, lose = (w1 + w2) / 2, (l1 + l2) / 2
    else:
        win, lose = one(line)
    return win / max(win + lose, 1e-12)


# ---------------------------------------------------------------- 准确度
def _ll(p):
    return -np.log(np.clip(np.asarray(p, dtype=float), 1e-12, 1))


def outcome_index(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["hg"] > df["ag"], 0, np.where(df["hg"] == df["ag"], 1, 2))


def accuracy(bt: pd.DataFrame) -> dict:
    """同一批比赛上：模型 vs 开盘 vs 收盘 的 log loss（胜平负、大 2.5）。"""
    out = {}
    y = outcome_index(bt)
    ok = bt[["open_ph", "close_ph"]].notna().all(axis=1).to_numpy()
    sub, ys = bt[ok], y[ok]
    r = np.arange(len(sub))
    res = {"n": int(ok.sum())}
    for name, cols in (("model", ["p_h", "p_d", "p_a"]), ("open", ["open_ph", "open_pd", "open_pa"]),
                       ("close", ["close_ph", "close_pd", "close_pa"])):
        P = sub[cols].to_numpy(dtype=float)
        res[name] = round(float(_ll(P[r, ys]).mean()), 4)
    out["1x2"] = res
    over = (bt["hg"] + bt["ag"] > 2.5).to_numpy()
    ok = bt[["open_po25", "close_po25"]].notna().all(axis=1).to_numpy()
    res = {"n": int(ok.sum())}
    for name, col in (("model", "p_o25"), ("open", "open_po25"), ("close", "close_po25")):
        p = bt.loc[ok, col].to_numpy(dtype=float)
        res[name] = round(float(_ll(np.where(over[ok], p, 1 - p)).mean()), 4)
    out["ou25"] = res
    return out


# ---------------------------------------------------------------- 下注模拟
def polymarket_cost(fair: np.ndarray, half_spread: float = 0.005, fee_rate: float = 0.05) -> np.ndarray:
    """half_spread 可以是标量或与 fair 等长的数组（按盘口分别设置，见 bet_table）。"""
    a = np.clip(np.asarray(fair, dtype=float) + np.asarray(half_spread, dtype=float), 0.01, 0.99)
    return a + fee_rate * a * (1 - a)


# bet_table 的盘口组 → config 里 backtest.half_spread 的键
HALF_SPREAD_KEYS = {"1x2": "1x2", "ou25": "total", "ah": "ah"}


def entry_source_class(src) -> str:
    """赔率列名（football-data 的 PSH、BFEH、AvgH、P>2.5、PAHH……）→ 入场价来源类别。

    football-data 在 Pinnacle 缺失时逐行退到 Betfair 交易所价或均价（2026-27 起全部是 BFE）：法乙"flagged CLV 为正"
    就来自 Betfair 交易所赛前薄价（审计 P0-6），所以 CLV 只该在 Pinnacle 入场价的行上看。"""
    s = str(src or "")
    if s.startswith(("PS", "P>", "P<", "PAH", "PC")):
        return "pinnacle"
    if s.startswith("BFE"):
        return "betfair_ex"
    if s.startswith("Avg"):
        return "average"
    if s.startswith("B365"):
        return "bet365"
    return "unknown"


def bet_table(bt: pd.DataFrame, at: str = "open", half_spread: float | dict = 0.005) -> pd.DataFrame:
    """把每场展开成可下注的二元份额：胜平负 Yes/No、大/小 2.5、亚盘半球线（±0.5/±1.5/±2.5）主/客。

    每行：模型概率、在 at（open/close）时的 Polymarket 近似成本、收盘公平价（算 CLV）、是否赢、
    入场价来源 entry_src（该盘口在 at 时所用的赔率列，如 PSH / BFEH；没有来源列时为空）。
    half_spread：标量，或按盘口组的字典 {"1x2": …, "ou25": …, "ah": …}（缺的组用 0.005）。
    """
    y = outcome_index(bt)
    tot = (bt["hg"] + bt["ag"]).to_numpy()
    margin = (bt["hg"] - bt["ag"]).to_numpy()
    rows = []

    def src_of(col):
        c = f"{at}_{col}_src"
        return bt[c].to_numpy(dtype=object) if c in bt else np.full(len(bt), None, dtype=object)

    def add(group, label, p_model, fair_at, fair_close, won, src):
        rows.append(pd.DataFrame({"idx": bt.index, "group": group, "label": label, "p": p_model,
                                  "fair": fair_at, "fair_close": fair_close, "won": won, "entry_src": src}))

    for k, (lab, pc) in enumerate((("home", "h"), ("draw", "d"), ("away", "a"))):
        p = bt[f"p_{pc}"].to_numpy(dtype=float)
        fa, fc = bt[f"{at}_p{pc}"].to_numpy(dtype=float), bt[f"close_p{pc}"].to_numpy(dtype=float)
        add("1x2", f"{lab}_yes", p, fa, fc, y == k, src_of("h"))
        add("1x2", f"{lab}_no", 1 - p, 1 - fa, 1 - fc, y != k, src_of("h"))
    p = bt["p_o25"].to_numpy(dtype=float)
    fa, fc = bt[f"{at}_po25"].to_numpy(dtype=float), bt["close_po25"].to_numpy(dtype=float)
    add("ou25", "over", p, fa, fc, tot > 2.5, src_of("o25"))
    add("ou25", "under", 1 - p, 1 - fa, 1 - fc, tot < 2.5, src_of("o25"))
    if f"p_ahh_{at}" in bt:
        line = bt[f"ah_line_{at}"].to_numpy(dtype=float)
        half = np.isfinite(line) & (np.abs(np.abs(np.mod(line, 1)) - 0.5) < 1e-9)
        p = np.where(half, bt[f"p_ahh_{at}"].to_numpy(dtype=float), np.nan)
        fa = np.where(half, bt[f"{at}_pahh"].to_numpy(dtype=float), np.nan)
        same_line = half & (bt["ah_line_close"].to_numpy(dtype=float) == line)
        fc = np.where(same_line, bt["close_pahh"].to_numpy(dtype=float), np.nan)
        won_h = margin + line > 0
        add("ah", "home", p, fa, fc, won_h, src_of("ahh"))
        add("ah", "away", 1 - p, 1 - fa, 1 - fc, ~won_h, src_of("ahh"))
    t = pd.concat(rows, ignore_index=True)
    t = t[np.isfinite(t["p"]) & np.isfinite(t["fair"])].copy()
    if isinstance(half_spread, dict):
        hs = t["group"].map(lambda g: float(half_spread.get(g, 0.005))).to_numpy(dtype=float)
    else:
        hs = float(half_spread)
    t["cost"] = polymarket_cost(t["fair"], hs)
    t["edge"] = t["p"] - t["cost"]
    t["ev"] = t["p"] / t["cost"] - 1
    t["pnl"] = np.where(t["won"], 1 / t["cost"] - 1, -1.0)
    t["clv"] = t["fair_close"] / t["cost"] - 1
    t["div"] = t["p"] - t["fair"]
    return t


def select_bets(t: pd.DataFrame, min_edge: float = 0.03, min_ev: float = 0.05, one_per_group: bool = True,
                max_cost: float = 0.95, min_prob: float = 0.0, max_prob: float = 1.0) -> pd.DataFrame:
    """按我方模型概率选注：优势与期望收益都用模型概率 p 计算；只保留 p ∈ [min_prob, max_prob]。"""
    s = t[(t["edge"] >= min_edge) & (t["ev"] >= min_ev) & (t["cost"] <= max_cost)
          & (t["p"] >= min_prob - 1e-9) & (t["p"] <= max_prob + 1e-9)]
    if one_per_group and len(s):
        s = s.sort_values("ev", ascending=False).groupby(["idx", "group"]).head(1)
    return s


def bet_stats(s: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    if s.empty:
        return {"bets": 0}
    rng = np.random.default_rng(seed)
    by = s.groupby("idx")["pnl"].agg(["sum", "count"])
    sums, cnts = by["sum"].to_numpy(), by["count"].to_numpy()
    k = len(by)
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, k, k)
        boots.append(sums[ix].sum() / cnts[ix].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    clv = s["clv"].dropna()
    return {"bets": int(len(s)), "hit_rate": round(float(s["won"].mean()), 3),
            "exp_hit_model": round(float(s["p"].mean()), 3), "exp_hit_market": round(float(s["fair"].mean()), 3),
            "avg_cost": round(float(s["cost"].mean()), 3), "roi": round(float(s["pnl"].mean()), 4),
            "roi_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "clv": round(float(clv.mean()), 4) if len(clv) else None,
            "clv_pos": round(float((clv > 0).mean()), 3) if len(clv) else None}


def betting_report(bt: pd.DataFrame, at: str = "open", thresholds=(0.0, 0.02, 0.03, 0.05, 0.08),
                   groups=("1x2", "ou25", "ah"), band: tuple = (0.0, 1.0)) -> pd.DataFrame:
    """band = 只保留我方模型概率在 [lo, hi] 之间的注（例如 (0.35, 0.65)）。"""
    t = bet_table(bt, at)
    rows = []
    for g in ("all",) + tuple(groups):
        tg = t if g == "all" else t[t["group"] == g]
        for th in thresholds:
            st = bet_stats(select_bets(tg, min_edge=th, min_ev=max(th, 0.0) * 1.5 if th > 0 else 0.0,
                                       min_prob=band[0], max_prob=band[1]))
            rows.append({"at": at, "group": g, "min_edge": th, **st})
    return pd.DataFrame(rows)


def band_report(bt: pd.DataFrame, at: str = "open", bands=((0.0, 1.0), (0.35, 0.65)), min_edge: float = 0.03,
                min_ev: float = 0.05, groups=("1x2", "ou25", "ah")) -> pd.DataFrame:
    """同一条下注规则（默认 = 正式配置：优势 ≥ 3 个百分点且 EV ≥ 5%）在不同"我方概率区间"下的结果。"""
    t = bet_table(bt, at)
    rows = []
    for lo, hi in bands:
        for g in ("all",) + tuple(groups):
            tg = t if g == "all" else t[t["group"] == g]
            st = bet_stats(select_bets(tg, min_edge=min_edge, min_ev=min_ev, min_prob=lo, max_prob=hi))
            rows.append({"at": at, "band": f"{lo:.0%}-{hi:.0%}", "group": g, **st})
    return pd.DataFrame(rows)


def divergence_quantiles(bt: pd.DataFrame, at: str = "close") -> dict:
    """模型与市场的分歧分布（概率点），用来定"差距过大"的标注门槛。"""
    t = bet_table(bt, at)
    t = t[t["label"].isin(["home_yes", "draw_yes", "away_yes", "over"])]
    a = t["div"].abs()
    return {"n": int(len(a)), "mean_abs": round(float(a.mean()), 4),
            **{f"q{int(q * 100)}": round(float(a.quantile(q)), 4) for q in (0.5, 0.8, 0.9, 0.95, 0.99)}}


# ---------------------------------------------------------------- 改进版统计核心（实验）
from ..model.core import proxy_goals  # noqa: E402,F401  （已移到 model/core.py）


@dataclass
class DC2Spec:
    """实验版：多代理有效进球 + 近期进球水平校准 + 升降级球队评级延续 + 可调衰减/岭惩罚。"""
    xi: float = 0.003
    ridge: float = 1.0
    window_days: int = 1100
    weights: dict = field(default_factory=lambda: {"goals": 0.3, "sot": 0.7})
    conv_half_life: float = 365.0
    level_half_life: float | None = None  # 近期进球水平校准的半衰期（天）；None = 不校准
    carry_beta: float = 0.0  # 升降级球队：先验 = 通用先验 + β ×（在原联赛的评级 − 同批升降级球队平均）
    value_beta: tuple = (0.0, 0.0)  # 身价先验：攻/防先验均值 = β × 相对 log 身价（0 = 不用）
    values: pd.DataFrame | None = field(default=None, repr=False)  # 月度身价表：date, team, value, n_players
    value_min_players: int = 12
    use_red: bool = True
    red: RedCardParams = field(default_factory=RedCardParams)
    _carry_cache: dict = field(default_factory=dict, repr=False)

    def core_spec(self) -> CoreSpec:
        return CoreSpec(weights=dict(self.weights), xi=self.xi, ridge=self.ridge, window_days=self.window_days,
                        conv_half_life=self.conv_half_life, level_half_life=self.level_half_life,
                        value_beta=tuple(self.value_beta))

    def _fit_league(self, hist, league, ref, prior_means, value_rel=None):
        lg = hist[hist["league"] == league]
        params = fit_core(self.core_spec(), lg, ref, league, prior_means=prior_means, value_rel=value_rel)
        win = lg[(lg["date"] < ref) & (lg["date"] >= ref - pd.Timedelta(days=self.window_days))]
        return params, win

    def _carry_priors(self, hist, league, season, generic: dict, origins: dict) -> dict:
        """升降级球队的先验均值：用它上赛季在另一个联赛的评级区分强弱。"""
        out = {t: generic.get((league, o), (0.0, 0.0)) for t, o in origins.items()}
        if self.carry_beta <= 0 or not origins:
            return out
        other = "F2" if league == "F1" else "F1"
        key = (other, season)
        if key not in self._carry_cache:
            start = pd.Timestamp(f"{season}-07-15")
            try:
                params, _ = self._fit_league(hist[hist["date"] < start], other, start, {})
                self._carry_cache[key] = params
            except ValueError:
                self._carry_cache[key] = None
        po = self._carry_cache[key]
        if po is None:
            return out
        want = "from_below" if league == "F1" else "from_above"
        movers = [t for t, o in origins.items() if o == want and po.has_team(t)]
        if not movers:
            return out
        ra = np.array([po.team_rating(t)[0] for t in movers])
        rd = np.array([po.team_rating(t)[1] for t in movers])
        for t, a, d in zip(movers, ra, rd):
            a0, d0 = out[t]
            out[t] = (a0 + self.carry_beta * (a - ra.mean()), d0 + self.carry_beta * (d - rd.mean()))
        return out

    def _value_rel(self, hist, league, season, ref) -> dict:
        """本赛季该联赛各队（有身价的）相对 log 身价。"""
        if self.values is None or not any(self.value_beta):
            return {}
        hf = hist_with_fixtures(hist, ref)
        cur = hf[(hf["league"] == league) & (hf["season"] == season)]
        teams = set(cur["home"]) | set(cur["away"])
        month = pd.Timestamp(ref.year, ref.month, 1)
        v = self.values[(self.values["date"] == month) & self.values["team"].isin(teams)
                        & (self.values["n_players"] >= self.value_min_players)]
        if len(v) < 6:
            return {}
        lv = np.log(v["value"].clip(lower=1e5).to_numpy(float))
        return dict(zip(v["team"], lv - lv.mean()))

    def fit(self, hist: pd.DataFrame, league: str, ref: pd.Timestamp):
        season = ref.year if ref.month >= 7 else ref.year - 1
        generic = newcomer_priors(hist)
        origins = team_origins(hist_with_fixtures(hist, ref), league, season)
        pm = self._carry_priors(hist, league, season, generic, origins)
        # 有身价的球队（含升班马）先验改为身价先验；没有身价的保留原先验（升班马通用先验或 0）
        params, lg = self._fit_league(hist, league, ref, pm, self._value_rel(hist, league, season, ref))
        disc = discipline_table(lg, ref, params=self.red) if self.use_red else ({}, 0.0, 0.0)

        def predict(home: str, away: str) -> Forecast:
            for t in (home, away):
                if not params.has_team(t) and t not in params.prior_means:
                    o = "from_above" if league == "F2" and t in _prev_teams(hist, "F1", season) else "from_below"
                    params.prior_means[t] = generic.get((league, o), (0.0, 0.0))
            lam, mu = params.expected_goals(home, away)
            if self.use_red and disc[0]:
                ph, pa = match_red_probs(home, away, disc[0], disc[1])
                P = red_card_mixture_matrix(lam, mu, params.rho, ph, pa, 1 - math.exp(-disc[1]), self.red, MAX_GOALS)
                return Forecast(lam, mu, params.rho, P)
            return Forecast(lam, mu, params.rho)

        predict.params = params
        return predict


def _prev_teams(hist, league, season):
    p = hist[(hist["league"] == league) & (hist["season"] == season - 1)]
    return set(p["home"]) | set(p["away"])


@dataclass
class SplitSpec:
    """强弱与总进球分开估计：胜负差（λ/μ 的比）来自"真实进球"为主的模型，总进球（λ+μ）来自射门类代理为主的模型。

    回测（2016-22 开发期）：胜平负的 log loss 用真实进球最好（终结能力是可持续的球队特质），
    大小球用射正/射门/角球代理明显更好（机会数量比进球更稳定）。
    """
    sup: DC2Spec
    tot: DC2Spec
    use_red: bool = True
    red: RedCardParams = field(default_factory=RedCardParams)

    def fit(self, hist: pd.DataFrame, league: str, ref: pd.Timestamp):
        self.sup.use_red = self.tot.use_red = False
        ps = self.sup.fit(hist, league, ref)
        pt = self.tot.fit(hist, league, ref)
        lg = hist[(hist["league"] == league) & (hist["date"] < ref)]
        disc = discipline_table(lg, ref, params=self.red) if self.use_red else ({}, 0.0, 0.0)

        def predict(home: str, away: str) -> Forecast:
            fs, ft = ps(home, away), pt(home, away)
            s = math.log(fs.lam / fs.mu)
            T = ft.lam + ft.mu
            mu = T / (1 + math.exp(s))
            lam = T - mu
            rho = fs.rho
            if self.use_red and disc[0]:
                ph, pa = match_red_probs(home, away, disc[0], disc[1])
                P = red_card_mixture_matrix(lam, mu, rho, ph, pa, 1 - math.exp(-disc[1]), self.red, MAX_GOALS)
                return Forecast(lam, mu, rho, P)
            return Forecast(lam, mu, rho)

        predict.params = (ps.params, pt.params)
        return predict
