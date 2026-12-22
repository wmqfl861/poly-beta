"""模拟联赛数据：用来测试与演示（真实数据接入前先验证整条流水线）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .markets import one_x_two
from .scoreline import score_matrix


def round_robin(n: int) -> list[list[tuple[int, int]]]:
    """圆圈法双循环赛程：返回每轮的 (主, 客) 列表。"""
    teams = list(range(n))
    rounds = []
    for r in range(n - 1):
        pairs = []
        for k in range(n // 2):
            a, b = teams[k], teams[n - 1 - k]
            pairs.append((a, b) if (r + k) % 2 == 0 else (b, a))
        rounds.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds + [[(b, a) for a, b in rd] for rd in rounds]


def simulate_league(
    n_teams: int = 20,
    n_seasons: int = 3,
    seed: int = 7,
    base: float = 0.10,
    home_adv: float = 0.25,
    rho: float = -0.08,
    att_sd: float = 0.25,
    def_sd: float = 0.22,
    drift_sd: float = 0.08,
    start: str = "2023-08-19",
    league: str = "SIM",
    xg_shape: float = 6.0,
    team_prefix: str = "T",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"{team_prefix}{k:02d}" for k in range(n_teams)]
    att = rng.normal(0, att_sd, n_teams)
    dfn = rng.normal(0, def_sd, n_teams)
    att -= att.mean()
    dfn -= dfn.mean()
    schedule = round_robin(n_teams)
    rows = []
    day0 = pd.Timestamp(start)
    for s in range(n_seasons):
        season_start = day0 + pd.Timedelta(days=365 * s)
        for r, pairs in enumerate(schedule):
            step = drift_sd / np.sqrt(len(schedule))
            att += rng.normal(0, step, n_teams)
            dfn += rng.normal(0, step, n_teams)
            date = season_start + pd.Timedelta(days=7 * r)
            for h, a in pairs:
                lam = float(np.exp(base + home_adv + att[h] + dfn[a]))
                mu = float(np.exp(base + att[a] + dfn[h]))
                P = score_matrix(lam, mu, rho, max_goals=10)
                idx = rng.choice(P.size, p=P.ravel())
                hg, ag = divmod(idx, P.shape[1])
                ph, pdr, pa = one_x_two(P)
                rows.append(
                    {
                        "date": date,
                        "season": s,
                        "rho": rho,
                        "league": league,
                        "home": teams[h],
                        "away": teams[a],
                        "hg": int(hg),
                        "ag": int(ag),
                        "hxg": float(rng.gamma(xg_shape, lam / xg_shape)),
                        "axg": float(rng.gamma(xg_shape, mu / xg_shape)),
                        "true_lam": lam,
                        "true_mu": mu,
                        "true_ph": ph,
                        "true_pd": pdr,
                        "true_pa": pa,
                    }
                )
    return pd.DataFrame(rows)


def _noisy_probs(p: np.ndarray, sd: float, rng: np.random.Generator) -> np.ndarray:
    z = np.log(np.clip(p, 1e-6, None)) + rng.normal(0.0, sd, size=p.shape)
    q = np.exp(z)
    return q / q.sum()


def to_football_data(
    sim: pd.DataFrame,
    div: str,
    seed: int = 0,
    open_sd: float = 0.10,
    close_sd: float = 0.03,
    margin: float = 0.03,
    short_year_rows: int = 5,
) -> pd.DataFrame:
    """把模拟比赛写成 football-data.co.uk 的列格式（含 Pinnacle 开盘 / 收盘赔率、射门、红黄牌）。

    开盘赔率 = 真实概率加较大噪声，收盘赔率 = 真实概率加较小噪声，模拟“越临近开球越准”。
    前 short_year_rows 行用 dd/mm/yy 日期格式，用来测试混合日期解析。
    """
    from .markets import Market, fair_value  # 避免循环引用

    rng = np.random.default_rng(seed)
    out = []
    for k, r in enumerate(sim.itertuples(index=False)):
        p_true = np.array([r.true_ph, r.true_pd, r.true_pa])
        q_open = _noisy_probs(p_true, open_sd, rng)
        q_close = _noisy_probs(p_true, close_sd, rng)
        P = score_matrix(r.true_lam, r.true_mu, getattr(r, "rho", -0.08), max_goals=10)
        p_over = fair_value(P, Market("total", 2.5))
        po_open = _noisy_probs(np.array([p_over, 1 - p_over]), open_sd, rng)
        po_close = _noisy_probs(np.array([p_over, 1 - p_over]), close_sd, rng)
        hsot, asot = rng.poisson(3.0 * r.true_lam), rng.poisson(3.0 * r.true_mu)
        hoff, aoff = rng.poisson(5.5 * r.true_lam), rng.poisson(5.5 * r.true_mu)
        fmt = "%d/%m/%y" if k < short_year_rows else "%d/%m/%Y"
        res = "H" if r.hg > r.ag else ("D" if r.hg == r.ag else "A")
        odds = lambda q: np.round(1.0 / (q * (1.0 + margin)), 2)  # noqa: E731
        oh, od, oa = odds(q_open)
        ch, cd, ca = odds(q_close)
        oo, ou = odds(po_open)
        co, cu = odds(po_close)
        out.append(
            {
                "Div": div, "Date": pd.Timestamp(r.date).strftime(fmt), "Time": "15:00",
                "HomeTeam": r.home, "AwayTeam": r.away, "FTHG": r.hg, "FTAG": r.ag, "FTR": res,
                "HS": hsot + hoff, "AS": asot + aoff, "HST": hsot, "AST": asot,
                "HY": rng.poisson(2.2), "AY": rng.poisson(2.4), "HR": int(rng.random() < 0.06), "AR": int(rng.random() < 0.07),
                "PSH": oh, "PSD": od, "PSA": oa, "PSCH": ch, "PSCD": cd, "PSCA": ca,
                "P>2.5": oo, "P<2.5": ou, "PC>2.5": co, "PC<2.5": cu,
            }
        )
    return pd.DataFrame(out)
