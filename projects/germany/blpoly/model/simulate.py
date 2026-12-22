"""合成联赛数据：用于单元测试和离线演示（无需任何网络与 key）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .score_matrix import sample_scores, score_matrix


def round_robin(teams: list[str]) -> list[list[tuple[str, str]]]:
    """圆圈法生成双循环赛程，返回按轮次排列的 (主, 客) 列表。"""
    ts = list(teams)
    if len(ts) % 2:
        ts.append(None)  # type: ignore[arg-type]
    n = len(ts)
    first_half = []
    for rnd in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = ts[i], ts[n - 1 - i]
            if a is None or b is None:
                continue
            pairs.append((a, b) if (rnd + i) % 2 == 0 else (b, a))
        first_half.append(pairs)
        ts = [ts[0]] + [ts[-1]] + ts[1:-1]
    second_half = [[(b, a) for a, b in rnd] for rnd in first_half]
    return first_half + second_half


def simulate_league(
    n_teams: int = 18,
    seasons: int = 3,
    start: str = "2023-08-18",
    mu: float = 0.33,
    home_adv: float = 0.22,
    sd: float = 0.28,
    rho: float = -0.08,
    seed: int = 0,
    prefix: str = "Team",
    league: str = "SIM",
) -> tuple[pd.DataFrame, dict]:
    """生成若干赛季的比赛，含进球、xG、射门、黄红牌。返回 (比赛表, 真实参数)。"""
    rng = np.random.default_rng(seed)
    teams = [f"{prefix}{k:02d}" for k in range(n_teams)]
    attack = rng.normal(0, sd, n_teams)
    defence = rng.normal(0, sd, n_teams)
    attack -= attack.mean()
    defence -= defence.mean()
    idx = {t: k for k, t in enumerate(teams)}
    rows = []
    day0 = pd.Timestamp(start)
    for s in range(seasons):
        season_start = day0 + pd.DateOffset(years=s)
        for rnd, pairs in enumerate(round_robin(teams)):
            date = season_start + pd.Timedelta(days=7 * rnd + (0 if rnd < 17 else 21))
            for h, a in pairs:
                lh = float(np.exp(mu + home_adv + attack[idx[h]] - defence[idx[a]]))
                la = float(np.exp(mu + attack[idx[a]] - defence[idx[h]]))
                hg, ag = sample_scores(score_matrix(lh, la, rho), 1, rng)[0]
                hs = rng.poisson(lh * 8.5)
                as_ = rng.poisson(la * 8.5)
                rows.append(
                    {
                        "league": league,
                        "season": f"{season_start.year}",
                        "date": date,
                        "home": h,
                        "away": a,
                        "hg": int(hg),
                        "ag": int(ag),
                        "hxg": float(lh * rng.gamma(20, 1 / 20)),
                        "axg": float(la * rng.gamma(20, 1 / 20)),
                        "hs": int(hs),
                        "as_": int(as_),
                        "hst": int(rng.binomial(hs, 0.35)),
                        "ast": int(rng.binomial(as_, 0.35)),
                        "hy": int(rng.poisson(1.8)),
                        "ay": int(rng.poisson(2.0)),
                        "hr": int(rng.random() < 0.05),
                        "ar": int(rng.random() < 0.06),
                    }
                )
    truth = {"teams": teams, "attack": attack, "defence": defence, "mu": mu, "home_adv": home_adv, "rho": rho}
    return pd.DataFrame(rows), truth
