"""合成数据：用于测试和离线演示（无需网络和 key）。"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .model.markets import score_matrix


def synthetic_league(
    league: str = "F1",
    n_teams: int = 18,
    seasons=(2022, 2023, 2024, 2025),
    home_adv: float = 0.25,
    intercept: float = 0.15,
    rho: float = -0.08,
    red_rate: float = 0.12,
    seed: int = 7,
    team_prefix: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """生成双循环赛程、比分、射正、黄红牌、xG 和带水的开收盘赔率。

    返回 (matches, truth)，truth 包含真实攻防参数。
    """
    rng = np.random.default_rng(seed)
    prefix = team_prefix or league
    teams = [f"{prefix}-T{k:02d}" for k in range(n_teams)]
    attack = rng.normal(0, 0.28, n_teams)
    defence = rng.normal(0, 0.24, n_teams)
    attack -= attack.mean()
    defence -= defence.mean()
    discipline = np.exp(rng.normal(0, 0.35, n_teams))
    rows = []
    for season in seasons:
        start = pd.Timestamp(f"{season}-08-10")
        pairs = [(i, j) for i in range(n_teams) for j in range(n_teams) if i != j]
        rng.shuffle(pairs)
        per_round = n_teams // 2
        drift_a = rng.normal(0, 0.05, n_teams)
        drift_d = rng.normal(0, 0.05, n_teams)
        attack = attack + drift_a
        defence = defence + drift_d
        for k, (i, j) in enumerate(pairs):
            date = start + pd.Timedelta(days=7 * (k // per_round) + int(rng.integers(0, 3)))
            lam = float(np.exp(intercept + home_adv + attack[i] - defence[j]))
            mu = float(np.exp(intercept + attack[j] - defence[i]))
            mat = score_matrix(lam, mu, rho, 10)
            flat = rng.choice(mat.size, p=mat.ravel())
            hg, ag = divmod(int(flat), mat.shape[1])
            hst = int(rng.poisson(lam * 3.0 + 0.3))
            ast = int(rng.poisson(mu * 3.0 + 0.3))
            hxg = max(0.05, lam * float(rng.lognormal(0, 0.25)))
            axg = max(0.05, mu * float(rng.lognormal(0, 0.25)))
            hy = int(rng.poisson(1.8 * discipline[i]))
            ay = int(rng.poisson(2.0 * discipline[j]))
            hr = int(rng.random() < red_rate * discipline[i])
            ar = int(rng.random() < red_rate * discipline[j])
            p = np.array([np.tril(mat, -1).sum(), np.trace(mat), np.triu(mat, 1).sum()])
            pover = float(mat[np.add.outer(np.arange(11), np.arange(11)) > 2.5].sum())
            noise = rng.normal(0, 0.04, 3)
            p_open = np.clip(p * np.exp(noise), 0.02, None)
            p_open /= p_open.sum()
            margin = 1.06
            rows.append(
                {
                    "league": league,
                    "season": season,
                    "date": date,
                    "home": teams[i],
                    "away": teams[j],
                    "hg": hg,
                    "ag": ag,
                    "hst": hst,
                    "ast": ast,
                    "hxg": round(hxg, 2),
                    "axg": round(axg, 2),
                    "hy": hy,
                    "ay": ay,
                    "hr": hr,
                    "ar": ar,
                    "open_h": round(1 / (p_open[0] * margin), 2),
                    "open_d": round(1 / (p_open[1] * margin), 2),
                    "open_a": round(1 / (p_open[2] * margin), 2),
                    "close_h": round(1 / (p[0] * 1.025), 2),
                    "close_d": round(1 / (p[1] * 1.025), 2),
                    "close_a": round(1 / (p[2] * 1.025), 2),
                    "close_o25": round(1 / (pover * 1.025), 2),
                    "close_u25": round(1 / ((1 - pover) * 1.025), 2),
                    "open_o25": round(1 / (pover * 1.05), 2),
                    "open_u25": round(1 / ((1 - pover) * 1.05), 2),
                }
            )
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    truth = {
        "teams": teams,
        "attack": attack,
        "defence": defence,
        "home_adv": home_adv,
        "intercept": intercept,
        "rho": rho,
        "discipline": dict(zip(teams, discipline)),
    }
    return df, truth


def synthetic_squad(team: str, seed: int = 0, matches_played: int = 15) -> pd.DataFrame:
    """生成一支球队的球员赛季数据（API-Football 风格字段已扁平化）。"""
    rng = np.random.default_rng(zlib.crc32(team.encode()) + seed)
    layout = [("G", 2), ("D", 8), ("M", 7), ("F", 5)]
    rows = []
    pid = zlib.crc32(team.encode()) % 100000 * 100
    for pos, count in layout:
        for k in range(count):
            regular = k < {"G": 1, "D": 4, "M": 3, "F": 3}[pos]
            minutes = int(matches_played * 90 * (rng.uniform(0.75, 1.0) if regular else rng.uniform(0.05, 0.4)))
            base_att = {"G": 0.0, "D": 0.06, "M": 0.18, "F": 0.42}[pos]
            per90 = max(0.0, base_att * float(rng.lognormal(0, 0.35)))
            n90 = minutes / 90
            goals = int(rng.poisson(per90 * 0.6 * n90))
            assists = int(rng.poisson(per90 * 0.4 * n90))
            rows.append(
                {
                    "team": team,
                    "player_id": pid,
                    "name": f"{team} P{pid % 100:02d}",
                    "position": pos,
                    "minutes": minutes,
                    "appearances": int(min(matches_played, max(1, minutes // 70))),
                    "rating": round(float(np.clip(rng.normal(6.9 if regular else 6.6, 0.25), 5.8, 8.2)), 2),
                    "goals": goals,
                    "assists": assists,
                    "shots_on": int(rng.poisson(per90 * 2.2 * n90)),
                    "key_passes": int(rng.poisson((per90 + 0.3) * 1.2 * n90)),
                    "team_matches": matches_played,
                }
            )
            pid += 1
    return pd.DataFrame(rows)
