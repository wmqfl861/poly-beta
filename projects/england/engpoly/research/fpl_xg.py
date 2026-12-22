"""英超球队逐场 xG：用 FPL 球员逐场数据（vaastav/Fantasy-Premier-League，MIT 许可）按队按场加总。

只用于研究（模型实验室）。每场比赛的主客队按 `was_home` 区分，队名取该方球员 `team` 的众数（防止个别转会球员标错队）。
文件放在 data/research/fpl_vaastav/<赛季>/merged_gw.csv。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]


def _mode(s: pd.Series) -> str:
    return str(s.mode().iloc[0])


def season_team_xg(path: Path, resolver) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False, usecols=["team", "fixture", "was_home", "kickoff_time", "expected_goals",
                                                     "goals_scored", "own_goals", "team_h_score", "team_a_score", "minutes"])
    d["was_home"] = d["was_home"].astype(str).str.lower().isin(["true", "1"])
    d["expected_goals"] = pd.to_numeric(d["expected_goals"], errors="coerce").fillna(0.0)
    rows = []
    for fx, g in d.groupby("fixture"):
        h, a = g[g["was_home"]], g[~g["was_home"]]
        if h.empty or a.empty:
            continue
        ko = pd.Timestamp(g["kickoff_time"].iloc[0])
        ko = ko.tz_convert("Europe/London") if ko.tzinfo else ko.tz_localize("UTC").tz_convert("Europe/London")
        rows.append({"fixture": int(fx), "kickoff": ko.tz_localize(None), "date": ko.tz_localize(None).normalize(),
                     "home": resolver.resolve(_mode(h["team"])), "away": resolver.resolve(_mode(a["team"])),
                     "hxg": float(h["expected_goals"].sum()), "axg": float(a["expected_goals"].sum()),
                     "hg_fpl": float(g["team_h_score"].iloc[0]), "ag_fpl": float(g["team_a_score"].iloc[0]),
                     "n_home": int((h["minutes"] > 0).sum()), "n_away": int((a["minutes"] > 0).sum())})
    return pd.DataFrame(rows)


def load_team_xg(data_dir: Path, resolver, seasons: list[str] | None = None) -> pd.DataFrame:
    out = []
    for s in seasons or SEASONS:
        p = Path(data_dir) / "research" / "fpl_vaastav" / s / "merged_gw.csv"
        if p.exists():
            t = season_team_xg(p, resolver)
            t["fpl_season"] = s
            out.append(t)
    if not out:
        return pd.DataFrame(columns=["date", "home", "away", "hxg", "axg"])
    x = pd.concat(out, ignore_index=True)
    # FPL 从 2022-11-12 起才有 xG，之前的场次全是 0：两队都是 0 的当缺失处理
    none = (x["hxg"] == 0) & (x["axg"] == 0)
    x.loc[none, ["hxg", "axg"]] = float("nan")
    # 只保留双方都有人出场的比赛（推迟、未赛的场次没有出场记录）
    return x[(x["n_home"] > 0) & (x["n_away"] > 0)].reset_index(drop=True)
