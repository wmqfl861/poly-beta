"""历史 xG（免费）：worldfootballR_data 在 GitHub Releases 上公开的两份数据（.rds，用 rds.py 读）。

- FBref 比赛结果（Opta xG）：法甲 2017-18 ~ 2024-25、法乙 2017-18 ~ 2023-24（之后 FBref 不再有 Opta 数据）；
- Understat 射门（法甲 2014-15 ~ 2024-25，逐脚射门，汇总成每场 xG；Understat 2025-09 起停服）。
本赛季（2026-27）的 xG 仍来自 football-data.co.uk。2025-26 两个来源都几乎没有：模型对没有 xG 的比赛
按其余项重新归一化权重。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..teams import canonical_team
from .rds import rds_dataframe

log = logging.getLogger(__name__)
BASE = "https://github.com/JaseZiv/worldfootballR_data/releases/download"
FILES = {"fbref_fra": f"{BASE}/match_results/FRA_match_results.rds",
         "understat_l1": f"{BASE}/understat_shots/Ligue_1_shot_data.rds"}
COMP = {"Ligue 1": "F1", "Ligue 2": "F2"}


def download(cache_dir: str | Path, max_age_days: float = 30.0, timeout: int = 300) -> dict[str, Path]:
    """下载（或沿用缓存）两份 .rds。来源已停止更新，默认 30 天才检查一次。"""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, url in FILES.items():
        p = cache / f"{name}.rds"
        fresh = p.exists() and (time.time() - p.stat().st_mtime) < max_age_days * 86400
        if not fresh:
            try:
                r = requests.get(url, timeout=timeout)
                r.raise_for_status()
                tmp = p.with_suffix(".tmp")
                tmp.write_bytes(r.content)
                tmp.replace(p)
            except requests.RequestException as e:
                log.warning("历史 xG %s 下载失败（沿用缓存，如有）：%s", name, e)
        if p.exists():
            out[name] = p
    return out


def fbref_matches(path: str | Path) -> pd.DataFrame:
    """FBref 法甲/法乙比赛 → league, date, home, away, hxg_op, axg_op。"""
    fb = rds_dataframe(path)
    fb = fb[(fb["Gender"] == "M") & fb["Competition_Name"].isin(COMP) & fb["Home_xG"].notna()]
    return pd.DataFrame({"league": fb["Competition_Name"].map(COMP).to_numpy(),
                         "date": pd.to_datetime(fb["Date"]).dt.normalize().to_numpy(),
                         "home": [canonical_team(x) for x in fb["Home"]],
                         "away": [canonical_team(x) for x in fb["Away"]],
                         "hxg_op": fb["Home_xG"].to_numpy(float), "axg_op": fb["Away_xG"].to_numpy(float)})


def understat_matches(path: str | Path) -> pd.DataFrame:
    """Understat 法甲逐脚射门 → 每场两队 xG（含点球）：league, date, home, away, hxg_us, axg_us。"""
    sh = rds_dataframe(path)
    sh["date"] = pd.to_datetime(sh["date"]).dt.normalize()
    # 主客标记：早期赛季在 h_a 列，2022-23 起在 home_away 列
    ha = sh["h_a"].where(sh["h_a"].notna(), sh.get("home_away"))
    sh = sh[ha.isin(["h", "a"])].assign(side=ha[ha.isin(["h", "a"])])
    agg = sh.pivot_table(index=["match_id", "date", "home_team", "away_team"], columns="side", values="xG",
                         aggfunc="sum", fill_value=0.0).reset_index()
    for c in ("h", "a"):
        if c not in agg:
            agg[c] = 0.0
    return pd.DataFrame({"league": "F1", "date": agg["date"].to_numpy(),
                         "home": [canonical_team(x) for x in agg["home_team"]],
                         "away": [canonical_team(x) for x in agg["away_team"]],
                         "hxg_us": agg["h"].to_numpy(float), "axg_us": agg["a"].to_numpy(float)})


def _attach(hist: pd.DataFrame, src: pd.DataFrame, cols: list[str], tol_days: int = 3) -> pd.DataFrame:
    """按（联赛、主队、客队）+ 日期相差不超过 tol_days 天对上，把 cols 加到 hist。"""
    h = hist.reset_index().rename(columns={"index": "_row"}) if "_row" not in hist else hist.copy()
    h["_d"] = pd.to_datetime(h["date"]).dt.normalize()
    m = h[["_row", "league", "home", "away", "_d"]].merge(src, on=["league", "home", "away"], how="inner")
    m = m[(m["date"] - m["_d"]).abs() <= pd.Timedelta(days=tol_days)]
    m = m.assign(_gap=(m["date"] - m["_d"]).abs()).sort_values("_gap").drop_duplicates("_row")
    out = hist.copy()
    for c in cols:
        out[c] = np.nan
        out.loc[m["_row"].to_numpy(), c] = m[c].to_numpy()
    return out


def attach_history_xg(hist: pd.DataFrame, cache_dir: str | Path, download_files: bool = True,
                      combine: str = "mean", leagues=("F1", "F2"), refresh_days: float = 30.0) -> pd.DataFrame:
    """给历史数据补上 hxg_op/axg_op（Opta）、hxg_us/axg_us（Understat），并把 hxg/axg 里缺的场次补上：
    football-data 自带的 xG 优先；其次两个来源的平均（combine='mean'），或只用 Opta（'opta'）/ Understat（'understat'）。"""
    paths = download(cache_dir, max_age_days=refresh_days) if download_files else {
        n: Path(cache_dir) / f"{n}.rds" for n in FILES if (Path(cache_dir) / f"{n}.rds").exists()}
    out = hist.copy()
    if "fbref_fra" in paths:
        out = _attach(out, fbref_matches(paths["fbref_fra"]), ["hxg_op", "axg_op"])
    if "understat_l1" in paths:
        out = _attach(out, understat_matches(paths["understat_l1"]), ["hxg_us", "axg_us"])
    for c in ("hxg", "axg", "hxg_op", "axg_op", "hxg_us", "axg_us"):
        if c not in out:
            out[c] = np.nan
    for side in ("h", "a"):
        op, us = out[f"{side}xg_op"], out[f"{side}xg_us"]
        if combine == "opta":
            hist_xg = op
        elif combine == "understat":
            hist_xg = us
        else:
            hist_xg = pd.concat([op, us], axis=1).mean(axis=1, skipna=True)
        fill = out["league"].isin(list(leagues))
        out[f"{side}xg"] = out[f"{side}xg"].where(~fill | out[f"{side}xg"].notna(), hist_xg)
    return out
