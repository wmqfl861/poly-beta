"""球队身价（Transfermarkt 球员估值之和）：公开数据集 dcaribou/transfermarkt-datasets（CC0）。

文件（公开下载，无需 key）：https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/<表名>.csv.gz
  player_valuations：player_id, date, market_value_in_eur, current_club_id, player_club_domestic_competition_id
  clubs：club_id, name, domestic_competition_id

某天某队的身价 = 该日前 max_age_days 天内、"最近一次估值时效力该队"的球员的最近估值之和。
注意：数据集只覆盖各国顶级联赛（法甲 FR1，没有法乙）；2026-06 之后的估值目前没有更新。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..teams import canonical_team

log = logging.getLogger(__name__)

BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/{name}.csv.gz"
TABLES = ("player_valuations", "clubs", "players")  # players：首发身价用（名字、生日、位置）


def download(cache_dir: str | Path, max_age_days: float = 7.0, timeout: int = 120) -> dict[str, Path]:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in TABLES:
        p = cache / f"{name}.csv.gz"
        # 以前用 pd.Timestamp.now().timestamp()：本地墙钟被当成 UTC 秒数（Asia/Shanghai 下偏 8 小时）
        fresh = p.exists() and (time.time() - p.stat().st_mtime) < max_age_days * 86400
        if not fresh:
            try:
                r = requests.get(BASE.format(name=name), timeout=timeout)
                r.raise_for_status()
                p.write_bytes(r.content)
            except requests.RequestException as e:
                log.warning("Transfermarkt 数据集下载失败 %s：%s（沿用旧文件）", name, e)
        if p.exists():
            out[name] = p
    return out


def load_valuations(cache_dir: str | Path, competitions=("FR1",)) -> pd.DataFrame:
    """只保留"曾在这些联赛估值过"的球员的全部估值记录（离开法甲后的估值用来把他从原队剔除）。"""
    cache = Path(cache_dir)
    pv = pd.read_csv(cache / "player_valuations.csv.gz", parse_dates=["date"])
    clubs = pd.read_csv(cache / "clubs.csv.gz")
    cmap = {cid: canonical_team(name) for cid, name in zip(clubs["club_id"], clubs["name"])}
    ids = set(pv.loc[pv["player_club_domestic_competition_id"].isin(competitions), "player_id"])
    pv = pv[pv["player_id"].isin(ids)].copy()
    pv["team"] = pv["current_club_id"].map(cmap)
    pv["in_scope"] = pv["player_club_domestic_competition_id"].isin(competitions)
    return pv.sort_values("date").reset_index(drop=True)


def squad_values(pv: pd.DataFrame, dates, max_age_days: int = 365) -> pd.DataFrame:
    """每个日期、每队：身价合计（欧元）、球员数。"""
    rows = []
    for d in pd.to_datetime(pd.Series(list(dates))).drop_duplicates().sort_values():
        sub = pv[(pv["date"] <= d) & (pv["date"] > d - pd.Timedelta(days=max_age_days))]
        last = sub.groupby("player_id").tail(1)
        last = last[last["in_scope"] & last["team"].notna()]
        g = last.groupby("team")["market_value_in_eur"].agg(["sum", "count"]).reset_index()
        g["date"] = d
        rows.append(g)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["team", "sum", "count", "date"])
    return out.rename(columns={"sum": "value", "count": "n_players"})


CARRY_EXTRA_DAYS = 200  # 数据停更后：窗口至少包含最后一次估值之前 200 天（"最后一批估值"）


def squad_values_carry(pv: pd.DataFrame, dates, max_age_days: int = 365, min_players: int = 12,
                       min_teams: int = 6) -> tuple[pd.DataFrame, dict]:
    """squad_values + 数据停更后的沿用（审计 P1-7）：数据集 2026-06-11 之后没有新估值，按 365 天窗口到 2027-06
    会一次性变成"所有球队都没有身价"（回测：没有身价先验 1X2 log loss +0.014，是全模型最大的一项）。

    某日期在数据结束之后、且标准窗口下不足 min_teams 队有 ≥ min_players 名估值球员时，窗口放宽到
    max(max_age_days, 距数据结束天数 + 200)，即继续沿用最后一批估值；否则与 squad_values 完全相同
    （所以在断档之前不改变任何输出）。返回 (表, {"data_until", "carried": [沿用了的日期]})。"""
    dates = list(pd.to_datetime(pd.Series(list(dates))).drop_duplicates().sort_values())
    du = pd.Timestamp(pv["date"].max()) if len(pv) else None
    base = squad_values(pv, dates, max_age_days)
    info = {"data_until": None if du is None else du.date().isoformat(), "carried": []}
    if du is None:
        return base, info
    out = [base]
    for d in dates:
        if d <= du:
            continue
        g = base[base["date"] == d]
        if int((g["n_players"] >= min_players).sum()) >= min_teams:
            continue
        eff = max(int(max_age_days), (d - du).days + CARRY_EXTRA_DAYS)
        out[0] = out[0][out[0]["date"] != d]
        out.append(squad_values(pv, [d], eff))
        info["carried"].append(d.date().isoformat())
    return pd.concat(out, ignore_index=True), info


def relative_log_value(values: pd.DataFrame, teams_by_date: dict, min_players: int = 12) -> dict:
    """{(日期, 球队): log(身价) − 当日同联赛各队 log 身价的均值}。球员太少（数据缺失）的队不给值。"""
    out = {}
    for d, g in values.groupby("date"):
        teams = teams_by_date.get(pd.Timestamp(d))
        g = g[g["n_players"] >= min_players]
        if teams is not None:
            g = g[g["team"].isin(teams)]
        if len(g) < 6:
            continue
        lv = np.log(g["value"].clip(lower=1e5))
        m = lv.mean()
        for t, v in zip(g["team"], lv):
            out[(pd.Timestamp(d), t)] = float(v - m)
    return out
