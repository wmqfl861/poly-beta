"""football-data.co.uk：英超（E0）/ 英冠（E1）赛果、xG、红黄牌、裁判、赔率（含收盘）。

免费、无需 key。URL：https://www.football-data.co.uk/mmz4281/{赛季}/{联赛}.csv，赛季如 2627。
字段说明：https://www.football-data.co.uk/notes.txt
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from engpoly.utils.http import download
from engpoly.utils.teams import TeamResolver, default_resolver

log = logging.getLogger(__name__)

BASE = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"

# 原始列 -> 标准列
COLMAP = {
    "Date": "date_str", "Time": "time", "HomeTeam": "home_raw", "AwayTeam": "away_raw",
    "FTHG": "hg", "FTAG": "ag", "HTHG": "hthg", "HTAG": "htag", "Referee": "referee",
    "HxG": "hxg", "AxG": "axg", "HS": "hs", "AS": "as_", "HST": "hst", "AST": "ast",
    "HF": "hf", "AF": "af", "HC": "hc", "AC": "ac", "HY": "hy", "AY": "ay", "HR": "hr", "AR": "ar",
    # Pinnacle 赛前 / 收盘
    "PSH": "ps_h", "PSD": "ps_d", "PSA": "ps_a", "PSCH": "psc_h", "PSCD": "psc_d", "PSCA": "psc_a",
    # 市场均值 / 收盘均值
    "AvgH": "avg_h", "AvgD": "avg_d", "AvgA": "avg_a", "AvgCH": "avgc_h", "AvgCD": "avgc_d", "AvgCA": "avgc_a",
    # 大小 2.5
    "P>2.5": "p_o25", "P<2.5": "p_u25", "PC>2.5": "pc_o25", "PC<2.5": "pc_u25",
    "Avg>2.5": "avg_o25", "Avg<2.5": "avg_u25", "AvgC>2.5": "avgc_o25", "AvgC<2.5": "avgc_u25",
    # 亚洲让球（主队让球线）
    "AHh": "ah_line", "PAHH": "p_ahh", "PAHA": "p_aha",
    "AHCh": "ahc_line", "PCAHH": "pc_ahh", "PCAHA": "pc_aha",
    # Betfair 交易所（2026/27 起文件里没有 Pinnacle，用它做基准）
    "BFEH": "bfe_h", "BFED": "bfe_d", "BFEA": "bfe_a", "BFECH": "bfec_h", "BFECD": "bfec_d", "BFECA": "bfec_a",
    "BFE>2.5": "bfe_o25", "BFE<2.5": "bfe_u25", "BFEC>2.5": "bfec_o25", "BFEC<2.5": "bfec_u25",
    "BFEAHH": "bfe_ahh", "BFEAHA": "bfe_aha", "BFECAHH": "bfec_ahh", "BFECAHA": "bfec_aha",
}

NUMERIC = [c for c in COLMAP.values() if c not in {"date_str", "time", "home_raw", "away_raw", "referee"}]


def season_url(code: str, season: str) -> str:
    return BASE.format(season=season, code=code)


def download_season(code: str, season: str, data_dir: Path, current: bool = False) -> Path:
    dest = Path(data_dir) / "football_data_uk" / f"{code}_{season}.csv"
    # 往季文件下载一次即可；当季文件每 12 小时最多更新一次
    min_age = 12 * 3600 if current else 10 * 365 * 86400
    return download(season_url(code, season), dest, min_age_s=min_age)


def parse_csv(raw: bytes | str, code: str, season: str, resolver: TeamResolver | None = None) -> pd.DataFrame:
    resolver = resolver or default_resolver()
    if isinstance(raw, bytes):
        for enc in ("utf-8-sig", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
    else:
        text = raw
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df = df.dropna(subset=[c for c in ("HomeTeam", "AwayTeam") if c in df.columns])
    keep = {k: v for k, v in COLMAP.items() if k in df.columns}
    out = df[list(keep)].rename(columns=keep).copy()
    for c in NUMERIC:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        else:
            out[c] = np.nan
    if "referee" not in out.columns:
        out["referee"] = None
    dt = pd.to_datetime(out["date_str"], dayfirst=True, errors="coerce")
    if "time" in out.columns:
        tt = pd.to_datetime(out["time"], format="%H:%M", errors="coerce")
        dt = dt + pd.to_timedelta(tt.dt.hour.fillna(15), unit="h") + pd.to_timedelta(tt.dt.minute.fillna(0), unit="m")
    out["date"] = dt  # 英国当地时间（不带时区）
    out["home"] = out["home_raw"].map(lambda n: resolver.resolve(n))
    out["away"] = out["away_raw"].map(lambda n: resolver.resolve(n))
    out["season"] = season
    out["div"] = code
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return out.drop(columns=["date_str"], errors="ignore")


def load_league(code: str, seasons: Iterable[str], data_dir: Path, current_season: str | None = None,
                resolver: TeamResolver | None = None, offline: bool = False) -> pd.DataFrame:
    frames = []
    for s in seasons:
        path = Path(data_dir) / "football_data_uk" / f"{code}_{s}.csv"
        if not offline:
            try:
                path = download_season(code, s, data_dir, current=(s == current_season))
            except Exception as exc:  # 网络失败时用本地缓存
                log.warning("下载 %s %s 失败：%s", code, s, exc)
        if not path.exists():
            log.warning("缺少 %s，跳过", path)
            continue
        frames.append(parse_csv(path.read_bytes(), code, s, resolver))
    if not frames:
        raise FileNotFoundError(f"没有可用的 {code} 数据，请先运行 engpoly update")
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("date").reset_index(drop=True)


def season_teams(df: pd.DataFrame, season: str) -> list[str]:
    d = df[df["season"] == season]
    return sorted(set(d["home"]) | set(d["away"]))
