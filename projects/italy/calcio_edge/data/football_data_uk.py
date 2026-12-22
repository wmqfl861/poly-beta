"""football-data.co.uk 历史数据：赛果、射门、红黄牌、xG、开盘前 / 收盘赔率。

2026-12 实测：Pinnacle 赔率（PS*）从 2025/26 赛季中途起不再提供（2026-02 以后全空）；
2024/25 起有 Betfair 交易所赔率（BFE*，同样分开盘前 / 收盘），2026/27 起有真实 xG（HxG、AxG）。
回测的市场基准按 Pinnacle → Betfair 交易所 → 市场平均的顺序取。

意甲 = I1，意乙 = I2。下载地址形如 https://www.football-data.co.uk/mmz4281/2526/I1.csv
（2526 表示 2025/26 赛季）。列名说明见 https://www.football-data.co.uk/notes.txt
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

DIVISIONS = {"I1": "serie_a", "I2": "serie_b"}

COLUMNS = {
    "Date": "date", "Time": "time", "HomeTeam": "home", "AwayTeam": "away",
    "FTHG": "hg", "FTAG": "ag", "HTHG": "hthg", "HTAG": "htag", "Referee": "referee",
    "HS": "hs", "AS": "as_", "HST": "hst", "AST": "ast", "HF": "hf", "AF": "af",
    "HC": "hc", "AC": "ac", "HY": "hy", "AY": "ay", "HR": "hr", "AR": "ar",
    # Pinnacle 1X2：开盘前（PS*，网站采集时的价格）与收盘（PSC*）
    "PSH": "ps_h", "PSD": "ps_d", "PSA": "ps_a",
    "PSCH": "psc_h", "PSCD": "psc_d", "PSCA": "psc_a",
    # Pinnacle 大小 2.5：开盘前与收盘
    "P>2.5": "p_over25", "P<2.5": "p_under25", "PC>2.5": "pc_over25", "PC<2.5": "pc_under25",
    # 亚盘：盘口（主队让球数）与 Pinnacle 赔率
    "AHh": "ah_line", "PAHH": "p_ahh", "PAHA": "p_aha",
    "AHCh": "ahc_line", "PCAHH": "pc_ahh", "PCAHA": "pc_aha",
    # Betfair 交易所（2024/25 起）：1X2、大小 2.5，开盘前与收盘
    "BFEH": "bfe_h", "BFED": "bfe_d", "BFEA": "bfe_a", "BFECH": "bfec_h", "BFECD": "bfec_d", "BFECA": "bfec_a",
    "BFE>2.5": "bfe_over25", "BFE<2.5": "bfe_under25", "BFEC>2.5": "bfec_over25", "BFEC<2.5": "bfec_under25",
    # 真实 xG（2026/27 起）
    "HxG": "hxg_fd", "AxG": "axg_fd",
    # 市场平均（前两者都缺时备用）
    "AvgH": "avg_h", "AvgD": "avg_d", "AvgA": "avg_a",
    "AvgCH": "avgc_h", "AvgCD": "avgc_d", "AvgCA": "avgc_a",
    "Avg>2.5": "avg_over25", "Avg<2.5": "avg_under25", "AvgC>2.5": "avgc_over25", "AvgC<2.5": "avgc_under25",
}
TEXT_COLS = {"date", "time", "home", "away", "referee", "league", "season", "div"}


def fd_url(season_code: str, div: str) -> str:
    return f"https://www.football-data.co.uk/mmz4281/{season_code}/{div}.csv"


def _read_text(path_or_bytes) -> str:
    raw = Path(path_or_bytes).read_bytes() if not isinstance(path_or_bytes, (bytes, bytearray)) else bytes(path_or_bytes)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def load_fd_csv(path_or_bytes, div: str | None = None, season: str | None = None) -> pd.DataFrame:
    """读取一个赛季文件。兼容 BOM、dd/mm/yy 与 dd/mm/yyyy 混用、文件末尾空行。"""
    raw = pd.read_csv(io.StringIO(_read_text(path_or_bytes)))
    raw.columns = [str(c).replace("﻿", "").replace("ï»¿", "").strip() for c in raw.columns]
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam"])
    df = raw[[c for c in COLUMNS if c in raw.columns]].rename(columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed", errors="coerce")
    div = div or (str(raw["Div"].iloc[0]) if "Div" in raw.columns and len(raw) else None)
    df["div"] = div
    df["league"] = DIVISIONS.get(div, div or "unknown")
    df["season"] = season
    for c in df.columns:
        if c not in TEXT_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["home"] = df["home"].astype(str).str.strip()
    df["away"] = df["away"].astype(str).str.strip()
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


_NAME = re.compile(r"(?P<a>I[12])[_\-\s]?(?P<s>\d{4})|(?P<s2>\d{4})[_\-\s/\\]?(?P<a2>I[12])", re.I)


def parse_file_name(path: str | Path) -> tuple[str | None, str | None]:
    """从 'I1_2526.csv'、'2526_I2.csv'、'2526/I1.csv' 这类路径里取出 (div, season)。"""
    m = _NAME.search(str(path).replace("\\", "/"))
    if not m:
        return None, None
    div = (m.group("a") or m.group("a2")).upper()
    season = m.group("s") or m.group("s2")
    return div, season


def closing_1x2(df: pd.DataFrame) -> pd.DataFrame:
    """优先 Pinnacle 收盘，缺失时用市场平均收盘。"""
    out = pd.DataFrame(index=df.index)
    for k in ("h", "d", "a"):
        pin = df.get(f"psc_{k}", pd.Series(np.nan, index=df.index))
        avg = df.get(f"avgc_{k}", pd.Series(np.nan, index=df.index))
        out[k] = pin.fillna(avg)
    return out
