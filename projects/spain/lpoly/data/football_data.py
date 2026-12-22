"""football-data.co.uk：西甲 SP1 / 西乙 SP2 历史赛果、统计、开盘与收盘赔率；fixtures.csv 为近期赛程与赔率。"""
from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd

from ..teams import TeamRegistry
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def _first(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """按优先级取第一列存在且非空的值（逐行回填）。"""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            out = out.fillna(v)
    return out


STAT_COLS = {
    "HS": "h_shots", "AS": "a_shots", "HST": "h_sot", "AST": "a_sot",
    "HF": "h_fouls", "AF": "a_fouls", "HC": "h_corners", "AC": "a_corners",
    "HY": "h_yel", "AY": "a_yel", "HR": "h_red", "AR": "a_red",
}


def standardize(raw: pd.DataFrame, div: str, season: int | None, reg: TeamRegistry) -> pd.DataFrame:
    df = raw.copy()
    df = df[df.get("HomeTeam").notna()] if "HomeTeam" in df else df.iloc[0:0]
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=df.index)
    out["div"] = df["Div"] if "Div" in df else div
    out["season"] = season
    out["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    out["time"] = df["Time"] if "Time" in df else None
    out["home_raw"] = df["HomeTeam"].astype(str).str.strip()
    out["away_raw"] = df["AwayTeam"].astype(str).str.strip()
    out["home"] = out["home_raw"].map(reg.canon_or_raw)
    out["away"] = out["away_raw"].map(reg.canon_or_raw)
    out["hg"] = _first(df, ["FTHG", "HG"])
    out["ag"] = _first(df, ["FTAG", "AG"])
    for src, dst in STAT_COLS.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce") if src in df else np.nan
    # 1X2：收盘（Pinnacle > 平均 > Bet365）与开盘
    out["odds_h"] = _first(df, ["PSCH", "AvgCH", "B365CH", "PSH", "AvgH", "B365H", "BbAvH"])
    out["odds_d"] = _first(df, ["PSCD", "AvgCD", "B365CD", "PSD", "AvgD", "B365D", "BbAvD"])
    out["odds_a"] = _first(df, ["PSCA", "AvgCA", "B365CA", "PSA", "AvgA", "B365A", "BbAvA"])
    out["odds_h_open"] = _first(df, ["PSH", "AvgH", "B365H", "BbAvH"])
    out["odds_d_open"] = _first(df, ["PSD", "AvgD", "B365D", "BbAvD"])
    out["odds_a_open"] = _first(df, ["PSA", "AvgA", "B365A", "BbAvA"])
    out["odds_max_h"] = _first(df, ["MaxCH", "MaxH", "BbMxH"])
    out["odds_max_d"] = _first(df, ["MaxCD", "MaxD", "BbMxD"])
    out["odds_max_a"] = _first(df, ["MaxCA", "MaxA", "BbMxA"])
    # 大小 2.5
    out["odds_o25"] = _first(df, ["PC>2.5", "AvgC>2.5", "B365C>2.5", "P>2.5", "Avg>2.5", "B365>2.5", "BbAv>2.5"])
    out["odds_u25"] = _first(df, ["PC<2.5", "AvgC<2.5", "B365C<2.5", "P<2.5", "Avg<2.5", "B365<2.5", "BbAv<2.5"])
    # 亚盘（主队让球线 + 双方赔率）
    out["ah_line"] = _first(df, ["AHCh", "AHh", "BbAHh"])
    out["odds_ah_h"] = _first(df, ["PCAHH", "AvgCAHH", "B365CAHH", "PAHH", "AvgAHH", "B365AHH", "BbAvAHH"])
    out["odds_ah_a"] = _first(df, ["PCAHA", "AvgCAHA", "B365CAHA", "PAHA", "AvgAHA", "B365AHA", "BbAvAHA"])
    out = out.dropna(subset=["date"]).reset_index(drop=True)
    return out


class FootballData:
    def __init__(self, http: Http, registry: TeamRegistry, base: str = "https://www.football-data.co.uk"):
        self.http = http
        self.reg = registry
        self.base = base.rstrip("/")
        self.last_error: str | None = None

    def _read_csv(self, url: str, ttl: float) -> pd.DataFrame:
        from ..util.robots import robots_allowed
        if not robots_allowed(self.http, url):                        # P1-8
            log.warning("robots.txt 不允许，跳过 %s", url)
            self.last_error = "robots.txt 不允许"
            return pd.DataFrame()
        try:
            r = self.http.get(url, ttl=ttl, allow_status=(404,))
        except HttpError as e:
            log.warning("football-data: %s", e)
            self.last_error = str(e)
            return pd.DataFrame()
        self.last_error = None
        if r is None or r.status_code != 200 or not r.content:
            log.warning("football-data: 无法下载 %s", url)
            return pd.DataFrame()
        for enc in ("utf-8-sig", "latin-1"):
            try:
                text = r.content.decode(enc)
                return pd.read_csv(io.StringIO(text), on_bad_lines="skip", low_memory=False)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        return pd.DataFrame()

    def load_season(self, div: str, season: int, current: bool = False) -> pd.DataFrame:
        url = f"{self.base}/mmz4281/{season_code(season)}/{div}.csv"
        raw = self._read_csv(url, ttl=6 * 3600 if current else -1)
        return standardize(raw, div, season, self.reg)

    def load_history(self, divs: list[str], seasons: list[int], current_season: int) -> pd.DataFrame:
        frames = []
        for s in seasons:
            for d in divs:
                f = self.load_season(d, s, current=(s >= current_season))
                if not f.empty:
                    frames.append(f)
                    log.info("football-data %s %s: %d 场", d, season_code(s), len(f))
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
        return df

    def load_fixtures(self, divs: list[str]) -> pd.DataFrame:
        raw = self._read_csv(f"{self.base}/fixtures.csv", ttl=3 * 3600)
        if raw.empty or "Div" not in raw:
            return pd.DataFrame()
        raw = raw[raw["Div"].isin(divs)]
        return standardize(raw, "", None, self.reg)


def memberships(results: pd.DataFrame) -> dict[tuple[int, str], set]:
    """(赛季, 级别) → 球队集合。"""
    out: dict[tuple[int, str], set] = {}
    for (season, div), g in results.groupby(["season", "div"]):
        out[(int(season), str(div))] = set(g["home"]) | set(g["away"])
    return out
