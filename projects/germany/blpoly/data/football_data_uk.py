"""football-data.co.uk：德甲(D1)/德乙(D2) 历史比分、射门、红黄牌、各家赔率（含 Pinnacle 收盘）。免费、无需 key。

URL 规则：https://www.football-data.co.uk/mmz4281/{赛季代码}/{D1|D2}.csv，赛季代码如 2526 = 2025/26。
列含义见 https://www.football-data.co.uk/notes.txt 。不同赛季/联赛列不完全相同，缺列时自动跳过。
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
DIV_TO_LEAGUE = {"D1": "BL1", "D2": "BL2"}

RENAME = {
    "Date": "date", "Time": "time", "HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag",
    "HTHG": "hthg", "HTAG": "htag", "HS": "hs", "AS": "as_", "HST": "hst", "AST": "ast", "HF": "hf", "AF": "af",
    "HC": "hc", "AC": "ac", "HY": "hy", "AY": "ay", "HR": "hr", "AR": "ar", "Referee": "referee",
}


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise ValueError("无法解析 CSV 编码")


def normalize(df: pd.DataFrame, div: str | None = None, start_year: int | None = None) -> pd.DataFrame:
    df = df.dropna(how="all").rename(columns=RENAME)
    if "Div" in df.columns and div is None:
        div = str(df["Div"].iloc[0])
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed", errors="coerce")
    if "time" in df.columns:
        t = pd.to_timedelta(df["time"].astype(str).str.slice(0, 5) + ":00", errors="coerce")
        df["kickoff_uk"] = df["date"] + t.fillna(pd.Timedelta(0))
    df["league"] = DIV_TO_LEAGUE.get(div or "", div)
    if start_year is not None:
        df["season"] = start_year
    for c in ("hg", "ag", "hs", "as_", "hst", "ast", "hy", "ay", "hr", "ar"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["date", "home", "away"]).reset_index(drop=True)


def load_season(div: str, start_year: int, cache_dir: str | Path = "data/raw", refresh: bool = False,
                session: requests.Session | None = None) -> pd.DataFrame:
    cache = Path(cache_dir) / f"fdcouk_{div}_{season_code(start_year)}.csv"
    if refresh or not cache.exists():
        s = session or requests.Session()
        r = s.get(BASE.format(code=season_code(start_year), div=div), timeout=30)
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(r.content)
    return normalize(_read_csv_bytes(cache.read_bytes()), div, start_year)


def load_history(divs=("D1", "D2"), seasons=range(2019, 2027), cache_dir: str | Path = "data/raw",
                 refresh_current: bool = True) -> pd.DataFrame:
    """下载并合并多个赛季。当前（最后一个）赛季默认每次刷新，其余读缓存。"""
    seasons = list(seasons)
    frames = []
    errors = []
    for div in divs:
        for y in seasons:
            try:
                frames.append(load_season(div, y, cache_dir, refresh=refresh_current and y == seasons[-1]))
            except requests.RequestException as e:  # 该赛季文件尚不存在，或网络不通
                errors.append(f"{div} {y}: {e.__class__.__name__}")
                cached = Path(cache_dir) / f"fdcouk_{div}_{season_code(y)}.csv"
                if cached.exists():  # 刷新失败时退回旧缓存
                    frames.append(normalize(_read_csv_bytes(cached.read_bytes()), div, y))
    if not frames:
        raise RuntimeError("没有下载到任何赛季数据，请检查网络能否访问 www.football-data.co.uk：" + "；".join(errors[:3]))
    return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)


def load_fixtures(cache_dir: str | Path = "data/raw", session: requests.Session | None = None) -> pd.DataFrame:
    """未来几天的赛程（含赛前赔率），只保留 D1/D2。"""
    s = session or requests.Session()
    r = s.get(FIXTURES_URL, timeout=30)
    r.raise_for_status()
    df = _read_csv_bytes(r.content)
    df = df[df["Div"].isin(DIV_TO_LEAGUE)]
    return pd.concat([normalize(g, div) for div, g in df.groupby("Div")], ignore_index=True) if len(df) else df


FDCOUK_AVG = "fdcouk_avg"


def fixture_odds(fixtures: pd.DataFrame, league: str) -> pd.DataFrame:
    """fixtures.csv 里某个联赛的市场平均赔率（AvgH / AvgD / AvgA、Avg>2.5 / Avg<2.5），作为取不到 Pinnacle 时的参考（O4 第 4 项）。

    列和 odds_api.odds_frame 一致：home, away, date, h, d, a, total_line, over, under, book_1x2, book_ou（都是 fdcouk_avg）。
    队名是 football-data.co.uk 的写法（和历史数据、模型队名同源）。缺胜平负平均赔率的行跳过。
    """
    cols = ["home", "away", "date", "h", "d", "a", "total_line", "over", "under", "book_1x2", "book_ou"]
    if fixtures is None or fixtures.empty or "league" not in fixtures:
        return pd.DataFrame(columns=cols)
    f = fixtures[fixtures["league"] == league]
    num = lambda c: pd.to_numeric(f[c], errors="coerce") if c in f.columns else pd.Series(float("nan"), index=f.index)  # noqa: E731
    out = pd.DataFrame({"home": f["home"], "away": f["away"], "date": pd.to_datetime(f["date"]).dt.normalize(),
                        "h": num("AvgH"), "d": num("AvgD"), "a": num("AvgA"), "over": num("Avg>2.5"), "under": num("Avg<2.5")})
    out = out[(out[["h", "d", "a"]] > 1.0).all(axis=1)].copy()
    out["total_line"] = 2.5
    ou_ok = (out[["over", "under"]] > 1.0).all(axis=1)
    out.loc[~ou_ok, ["over", "under", "total_line"]] = float("nan")
    out["book_1x2"] = FDCOUK_AVG
    out["book_ou"] = [FDCOUK_AVG if ok else None for ok in ou_ok]
    return out[cols].reset_index(drop=True)


def pinnacle_closing(df: pd.DataFrame) -> pd.DataFrame:
    """抽取 Pinnacle 收盘 1X2 与大小 2.5 赔率（列不存在时为 NaN）。"""
    cols = {"PSCH": "ps_h", "PSCD": "ps_d", "PSCA": "ps_a", "PC>2.5": "ps_over", "PC<2.5": "ps_under"}
    out = pd.DataFrame(index=df.index)
    for src, dst in cols.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce") if src in df.columns else float("nan")
    return out
