"""football-data.co.uk：免费历史 CSV（赛果、射门、射正、红黄牌、xG、开收盘赔率）。

文件：https://www.football-data.co.uk/mmz4281/{赛季代码}/{F1|F2}.csv，赛季代码如 2627 = 2026-27。
列名会随年份变化：2025-26 及以前有 Pinnacle（PS*/PSC*），2026-27 起没有，改用 Betfair 交易所（BFE*/BFEC*）。
本模块按优先级自动挑选可用的赔率列，并统一成标准列名。
"""
from __future__ import annotations

import io
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

URL = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"

# (标准列前缀, [(主, 平, 客) 候选列...]) —— 按"越尖锐越优先"排序
X12_OPEN = [("PSH", "PSD", "PSA"), ("BFEH", "BFED", "BFEA"), ("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A")]
X12_CLOSE = [("PSCH", "PSCD", "PSCA"), ("BFECH", "BFECD", "BFECA"), ("AvgCH", "AvgCD", "AvgCA"),
             ("B365CH", "B365CD", "B365CA")]
OU_OPEN = [("P>2.5", "P<2.5"), ("BFE>2.5", "BFE<2.5"), ("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5")]
OU_CLOSE = [("PC>2.5", "PC<2.5"), ("BFEC>2.5", "BFEC<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("B365C>2.5", "B365C<2.5")]
AH_OPEN = [("PAHH", "PAHA"), ("BFEAHH", "BFEAHA"), ("AvgAHH", "AvgAHA"), ("B365AHH", "B365AHA")]
AH_CLOSE = [("PCAHH", "PCAHA"), ("BFECAHH", "BFECAHA"), ("AvgCAHH", "AvgCAHA"), ("B365CAHH", "B365CAHA")]

STAT_COLS = {"HS": "hs", "AS": "as_", "HST": "hst", "AST": "ast", "HY": "hy", "AY": "ay", "HR": "hr", "AR": "ar",
             "HxG": "hxg", "AxG": "axg", "HF": "hf", "AF": "af", "HC": "hc", "AC": "ac"}


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season(today: date | None = None) -> int:
    """法国联赛赛季从 8 月开始：6 月及以前属于上一赛季（7 月 1 日起算新赛季）。today 默认 = UTC 日期（不随机器时区变）。"""
    if today is None:
        from ..timeutil import utc_today

        today = utc_today()
    return today.year if today.month >= 7 else today.year - 1


def download(divs=("F1", "F2"), seasons=None, cache_dir: str | Path = "data/raw", refresh_current: bool = True,
             timeout=(10, 30), status: dict | None = None) -> list[Path]:
    """下载 CSV 到本地缓存。当前赛季每次都刷新，往季已有文件则跳过。

    连接类失败（连接被重置、超时、DNS）时本次不再请求其余文件、照用本地已有的（网站整体不可达时只花一次超时）；
    status（可选）填入 attempted / ok / failed / skipped_after_error / error / seconds。timeout = (连接, 读取) 秒。"""
    import time

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    cur = current_season()
    seasons = seasons or list(range(cur - 5, cur + 1))
    paths = []
    st = {"attempted": 0, "ok": 0, "failed": 0, "skipped_after_error": 0, "error": None}
    t0 = time.monotonic()
    broken = False
    for div in divs:
        for s in seasons:
            path = cache / f"{div}_{season_code(s)}.csv"
            if path.exists() and not (refresh_current and s == cur):
                paths.append(path)
                continue
            if broken:  # 网站不可达：不再逐个等超时
                st["skipped_after_error"] += 1
                if path.exists():
                    paths.append(path)
                continue
            url = URL.format(code=season_code(s), div=div)
            st["attempted"] += 1
            try:
                r = requests.get(url, timeout=timeout)
                r.raise_for_status()
                bad = csv_problem(r.content, path)
                if bad:
                    log.warning("%s：%s（继续用本地文件）", url, bad)
                    st["failed"] += 1
                    st["error"] = st["error"] or f"{url}：{bad}"
                    if path.exists():
                        paths.append(path)
                    continue
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                paths.append(path)
                st["ok"] += 1
                log.info("downloaded %s", url)
            except requests.RequestException as e:
                log.warning("download failed %s: %s", url, e)
                st["failed"] += 1
                st["error"] = st["error"] or f"{type(e).__name__}: {str(e)[:200]}"
                broken = broken or isinstance(e, (requests.ConnectionError, requests.Timeout))
                if path.exists():
                    paths.append(path)
    st["seconds"] = round(time.monotonic() - t0, 1)
    if status is not None:
        status.update(st)
    return paths


def _match_rows(content: bytes) -> int:
    """文件里有几场比赛；表头不对（比如网站返回了一张 HTML 提示页）返回 -1。"""
    lines = content.lstrip(b"\xef\xbb\xbf").splitlines()
    head = [c.strip() for c in (lines[0] if lines else b"").split(b",")]
    if b"HomeTeam" not in head or b"AwayTeam" not in head:
        return -1
    return sum(1 for x in lines[1:] if x.strip(b", \t\r"))


def csv_problem(content: bytes, path: Path) -> str | None:
    """下载到的内容能不能替换本地文件：要有正常的表头，而且比赛不能比本地的少。以前只看长度 ≥ 200 字节，
    网站返回提示页时会把整季数据覆盖掉。"""
    n = _match_rows(content)
    if n < 0:
        return "文件为空" if len(content) < 200 else "内容不是比赛数据（表头不对）"
    old = _match_rows(path.read_bytes()) if path.exists() else -1
    if n < old:
        return f"只有 {n} 场，比本地的 {old} 场还少"
    return None


def cached_paths(divs, seasons, cache_dir: str | Path) -> list[Path]:
    """本地已有的 CSV（与 download 选同一批文件，只是不联网）。"""
    cache = Path(cache_dir)
    return [p for div in divs for s in seasons if (p := cache / f"{div}_{season_code(s)}.csv").exists()]


def _read_csv(src) -> pd.DataFrame:
    if isinstance(src, (str, Path)):
        raw = Path(src).read_bytes()
    else:
        raw = src
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw), encoding="latin-1", encoding_errors="replace", on_bad_lines="skip")


def _parse_dates(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    miss = out.isna()
    if miss.any():
        out[miss] = pd.to_datetime(s[miss], format="%d/%m/%y", errors="coerce")
    return out


def _pick(df: pd.DataFrame, candidates, names) -> pd.DataFrame:
    """逐行挑选第一组全部有效（>1.0）的赔率列。返回标准列 + 来源列（<第一列名>_src）。"""
    n = len(df)
    vals_out = np.full((n, len(names)), np.nan)
    src = np.array([None] * n, dtype=object)
    remaining = np.ones(n, dtype=bool)
    for cols in candidates:
        if not all(c in df.columns for c in cols):
            continue
        vals = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        ok = remaining & np.all(vals > 1.0, axis=1)
        if ok.any():
            vals_out[ok] = vals[ok]
            src[ok] = cols[0]
            remaining &= ~ok
    out = pd.DataFrame(vals_out, columns=list(names), index=df.index)
    out[names[0] + "_src"] = pd.Series(src, index=df.index, dtype=object)
    return out


def standardize(raw: pd.DataFrame, div: str, season: int) -> pd.DataFrame:
    df = raw.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
    out = pd.DataFrame(
        {
            "league": div,
            "season": season,
            "date": _parse_dates(df["Date"].astype(str)),
            "time": df["Time"] if "Time" in df else None,
            "home": df["HomeTeam"].astype(str).str.strip(),
            "away": df["AwayTeam"].astype(str).str.strip(),
            "hg": pd.to_numeric(df["FTHG"], errors="coerce") if "FTHG" in df else np.nan,
            "ag": pd.to_numeric(df["FTAG"], errors="coerce") if "FTAG" in df else np.nan,
        },
        index=df.index,
    )
    for src, dst in STAT_COLS.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce") if src in df else np.nan
    out["referee"] = df["Referee"] if "Referee" in df else None
    out = out.join(_pick(df, X12_OPEN, ["open_h", "open_d", "open_a"]))
    out = out.join(_pick(df, X12_CLOSE, ["close_h", "close_d", "close_a"]))
    out = out.join(_pick(df, OU_OPEN, ["open_o25", "open_u25"]))
    out = out.join(_pick(df, OU_CLOSE, ["close_o25", "close_u25"]))
    out = out.join(_pick(df, AH_OPEN, ["open_ahh", "open_aha"]))
    out = out.join(_pick(df, AH_CLOSE, ["close_ahh", "close_aha"]))
    out["ah_line_open"] = pd.to_numeric(df["AHh"], errors="coerce") if "AHh" in df else np.nan
    out["ah_line_close"] = pd.to_numeric(df["AHCh"], errors="coerce") if "AHCh" in df else np.nan
    return out.dropna(subset=["date"]).reset_index(drop=True)


def load_matches(paths) -> pd.DataFrame:
    frames = []
    for p in paths:
        p = Path(p)
        try:
            div, code = p.stem.split("_")
            season = 2000 + int(code[:2])
        except ValueError:
            log.warning("skip unrecognized file name %s", p)
            continue
        raw = _read_csv(p)
        if "HomeTeam" not in raw.columns:
            log.warning("no HomeTeam column in %s", p)
            continue
        frames.append(standardize(raw, div, season))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values(["date", "league"]).reset_index(drop=True)
    return df


def played(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["hg", "ag"])
