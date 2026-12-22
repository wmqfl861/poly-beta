"""多赛季历史数据：下载缓存、发现本地文件、合并、射门型 xG 代理。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..model.adjustments import fit_shot_proxy, shot_proxy_xg
from .football_data_uk import fd_url, load_fd_csv, parse_file_name

DEFAULT_SEASONS = "1920-2627"


def season_codes(spec: str) -> list[str]:
    """'1920-2627' → ['1920', '2021', ..., '2627']；也接受逗号分隔的列表。"""
    if "," in spec:
        return [s.strip() for s in spec.split(",") if s.strip()]
    a, b = spec.split("-") if "-" in spec else (spec, spec)
    start, end = int(a[:2]), int(b[:2])
    return [f"{y:02d}{(y + 1) % 100:02d}" for y in range(start, end + 1)]


def download_seasons(seasons: list[str], out_dir: str | Path, divs=("I1", "I2"), refresh_latest: bool = True, timeout: float = 30.0) -> list[Path]:
    """下载到 out_dir/I1_2526.csv 这种文件名；已存在的旧赛季跳过，最新赛季默认重新下载。"""
    import requests

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for s in seasons:
        for d in divs:
            p = out / f"{d}_{s}.csv"
            if p.exists() and not (refresh_latest and s == seasons[-1]):
                saved.append(p)
                continue
            r = requests.get(fd_url(s, d), timeout=timeout, headers={"User-Agent": "calcio-edge/0.2"})
            if r.status_code == 404:
                continue
            r.raise_for_status()
            p.write_bytes(r.content)
            saved.append(p)
    return saved


def find_files(data_dir: str | Path) -> list[tuple[Path, str, str]]:
    found = []
    for p in sorted(Path(data_dir).rglob("*.csv")):
        div, season = parse_file_name(p.relative_to(data_dir))
        if div in ("I1", "I2") and season:
            found.append((p, div, season))
    return found


def load_history(data_dir: str | Path) -> pd.DataFrame:
    files = find_files(data_dir)
    if not files:
        raise FileNotFoundError(f"{data_dir} 里没有找到 I1_2526.csv 这类文件")
    frames = [load_fd_csv(p, div=d, season=s) for p, d, s in files]
    df = pd.concat(frames, ignore_index=True).sort_values(["date", "league"]).reset_index(drop=True)
    return df.drop_duplicates(subset=["date", "home", "away"]).reset_index(drop=True)


def add_proxy_xg(df: pd.DataFrame, fit_until: str | pd.Timestamp | None = None, rolling: bool = True) -> tuple[pd.DataFrame, dict]:
    """生成 hxg / axg 列：有真实 xG（football-data 2026/27 起的 HxG、AxG）就用真实值，否则用射门型代理。

    rolling=True：每个赛季的代理系数只用前两个赛季拟合（不看未来；进球 / 射正的比例逐年在变，
    2019/20 是 0.27，近几年 0.30–0.32，固定系数会让后面赛季的 xG 系统性偏低）。最早的赛季没有前序数据，用本赛季拟合。
    rolling=False：用 fit_until 之前的全部比赛拟合一组系数（旧做法）。xg_src 列标明来源。
    """
    out = df.copy()
    coefs: dict = {}
    out["hxg"] = np.nan
    out["axg"] = np.nan
    out["xg_src"] = None
    if not {"hs", "as_", "hst", "ast"} <= set(out.columns):
        return out, coefs
    cut = pd.Timestamp(fit_until) if fit_until is not None else None
    for lg, g in out.groupby("league"):
        g = g.dropna(subset=["hs", "as_", "hst", "ast"])
        seasons = sorted(g["season"].dropna().unique()) if rolling and "season" in g else [None]
        for k, s in enumerate(seasons):
            if s is None:
                train, rows = (g if cut is None else g[g["date"] < cut]), g.index
            else:
                rows = g.index[g["season"] == s]
                prev = g[g["season"].isin(seasons[max(0, k - 2):k])]
                train = prev if len(prev) >= 100 else g.loc[rows]
            train = train.dropna(subset=["hg", "ag"])
            if len(train) < 100:
                continue
            a, b = fit_shot_proxy(np.concatenate([train.hs, train.as_]), np.concatenate([train.hst, train.ast]),
                                  np.concatenate([train.hg, train.ag]))
            coefs[lg if s is None else (lg, s)] = (round(a, 4), round(b, 4))
            out.loc[rows, "hxg"] = shot_proxy_xg(out.loc[rows, "hs"], out.loc[rows, "hst"], a, b)
            out.loc[rows, "axg"] = shot_proxy_xg(out.loc[rows, "as_"], out.loc[rows, "ast"], a, b)
            out.loc[rows, "xg_src"] = "proxy"
    if {"hxg_fd", "axg_fd"} <= set(out.columns):
        real = out["hxg_fd"].notna() & out["axg_fd"].notna()
        out.loc[real, "hxg"], out.loc[real, "axg"] = out.loc[real, "hxg_fd"], out.loc[real, "axg_fd"]
        out.loc[real, "xg_src"] = "real"
    return out, coefs


def add_market_implied(df: pd.DataFrame, cache_path: str | Path | None = None, rho: float = -0.05) -> pd.DataFrame:
    """用每场比赛的收盘价（Pinnacle → Betfair 交易所 → 市场平均）反推“市场预期进球” hmk / amk。

    收盘价包含了赛前全部公开信息，比实际进球噪声小得多；拿它当拟合目标的一部分，球队评分就更接近市场的看法。
    只在拟合时用已经结束的比赛，不会用到未来信息。结果按 (日期, 主队, 客队) 缓存。
    """
    from ..backtest.real import MARKET_SOURCES, _cols
    from ..model.market_implied import implied_rates_from_odds

    out = df.copy()
    key = out["date"].dt.strftime("%Y-%m-%d") + "|" + out["home"] + "|" + out["away"]
    cache = {}
    cp = Path(cache_path) if cache_path else None
    if cp and cp.exists():
        c = pd.read_csv(cp)
        cache = dict(zip(c["key"], zip(c["hmk"], c["amk"])))
    o, _ = _cols(out, MARKET_SOURCES["o_close"])
    ou, _ = _cols(out, MARKET_SOURCES["ou_close"])
    hmk, amk = np.full(len(out), np.nan), np.full(len(out), np.nan)
    for i, k in enumerate(key):
        if k in cache:
            hmk[i], amk[i] = cache[k]
            continue
        if not np.isfinite(o[i]).all():
            continue
        try:
            imp = implied_rates_from_odds(tuple(o[i]), tuple(ou[i]) if np.isfinite(ou[i]).all() else None, 2.5, rho=rho)
            hmk[i], amk[i] = imp["lam"], imp["mu"]
        except (ValueError, RuntimeError):
            continue
        cache[k] = (hmk[i], amk[i])
    out["hmk"], out["amk"] = hmk, amk
    if cp:
        import os

        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_name(f"{cp.name}.{os.getpid()}.tmp")  # 先写临时文件再改名：几个进程同时跑时不会读到半个文件
        pd.DataFrame([(k, a, b) for k, (a, b) in cache.items()], columns=["key", "hmk", "amk"]).to_csv(tmp, index=False)
        os.replace(tmp, cp)
    return out
