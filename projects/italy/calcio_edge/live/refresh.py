"""数据自动更新（审核报告 P1-4）：paper-settle / paper-run 开头调用 maybe_refresh_data()，不用改定时任务。

- 距离上次成功更新超过 20 小时、并且 3 小时内没有比赛开球时才执行（时间戳文件 data/.last_data_refresh）。
- 下载本赛季意甲 / 意乙两个文件（football-data.co.uk）到临时文件，校验：能解析、行数不少于旧文件、没有重复比赛，
  通过了才替换，旧文件留 .bak；任何一个文件不通过就不替换它（另一个照常）。
- 距离上次校准超过 7 天时再跑校准（calibrate），跑之前把 data/calibration.json 备份到 data/calibration_history/。
- 整个步骤由调用方包在 try/except 里：失败只打印，不影响结算。
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import pandas as pd

STAMP_NAME = ".last_data_refresh"
MIN_GAP_HOURS = 20.0
QUIET_HOURS = 3.0
CALIB_DAYS = 7.0


def current_season(now: pd.Timestamp) -> str:
    """2026-12 → '2627'；7 月起算新赛季。"""
    y = now.year % 100
    return f"{y:02d}{(y + 1) % 100:02d}" if now.month >= 7 else f"{(y - 1) % 100:02d}{y:02d}"


def _download(url: str, timeout: float = 30.0) -> bytes:
    import requests

    r = requests.get(url, timeout=timeout, headers={"User-Agent": "calcio-edge/0.2"})
    r.raise_for_status()
    return r.content


def check_file(content: bytes, old: Path | None, div: str, season: str) -> tuple[bool, str, int]:
    """新下载的文件能不能替换旧文件：(可以, 原因, 新行数)。"""
    from ..data.football_data_uk import load_fd_csv

    try:
        df = load_fd_csv(content, div=div, season=season)
    except Exception as e:  # noqa: BLE001
        return False, f"解析失败（{type(e).__name__}）", 0
    n = len(df)
    if n == 0:
        return False, "没有比赛", 0
    if df.duplicated(subset=["date", "home", "away"]).any():
        return False, "有重复比赛", n
    if old is not None and old.exists():
        try:
            n_old = len(load_fd_csv(old, div=div, season=season))
        except Exception:  # noqa: BLE001 —— 旧文件坏了：新文件能解析就换
            n_old = 0
        if n < n_old:
            return False, f"行数变少（{n_old} → {n}）", n
    return True, "", n


def _calib_age_days(calib: Path, now: pd.Timestamp) -> float | None:
    """校准文件多少天前写的。用文件修改时间（UTC）：文件里的“生成时间”是本地时间（北京时间），直接比会差 8 小时。"""
    if not calib.exists():
        return None
    return (now - pd.Timestamp(calib.stat().st_mtime, unit="s")).total_seconds() / 86400


def maybe_refresh_data(data_dir: str | Path = "data/raw", calib: str | Path = "data/calibration.json",
                       now: pd.Timestamp | None = None, kickoffs: list | None = None, download=None,
                       run_calibrate=None, log=print, state_dir: str | Path | None = None) -> str:
    """返回这次做了什么（一句话）。kickoffs：接下来的开球时间（UTC，不带时区），3 小时内有就不更新。
    download(url) -> bytes、run_calibrate() 可以换掉（测试用）。"""
    from ..data.football_data_uk import fd_url

    now = pd.Timestamp.now(tz="UTC").tz_convert(None) if now is None else pd.Timestamp(now)
    data_dir = Path(data_dir)
    calib = Path(calib)
    state = Path(state_dir) if state_dir else calib.parent
    stamp = state / STAMP_NAME
    if stamp.exists():
        try:
            last = pd.Timestamp(stamp.read_text("utf-8").strip())
        except Exception:  # noqa: BLE001
            last = pd.Timestamp(stamp.stat().st_mtime, unit="s")
        if now - last < pd.Timedelta(hours=MIN_GAP_HOURS):
            return f"数据 {(now - last).total_seconds() / 3600:.0f} 小时前更新过，不用更新"
    soon = [k for k in (kickoffs or []) if k is not None and now <= pd.Timestamp(k) <= now + pd.Timedelta(hours=QUIET_HOURS)]
    if soon:
        return f"{QUIET_HOURS:g} 小时内有 {len(soon)} 场比赛开球，先不更新数据"
    download = download or _download
    season = current_season(now)
    done = []
    for div in ("I1", "I2"):
        target = data_dir / f"{div}_{season}.csv"
        try:
            content = download(fd_url(season, div))
        except Exception as e:  # noqa: BLE001
            done.append(f"{div} 下载失败（{type(e).__name__}）")
            continue
        ok, why, n = check_file(content, target, div, season)
        if not ok:
            done.append(f"{div} 没有替换：{why}")
            continue
        if target.exists() and target.read_bytes() == content:
            done.append(f"{div} 没有变化（{n} 场）")
            continue
        data_dir.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(content)
        if target.exists():
            shutil.copy2(target, target.with_name(target.name + ".bak"))
        tmp.replace(target)
        done.append(f"{div} 已更新（{n} 场）")
    replaced = any("已更新" in x for x in done)
    if not any("下载失败" in x for x in done):
        state.mkdir(parents=True, exist_ok=True)
        stamp.write_text(str(now.floor("s")), "utf-8")  # 下载成功（有没有替换都算），20 小时内不再下载
    msg = "数据更新：" + "；".join(done)
    age = _calib_age_days(calib, now)
    if replaced and (age is None or age > CALIB_DAYS):
        hist = calib.parent / "calibration_history"
        hist.mkdir(parents=True, exist_ok=True)
        if calib.exists():
            shutil.copy2(calib, hist / f"calibration_{time.strftime('%Y%m%d_%H%M%S')}.json")
        if run_calibrate is not None:
            run_calibrate()
            msg += f"；校准已重跑（上次是 {age:.0f} 天前）" if age is not None else "；校准已重跑"
    if log:
        log(msg)
    return msg


__all__ = ["maybe_refresh_data", "check_file", "current_season"]
