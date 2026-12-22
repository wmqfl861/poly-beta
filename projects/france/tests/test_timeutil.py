"""时区统一为 UTC（审计 P3-5 / WP-21）：机器在 Asia/Shanghai、UTC 与本地日期不同的时刻（跨日），结果不随本地时区变。"""
import os
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
import requests

from ligue_poly import timeutil
from ligue_poly.config import load_config
from ligue_poly.data import football_data, squad_value
from ligue_poly.pipeline import Engine
from ligue_poly.synthetic import synthetic_league

# 2027-06-30 17:30 UTC = 北京时间 2027-07-01 01:30：本地已是新的一天、新的月份、新的赛季
NOW = datetime(2027, 6, 30, 17, 30, tzinfo=timezone.utc)


@pytest.fixture
def shanghai_cross_day(monkeypatch):
    old = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    time.tzset()
    monkeypatch.setattr(timeutil, "utc_now", lambda: NOW)
    yield
    if old is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old
    time.tzset()


def test_season_and_fit_cutoff_follow_utc_not_local_date(shanghai_cross_day, tmp_path):
    assert timeutil.utc_today() == date(2027, 6, 30)
    # UTC 仍是 6 月 30 日 → 2026-27 赛季；按本地日期（7 月 1 日）会提前切到 2027
    assert football_data.current_season() == 2026
    assert football_data.current_season(date(2027, 7, 1)) == 2027
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    hist, _ = synthetic_league("F1", seed=3)
    eng = Engine(cfg)
    eng.load_history(history=hist)
    eng.fit()
    # 默认截止 = UTC 的明天（2027-07-01），不是本地的明天（2027-07-02）
    assert eng.models["F1"].ref_date == pd.Timestamp("2027-07-01")
    # 报告"生成于"按 timezone_display 显示（北京时间 01:30），与机器时区无关
    assert timeutil.display_now("Asia/Shanghai").strftime("%Y-%m-%d %H:%M") == "2027-07-01 01:30"
    assert timeutil.display_now("UTC").strftime("%Y-%m-%d %H:%M") == "2027-06-30 17:30"


def test_squad_value_refresh_age_uses_epoch_seconds(shanghai_cross_day, tmp_path, monkeypatch):
    calls = []

    def fake_get(url, timeout=None):
        calls.append(url)
        raise requests.ConnectionError("不该请求")

    monkeypatch.setattr(squad_value.requests, "get", fake_get)
    for name in squad_value.TABLES:
        p = tmp_path / f"{name}.csv.gz"
        p.write_bytes(b"x")
        t = time.time() - (7 * 86400 - 4 * 3600)  # 6 天 20 小时前：7 天时限内（以前在北京时间下会被当成 7 天 4 小时）
        os.utime(p, (t, t))
    squad_value.download(tmp_path, max_age_days=7.0)
    assert calls == []
    old = time.time() - 8 * 86400
    for name in squad_value.TABLES:
        os.utime(tmp_path / f"{name}.csv.gz", (old, old))
    squad_value.download(tmp_path, max_age_days=7.0)
    assert len(calls) == len(squad_value.TABLES)  # 真的过期了才请求（失败时沿用旧文件）


def test_monthly_values_default_end_is_utc_month(shanghai_cross_day, tmp_path, monkeypatch):
    """月度身价表默认到 UTC 当月（6 月），不会因为本地已是 7 月 1 日多出一个月。"""
    from ligue_poly.model import residual

    seen = {}

    def fake_carry(pv, months, max_age_days=365, min_players=12):
        seen["months"] = months
        return pd.DataFrame(), {"carried": False}

    tm = tmp_path / "cache" / "transfermarkt"
    tm.mkdir(parents=True)
    (tm / "player_valuations.csv.gz").write_bytes(b"x")
    monkeypatch.setattr(squad_value, "load_valuations", lambda cache: pd.DataFrame())
    monkeypatch.setattr(squad_value, "squad_values_carry", fake_carry)
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    residual.monthly_values(cfg, pd.Timestamp("2027-01-15"))
    assert seen["months"][-1] == pd.Timestamp("2027-06-01")
    assert timedelta(0) < NOW - datetime(2027, 6, 30, tzinfo=timezone.utc) < timedelta(days=1)
