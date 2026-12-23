"""没有 config.yaml 时的默认值要和现行设置一致；赛季按日期切换；赛果断更要提示。"""
import copy
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from lpoly import config as C
from lpoly.pipeline import Pipeline

LIVE = yaml.safe_load((Path(__file__).resolve().parents[3] / "settings" / "spain.yaml").read_text(encoding="utf-8"))


def test_defaults_record_the_same_strategy_as_the_live_settings():
    d = C.DEFAULTS
    assert d["betting"]["strategy"] == LIVE["betting"]["strategy"]
    assert d["betting"]["bankroll_scope"] == LIVE["betting"]["bankroll_scope"]
    assert d["odds_api"]["markets"] == LIVE["odds_api"]["markets"]


def test_season_rolls_over():
    cfg = C.resolve_seasons(copy.deepcopy(C.DEFAULTS), date(2027, 8, 20))
    assert cfg["history"]["current_season"] == 2027 and cfg["history"]["seasons"] == list(range(2018, 2028))
    cfg = C.resolve_seasons(copy.deepcopy(C.DEFAULTS), date(2027, 6, 30))
    assert cfg["history"]["current_season"] == 2026
    cfg = copy.deepcopy(C.DEFAULTS)
    cfg["history"].update(seasons=[2025, 2026], current_season=2026)
    assert C.resolve_seasons(cfg, date(2027, 8, 20))["history"]["seasons"] == [2025, 2026]


def _pl(last):
    pl = Pipeline.__new__(Pipeline)
    pl.cfg, pl.divs, pl.health = copy.deepcopy(C.DEFAULTS), ["SP1", "SP2"], []
    pl._results = pd.DataFrame({"div": ["SP1", "SP2"], "date": pd.to_datetime(last)})
    return pl


def test_stale_results_are_reported():
    now = datetime(2026, 12, 23, tzinfo=timezone.utc).date()
    assert _pl(["2026-12-20", "2026-12-21"]).stale_results(now) == []
    msg = _pl(["2026-11-07", "2026-12-21"]).stale_results(now)
    assert len(msg) == 1 and "SP1" in msg[0] and "2026-11-07" in msg[0]
    assert _pl(["2026-05-24", "2026-05-31"]).stale_results(date(2026, 7, 20)) == []     # 休赛期
