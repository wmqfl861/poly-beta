"""赛季按日期自动切换。"""
from datetime import date

from engpoly.config import load_settings, resolve_seasons, season_start_year


def _raw(**kw):
    return {"current_season": "auto", "seasons": {"from": "1920"}, "api_football_season": "auto", **kw}


def test_season_rolls_over_on_the_first_of_july():
    assert season_start_year(date(2027, 6, 30)) == 2026 and season_start_year(date(2027, 7, 1)) == 2027
    r = resolve_seasons(_raw(), date(2027, 8, 15))
    assert r["current_season"] == "2728" and r["api_football_season"] == 2027
    assert r["seasons"][0] == "1920" and r["seasons"][-1] == "2728" and len(r["seasons"]) == 9


def test_same_seasons_as_before_and_explicit_values_kept():
    r = resolve_seasons(_raw(), date(2026, 12, 23))
    assert r["current_season"] == "2627" and r["seasons"] == ["1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
    fixed = {"current_season": "2526", "seasons": ["2425", "2526"], "api_football_season": 2025}
    assert resolve_seasons(dict(fixed), date(2027, 8, 1)) == fixed


def test_shipped_config_resolves():
    cfg = load_settings()
    assert cfg.get("current_season") == cfg.get("seasons")[-1] and len(cfg.get("current_season")) == 4
