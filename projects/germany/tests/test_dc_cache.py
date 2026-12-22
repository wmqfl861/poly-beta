"""F23 第 3 行：DC 滚动缓存的参数指纹和补洞（合成数据，不联网）。"""
import pandas as pd
import pytest

from blpoly.model import goal_glm as gg
from blpoly.model.simulate import simulate_league

PARAMS = {"half_life_days": 180.0, "kappa": 3.0, "xg_weight": 0.6}


@pytest.fixture(scope="module")
def hist():
    h, _ = simulate_league(seasons=3, seed=5, league="BL1")
    return h


def test_fingerprint_mismatch_raises_and_legacy_is_adopted(tmp_path, hist):
    now = pd.Timestamp(hist["date"].max()) + pd.Timedelta(days=3)
    cache = tmp_path / "dc_wf_BL1.csv"
    start = str((hist["date"].min() + pd.Timedelta(days=200)).date())
    first = gg.dc_history(hist, "BL1", cache, PARAMS, now, start=start)
    assert len(first) > 100 and set(first["fp"]) == {gg.dc_fingerprint(PARAMS, start)}
    with pytest.raises(gg.DCCacheMismatch, match="参数指纹"):
        gg.dc_history(hist, "BL1", cache, {**PARAMS, "kappa": 0.3}, now, start=start)
    legacy = pd.read_csv(cache).drop(columns=["fp"])                    # 12-21 以前的旧文件：没有指纹，当作一致
    legacy.to_csv(cache, index=False, float_format="%.5f")
    again = gg.dc_history(hist, "BL1", cache, PARAMS, now, start=start)
    assert len(again) == len(first)


def test_holes_are_filled_without_touching_cached_rows(tmp_path, hist):
    now = pd.Timestamp(hist["date"].max()) + pd.Timedelta(days=3)
    cache = tmp_path / "dc_wf_BL1.csv"
    start = str((hist["date"].max() - pd.Timedelta(days=120)).date())
    full = gg.dc_history(hist, "BL1", cache, PARAMS, now, start=start)
    before = cache.read_text(encoding="utf-8").splitlines()
    # 模拟「同一天里晚进来的比赛」：缓存里删掉两场（日期不晚于缓存最后一天），历史里还在
    d = pd.read_csv(cache, parse_dates=["date"])
    victims = d.iloc[[5, 40]][["date", "home", "away"]]
    d.drop(index=[5, 40]).to_csv(cache, index=False, float_format="%.5f")
    got = gg.dc_history(hist, "BL1", cache, PARAMS, now, start=start)
    assert len(got) == len(full)
    m = got.merge(victims, on=["date", "home", "away"])
    assert len(m) == 2 and m["lam_h"].notna().all()
    after = cache.read_text(encoding="utf-8").splitlines()
    kept = [x for i, x in enumerate(before[1:]) if i not in (5, 40)]
    assert after[1:len(kept) + 1] == kept                               # 已缓存的行原样在前，一格不动
