"""完整链路回测（evaluate --full）：与正式扫描同一条链路、只用当时之前的数据、入场价来源与两套成本、配对比较。"""
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import requests

from ligue_poly.config import load_config
from ligue_poly.data.espn import CacheMiss, Espn, other_competitions
from ligue_poly.pipeline import Engine, MatchInfo
from ligue_poly.research import harness
from ligue_poly.research import model_lab as ml
from ligue_poly.synthetic import synthetic_league

PERIODS = {"dev": (2015, 2015), "val": (2016, 2016), "recent": (2017, 9999), "test": (2016, 9999)}


def _hist():
    frames = [synthetic_league(lg, n_teams=10, seasons=(2013, 2014, 2015, 2016, 2017), seed=s)[0]
              for lg, s in (("F1", 3), ("F2", 5))]
    return pd.concat(frames, ignore_index=True).sort_values(["date", "league"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path_factory.mktemp("eval"))
    hist = _hist()
    old = dict(harness.PERIODS)
    harness.PERIODS.update(PERIODS)
    try:
        res = harness.run_full(cfg, history=hist, other=pd.DataFrame(), values=None, first_season=2015, refit_days=28,
                               tag="syn", n_boot=200, min_train=100, progress=lambda *a: None)
    finally:
        harness.PERIODS.clear()
        harness.PERIODS.update(old)
    return cfg, hist, res


def test_full_chain_equals_engine_predict_and_is_forward_only(full):
    cfg, hist, res = full
    tab, meta = res["table"], res["summary"]["meta"]
    assert len(tab) and np.allclose(tab[["p_h", "p_d", "p_a"]].sum(axis=1), 1.0)
    assert set(meta["residual"]) == {2015, 2016, 2017}
    for ss, info in meta["residual"].items():  # 第 s 季的修正层只用 s 季之前的比赛训练
        assert pd.Timestamp(info["train_until"]) < pd.Timestamp(f"{ss}-07-01")
    # 与正式链路逐位一致：用"重拟合日之前"的历史 + 同样的修正层乘数，Engine.predict 给出同一个概率
    start = pd.Timestamp(cfg["model"]["residual"]["train_start"])
    for idx in (tab[tab["season"] == 2017].index[5], tab[(tab["season"] == 2016) & (tab["league"] == "F2")].index[3]):
        r = tab.loc[idx]
        d = start + pd.Timedelta(days=28 * ((r["date"] - start).days // 28))
        eng = Engine(cfg)
        eng.load_history(history=hist[hist["date"] < d].copy())
        eng.fit(ref_date=d)
        info = MatchInfo(r["league"], r["home"], r["away"], datetime(r["date"].year, r["date"].month, r["date"].day,
                                                                     19, tzinfo=timezone.utc))
        info.extra["residual"] = {"mult_home": float(r["mult_home"]), "mult_away": float(r["mult_away"])}
        pr = eng.predict(info, use_info=False).pricer
        assert abs(pr.home_win - r["p_h"]) < 1e-9 and abs(pr.total_over(2.5) - r["p_o25"]) < 1e-9
    # 结果文件：逐场表 + 汇总，JSON 合法（NaN 写成 null）
    saved = harness.load_eval(cfg, "syn")
    assert len(saved["table"]) == len(tab)
    js = json.loads((harness.eval_dir(cfg) / "syn.json").read_text(encoding="utf-8"))
    assert js["logloss"] and "measured" in js["bets"] and "half_spread_0.005" in js["bets"]
    # 第二次：统计核心前推命中缓存（只改修正层/特征时不必重跑）
    again = harness.run_full(cfg, history=hist, other=pd.DataFrame(), values=None, first_season=2015, refit_days=28,
                             tag="syn2", n_boot=50, min_train=100, progress=lambda *a: None)
    assert again["summary"]["meta"]["core"]["cache"] == "hit"
    assert np.allclose(again["table"]["p_h"], tab["p_h"])


def test_entry_source_split_and_two_cost_settings():
    bt = pd.DataFrame({"hg": [2, 0], "ag": [1, 0], "p_h": [0.5, 0.45], "p_d": [0.25, 0.3], "p_a": [0.25, 0.25],
                       "p_o25": [0.55, 0.4]})
    for pre in ("open", "close"):
        bt[f"{pre}_ph"], bt[f"{pre}_pd"], bt[f"{pre}_pa"], bt[f"{pre}_po25"] = [0.45, 0.4], [0.28, 0.3], [0.27, 0.3], [0.5, 0.45]
    bt["open_h_src"], bt["open_o25_src"] = ["PSH", "BFEH"], ["P>2.5", "Avg>2.5"]
    t = ml.bet_table(bt, "open")
    x12 = t[t["group"] == "1x2"].groupby("idx")["entry_src"].first()
    assert list(x12) == ["PSH", "BFEH"]
    assert [ml.entry_source_class(s) for s in ("PSH", "P>2.5", "PCAHH", "BFEH", "AvgH", "B365H", None)] == [
        "pinnacle", "pinnacle", "pinnacle", "betfair_ex", "average", "bet365", "unknown"]
    # 默认（标量 0.005）与旧公式逐位相同；按盘口的字典只改对应盘口的成本
    assert np.allclose(t["cost"], ml.polymarket_cost(t["fair"], 0.005))
    t2 = ml.bet_table(bt, "open", half_spread={"1x2": 0.010, "ou25": 0.005})
    same = t2["group"] == "ou25"
    assert np.allclose(t2.loc[same, "cost"], t.loc[same, "cost"])
    assert (t2.loc[~same, "cost"] > t.loc[~same, "cost"]).all()
    cfg = load_config(None)
    assert harness.half_spreads(cfg) == {"1x2": 0.010, "ou25": 0.010, "ah": 0.010}


def test_summary_has_entry_src_rows_and_pinnacle_scope(full):
    cfg, hist, res = full
    tab = res["table"].copy()
    tab["open_h_src"] = np.where(np.arange(len(tab)) % 2 == 0, "PSH", "BFEH")
    tab["open_o25_src"] = "P>2.5"
    old = dict(harness.PERIODS)
    harness.PERIODS.update(PERIODS)
    try:
        s = harness.summarize_table(tab, cfg, n_boot=100)
    finally:
        harness.PERIODS.clear()
        harness.PERIODS.update(old)
    for name in ("half_spread_0.005", "measured"):
        seg = {r["segment"]: r for r in s["bets"][name]["segments"]}
        assert {"ALL", "F1 flag=1", "F2 flag=1", "entry_src pinnacle", "entry_src betfair_ex",
                "F2 flag, Pinnacle entry", "F2 flag, non-Pinnacle entry", "edge 3-5pp", "edge >=12pp"} <= set(seg)
        assert seg["entry_src pinnacle"]["bets"] + seg["entry_src non-pinnacle"]["bets"] == seg["ALL"]["bets"]
        assert s["bets"][name]["pinnacle_only"][0]["bets"] == seg["entry_src pinnacle"]["bets"]
    # 实测成本更高：同一规则下选中的注更少；两套成本下都选中的注，实测成本下的成本都更高
    # （选中注的"平均成本"不一定更高：成本变了，选中的是另一批注——第 3 批 WP-22 换了修正层训练后这里正好反过来）
    a, b = s["bets"]["half_spread_0.005"]["segments"][0], s["bets"]["measured"]["segments"][0]
    assert b["bets"] <= a["bets"]
    old = dict(harness.PERIODS)
    harness.PERIODS.update(PERIODS)
    try:
        test = tab[harness.period_mask(tab, "test")]
    finally:
        harness.PERIODS.clear()
        harness.PERIODS.update(old)
    sa = harness.selected_bets(test, cfg, half_spread=0.005)
    sb = harness.selected_bets(test, cfg, half_spread=harness.half_spreads(cfg))
    both = sa.merge(sb, on=["idx", "group", "label"], suffixes=("_a", "_b"))
    assert len(both) and (both["cost_b"] >= both["cost_a"] - 1e-12).all()


def test_compare_reports_paired_difference(full):
    cfg, hist, res = full
    base = res["table"]
    old = dict(harness.PERIODS)
    harness.PERIODS.update(PERIODS)
    try:
        same = harness.compare_tables(base, base, cfg, n_boot=100)
        assert all(r["diff_1x2"] == 0 and r["diff_ou25"] == 0 for r in same["logloss"])
        better = base.copy()  # 大小球概率向赛果靠近 0.05：配对差为负、区间上限 < 0；胜平负不变
        over = (better["hg"] + better["ag"] > 2.5).to_numpy()
        better["p_o25"] = np.clip(better["p_o25"] + np.where(over, 0.05, -0.05), 0.01, 0.99)
        cmp = harness.compare_tables(better, base, cfg, n_boot=200)
    finally:
        harness.PERIODS.clear()
        harness.PERIODS.update(old)
    t = {(r["league"], r["period"]): r for r in cmp["logloss"]}
    assert t[("F1", "test")]["diff_ou25"] < 0 and t[("F1", "test")]["diff_ou25_ci"][1] < 0
    assert t[("F2", "test")]["diff_1x2"] == 0
    assert cmp["moved"]["p_o25"]["n_changed_1e-6"] > 0 and cmp["moved"]["p_h"]["n_changed_1e-6"] == 0
    assert "diff_clv_ci" in cmp["bets"]["measured"]["all_sources"]


def test_espn_cache_only_never_calls_network(tmp_path):
    class Boom(requests.Session):
        def get(self, *a, **k):
            raise AssertionError("cache_only 不该联网")

    es = Espn(cache_dir=tmp_path, session=Boom(), cache_only=True)
    f = tmp_path / "uefa.europa_scoreboard_dates-2024_limit-1000.json"
    f.write_text(json.dumps({"events": []}))
    os.utime(f, (time.time() - 86400 * 400,) * 2)  # 早已过了缓存时限：只读模式照样用
    assert es.year_events("uefa.europa", 2024) == {"events": []}
    with pytest.raises(CacheMiss):  # 没缓存：按请求失败处理（RequestException 的子类）
        es.year_events("uefa.europa", 2025)
    assert issubclass(CacheMiss, requests.RequestException)
    df = other_competitions(es, [2024, 2025], slugs=("uefa.europa",))  # 没缓存的年份跳过，不报错
    assert df.empty and es.calls == 0
