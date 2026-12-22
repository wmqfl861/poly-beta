"""A12：D 段评估代码（engpoly/research/d_eval.py）。全部用合成数据和临时库。"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from engpoly.research import d_eval as de
from engpoly.storage import DB

iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
OPTIONS = [("moneyline", "home_win", None, None), ("moneyline", "draw", None, None),
           ("moneyline", "away_win", None, None), ("totals", "total_over", None, 2.5)]


def _rows_for_match(mk, ko, league="ELC", kind="post_lineup", scheme="base+adj", p_mid=None, p_model=None,
                    spread=0.02, close_spread=0.02, close_shift=0.0, src="fixtures", pre=None, close=True,
                    options=OPTIONS, decision_mid=None):
    """一场比赛：kind 时点的记录（scheme 和 base 两个方案）+ 收盘记录（+ 可选的 pre_close）。"""
    rows = []
    t_rec = ko - pd.Timedelta(minutes=50) if kind == "post_lineup" else ko - pd.Timedelta(days=1)
    for k, (fam, sk, side, line) in enumerate(options):
        tok = f"{mk}-{k}"
        m = (p_mid or [0.45, 0.27, 0.28, 0.50])[k % 4]
        pm = (p_model or [m + 0.05, m, m - 0.03, m + 0.02])[k % 4]
        for sch in {scheme, "base"}:
            rows.append(dict(record_id=f"{tok}-{kind}-{sch}", created_utc=iso(t_rec), kind=kind, scheme=sch,
                             league=league, match_key=mk, home="H", away="A", kickoff_utc=iso(ko),
                             kickoff_source=src, token_id=tok, family=fam, sel_kind=sk, sel_side=side, sel_line=line,
                             p_model=pm, bid=m - spread / 2, ask=m + spread / 2))
        if decision_mid is not None:
            rows.append(dict(record_id=f"{tok}-decision-{scheme}", created_utc=iso(ko - pd.Timedelta(days=1)),
                             kind="decision", scheme=scheme, league=league, match_key=mk, kickoff_utc=iso(ko),
                             kickoff_source=src, token_id=tok, family=fam, sel_kind=sk, sel_side=side, sel_line=line,
                             p_model=pm, bid=decision_mid - 0.01, ask=decision_mid + 0.01))
        if close:
            c = m + close_shift
            rows.append(dict(record_id=f"{tok}-close", created_utc=iso(ko - pd.Timedelta(minutes=5)), kind="close",
                             scheme="market", league=league, match_key=mk, kickoff_utc=iso(ko), kickoff_source=src,
                             token_id=tok, family=fam, sel_kind=sk, sel_side=side, sel_line=line,
                             bid=c - close_spread / 2, ask=c + close_spread / 2))
        for j, (mins, b, a) in enumerate(pre or []):
            rows.append(dict(record_id=f"{tok}-pre{j}", created_utc=iso(ko - pd.Timedelta(minutes=mins)), kind="pre_close",
                             scheme="market", league=league, match_key=mk, kickoff_utc=iso(ko), kickoff_source=src,
                             token_id=tok, family=fam, sel_kind=sk, sel_side=side, sel_line=line, bid=b, ask=a))
    return rows


def _db(tmp_path, rows, results):
    db = DB(tmp_path / "t.db")
    db.insert_rows("shadow_records", rows)
    db.insert_rows("shadow_results", [{"match_key": mk, "league": "ELC", "hg": h, "ag": a} for mk, (h, a) in results.items()])
    return db


# ---------------------------------------------------------------- 统计工具
def test_known_slope_is_recovered_and_only_dependent_is_truncated():
    rng = np.random.default_rng(3)
    n_m, per = 200, 4
    mk = np.repeat([f"m{i}" for i in range(n_m)], per)
    p0 = rng.uniform(0.2, 0.8, n_m * per)
    d = rng.normal(0, 0.25, n_m * per)
    lp = np.log(p0 / (1 - p0))
    pm = 1 / (1 + np.exp(-(lp + d)))
    pc = 1 / (1 + np.exp(-(lp + 0.4 * d + rng.normal(0, 0.05, n_m * per))))
    r = de.convergence(pd.DataFrame({"match_key": mk, "mid": p0, "p_model": pm, "p_close": pc}))
    assert abs(r["slope"] - 0.4) < 0.03 and r["se"] < 0.02 and r["p_one_sided"] < 1e-6
    # 自变量很大（模型离谱）时不截：y 被截在 ±0.5，x 原样进回归
    rows = pd.DataFrame({"match_key": ["a", "a", "b", "b", "c", "c"], "mid": [0.5] * 6,
                         "p_model": [0.99, 0.01, 0.9, 0.1, 0.6, 0.4], "p_close": [0.95, 0.05, 0.7, 0.3, 0.55, 0.45]})
    got = de.convergence(rows)
    lp = de._logit(rows["mid"])
    y = np.clip(de._logit(rows["p_close"]) - lp, -0.5, 0.5)
    x = de._logit(rows["p_model"]) - lp
    assert np.abs(x).max() > 4                                   # 没有截
    want = np.polyfit(x, y, 1)
    assert got["slope"] == pytest.approx(want[0], rel=1e-12) and got["intercept"] == pytest.approx(want[1], abs=1e-12)


def test_cr1_matches_hand_computation():
    y = np.array([0.3, -0.1, 0.2, 0.5, 0.0, -0.2, 0.4])
    x = np.array([1.0, -0.5, 0.2, 1.5, 0.1, -1.0, 0.8])
    g = ["a", "a", "b", "b", "b", "c", "c"]
    r = de.ols_cr1(y, x, g)
    # 手算：β = (X'X)⁻¹X'y；肉 = Σ_g (Σ_i x_i u_i)(Σ_i x_i u_i)'；V = G/(G−1)·(N−1)/(N−K)·A⁻¹ 肉 A⁻¹
    X = [[1.0, xi] for xi in x]
    A = [[sum(X[i][a] * X[i][b] for i in range(7)) for b in range(2)] for a in range(2)]
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    Ai = [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
    Xy = [sum(X[i][a] * y[i] for i in range(7)) for a in range(2)]
    beta = [Ai[a][0] * Xy[0] + Ai[a][1] * Xy[1] for a in range(2)]
    u = [y[i] - beta[0] - beta[1] * x[i] for i in range(7)]
    meat = [[0.0, 0.0], [0.0, 0.0]]
    for grp in ("a", "b", "c"):
        s = [sum(X[i][a] * u[i] for i in range(7) if g[i] == grp) for a in range(2)]
        for a in range(2):
            for b in range(2):
                meat[a][b] += s[a] * s[b]
    M = np.array(Ai) @ np.array(meat) @ np.array(Ai) * (3 / 2) * (6 / 5)
    assert r["slope"] == pytest.approx(beta[1], rel=1e-12) and r["n_clusters"] == 3
    assert r["se"] == pytest.approx(np.sqrt(M[1, 1]), rel=1e-12)
    assert r["se_intercept"] == pytest.approx(np.sqrt(M[0, 0]), rel=1e-12)


def test_cluster_bootstrap_and_holm():
    vals, grp = [0.1, 0.3, -0.2, 0.05, 0.0], ["a", "a", "b", "c", "c"]
    b1 = de.cluster_boot_mean(vals, grp)
    assert b1["mean"] == pytest.approx(np.mean(vals)) and b1["n"] == 5 and b1["n_clusters"] == 3
    assert b1 == de.cluster_boot_mean(vals, grp)                 # 种子 7：结果固定
    assert b1["lo"] <= b1["mean"] <= b1["hi"]
    h = de.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20})
    assert h["a"]["significant"] and not h["c"]["significant"] and not h["b"]["significant"]
    assert h["a"]["threshold"] == pytest.approx(0.0125) and h["c"]["threshold"] == pytest.approx(0.05 / 3)
    assert [round(h[k]["p_holm"], 6) for k in "acbd"] == [0.04, 0.09, 0.09, 0.2]
    assert de.taker_cost([0.5])[0] == pytest.approx(0.5 + 0.05 * 0.25)


# ---------------------------------------------------------------- 排除和计数
def test_wide_spread_records_are_excluded_and_counted(tmp_path):
    ko = pd.Timestamp("2026-12-20 15:00", tz="UTC")
    rows = _rows_for_match("m1", ko) + _rows_for_match("m2", ko, spread=0.05)        # m2 首发后价差 5 分
    rows += _rows_for_match("m3", ko, src="gamma")                                     # 开球时间不是赛程核实的
    rows += _rows_for_match("m4", ko, close=False)                                     # 时段没跑：没有收盘记录
    db = _db(tmp_path, rows, {"m1": (1, 0), "m2": (2, 2), "m3": (0, 1), "m4": (1, 1)})
    c = de.counts(db, ["ELC_post_adj"])["ELC_post_adj"]
    assert c["excl_spread_gt_4c_tokens"] == 4 and c["excl_kickoff_source_matches"] == 1
    assert c["excl_no_close_record_tokens"] == 4 and c["valid_matches"] == 1 and not c["reached"]
    p = de.build_panel(*de.load_records(db), de.TESTS["ELC_post_adj"])
    assert set(p.rows["match_key"]) == {"m1"} and len(p.rows) == 4


def test_close_spread_too_wide_falls_back_to_pre_close(tmp_path):
    ko = pd.Timestamp("2026-12-20 15:00", tz="UTC")
    pre = [(25, 0.40, 0.42), (12, 0.43, 0.45), (9, 0.30, 0.40), (40, 0.10, 0.11)]   # 最后一条合格的是 12 分钟前
    rows = _rows_for_match("m1", ko, close_spread=0.07, pre=pre)
    rows += _rows_for_match("m2", ko, close_spread=0.07, pre=[(9, 0.30, 0.40), (40, 0.10, 0.11)])  # 没有合格的
    db = _db(tmp_path, rows, {"m1": (1, 0), "m2": (0, 0)})
    cp = de.closing_prices(de.load_records(db)[0]).set_index("token_id")
    assert cp.loc["m1-0", "close_src"] == "pre_close" and cp.loc["m1-0", "p_close"] == pytest.approx(0.44)
    assert cp.loc["m2-0", "close_src"] == "too_wide" and pd.isna(cp.loc["m2-0", "p_close"])
    c = de.counts(db, ["ELC_post_adj"])["ELC_post_adj"]
    assert c["close_from_pre_close_tokens"] == 4 and c["excl_close_too_wide_tokens"] == 4 and c["valid_matches"] == 1


def test_spread_market_pairing_and_one_bet_per_market(tmp_path):
    m = "elc-a-b"
    assert de.spread_market_key(m, "home", -1.5) == de.spread_market_key(m, "away", 1.5) == (m, "home", 1.5)
    assert de.spread_market_key(m, "away", -1.5) == de.spread_market_key(m, "home", 1.5) == (m, "away", 1.5)
    assert de.spread_market_key(m, "home", -1.5) != de.spread_market_key(m, "away", -1.5)
    ko = pd.Timestamp("2026-12-20 15:00", tz="UTC")
    opts = [("spreads", "spread", "home", -1.5), ("spreads", "spread", "away", 1.5),
            ("spreads", "spread", "away", -1.5), ("spreads", "spread", "home", 1.5)]
    rows = _rows_for_match(m, ko, kind="decision", scheme="base", options=opts, p_mid=[0.30, 0.70, 0.12, 0.88],
                           p_model=[0.40, 0.78, 0.20, 0.80], spread=0.02)
    db = _db(tmp_path, rows, {m: (2, 0)})
    spec = dataclasses.replace(de.TESTS["ELC_spread_decision_base"], n_required=1)
    p = de.build_panel(*de.load_records(db), spec)
    assert sorted(p.rows["sel_line"]) == [-1.5, -1.5]                  # (a) 每个市场只用负让球那一面
    bets = de.taker_bets(p)
    # 主队 −1.5 市场：两面都满足（边际 0.079、0.060），只取边际大的那面；客队 −1.5 市场：只有 −1.5 那面满足
    assert sorted(zip(bets["sel_side"], bets["sel_line"])) == [("away", -1.5), ("home", -1.5)]


# ---------------------------------------------------------------- 样本量纪律
def test_refuses_to_compute_before_sample_size_and_logs_runs(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    ko0 = pd.Timestamp("2026-12-20 15:00", tz="UTC")
    rows, results = [], {}
    for i in range(8):
        ko = ko0 + pd.Timedelta(days=i)
        mids = list(rng.uniform(0.25, 0.6, 4))
        rows += _rows_for_match(f"m{i}", ko, p_mid=mids, p_model=[x + 0.06 for x in mids], close_shift=0.01,
                                decision_mid=0.4)
        results[f"m{i}"] = (int(rng.integers(0, 3)), int(rng.integers(0, 3)))
    db = _db(tmp_path, rows, results)
    with pytest.raises(de.SampleNotReached):
        de.evaluate(db, "ELC_post_adj", writer=db, now=pd.Timestamp("2027-01-01", tz="UTC"))
    assert db.query("SELECT COUNT(*) AS n FROM d_eval_runs")["n"].iloc[0] == 0
    with pytest.raises(de.SampleNotReached):
        de.final_holm({})
    # 到了样本量（这里把登记样本量换成 5 场来测）：允许计算，记一行
    monkeypatch.setitem(de.TESTS, "ELC_post_adj", dataclasses.replace(de.TESTS["ELC_post_adj"], n_required=5))
    out = de.evaluate(db, "ELC_post_adj", writer=db, now=pd.Timestamp("2027-01-01", tz="UTC"))
    assert out["status"] == "sample_reached" and out["n_matches"] == 5
    assert out["convergence"]["n_obs"] == 20 and out["taker_clv"]["n"] > 0
    assert "placebo" in out["report_only"] and "base_scheme" in out["report_only"]
    runs = db.query("SELECT * FROM d_eval_runs")
    assert len(runs) == 1 and runs["n_matches"].iloc[0] == 5 and runs["scheme"].iloc[0] == "base+adj"
    assert runs["code_sha256"].iloc[0] == de.code_sha256()
    # 到 2028-06-30 仍不够：按当时样本算，标“样本不足”
    monkeypatch.setitem(de.TESTS, "ELC_post_adj", dataclasses.replace(de.TESTS["ELC_post_adj"], n_required=300))
    late = de.evaluate(db, "ELC_post_adj", now=pd.Timestamp("2028-07-01", tz="UTC"))
    assert late["status"] == "deadline_insufficient" and late["n_matches"] == 8


def test_counts_mode_reads_only(tmp_path):
    ko = pd.Timestamp("2026-12-20 15:00", tz="UTC")
    db = _db(tmp_path, _rows_for_match("m1", ko), {"m1": (1, 0)})
    path = tmp_path / "t.db"
    before = path.read_bytes()
    c = de.counts(de.open_readonly(path))
    assert set(c) == set(de.TESTS) and c["ELC_post_adj"]["valid_matches"] == 1
    assert path.read_bytes() == before                                     # 条数模式不写库
    assert "有效比赛 1 / 300" in de.format_counts(c)
    with pytest.raises(Exception):
        de.open_readonly(path).query("INSERT INTO d_eval_runs(test_id) VALUES ('x')")
