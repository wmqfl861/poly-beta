"""滚动校准（β / k / θ）和模型 × Polymarket 融合定价。"""
import numpy as np
import pandas as pd

from calcio_edge.backtest import calibrate, combo
from calcio_edge.backtest.real import stretch_rates
from calcio_edge.data.history import add_proxy_xg
from calcio_edge.live.scanner import ScanConfig, scan
from calcio_edge.model.markets import Market, fair_value, one_x_two
from calcio_edge.model.scoreline import score_matrix

from conftest import SEASONS  # noqa: F401
from test_pipeline import _pm_market


def test_fast_probs_match_score_matrix():
    lam, mu, rho, th = np.array([1.6, 0.9, 2.2]), np.array([1.1, 1.4, 0.5]), np.array([-0.08, 0.05, -0.12]), np.array([0.03, 0.0, -0.01])
    fast = calibrate.fast_probs(lam, mu, rho, th)
    for i in range(3):
        P = score_matrix(lam[i], mu[i], rho[i], th[i], max_goals=10)
        ref = (*one_x_two(P), fair_value(P, Market("total", 2.5)), fair_value(P, Market("btts")))
        assert np.allclose(ref, [x[i] for x in fast], atol=1e-12)
    a, b = calibrate.stretch_arr(1.6, 1.1, 0.3)
    assert np.allclose((a, b), stretch_rates(1.6, 1.1, 0.3)) and abs(a + b - 2.7) < 1e-12 and a / b > 1.6 / 1.1


def _synthetic_preds(beta_true, n_weeks=60, per_week=10, seed=0):
    """模型给的强弱差被压扁了：真实进球率 = 把模型的 λ/μ 拉伸 beta_true。"""
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_weeks):
        d = pd.Timestamp("2025-01-06") + pd.Timedelta(days=7 * w + 2)
        for _ in range(per_week):
            lam, mu = rng.uniform(0.8, 2.0), rng.uniform(0.7, 1.6)
            tl, tm = stretch_rates(lam, mu, beta_true)
            rows.append({"date": d, "league": "L", "lam": lam, "mu": mu, "rho": 0.0, "t_bar": 2.6,
                         "hg": rng.poisson(tl), "ag": rng.poisson(tm)})
    return pd.DataFrame(rows)


def test_wf_calibration_recovers_stretch_and_uses_only_past():
    pred = _synthetic_preds(0.4)
    tab = calibrate.wf_calibration(pred, ks=(1.0,), thetas=(0.0,), min_matches=150)
    assert tab["week_start"].min() >= pd.Timestamp("2025-01-06") + pd.Timedelta(weeks=15)  # 攒够 150 场才开始
    assert calibrate.params_on(tab, tab["week_start"].max(), "L")["beta"] >= 0.2
    # 只用过去：改掉最后一周的结果，最后一周（和之前）的参数不变
    p2 = pred.copy()
    last = p2["date"] == p2["date"].max()
    p2.loc[last, "hg"] = 9
    tab2 = calibrate.wf_calibration(p2, ks=(1.0,), thetas=(0.0,), min_matches=150)
    m = tab["week_start"] <= p2["date"].max()
    assert tab[m].reset_index(drop=True).equals(tab2[tab2["week_start"] <= p2["date"].max()].reset_index(drop=True))


def test_combo_fit_recovers_model_weight():
    rng = np.random.default_rng(1)
    n = 6000
    truth = rng.uniform(0.15, 0.85, n)
    lt = np.log(truth / (1 - truth))
    mid = 1 / (1 + np.exp(-(lt + rng.normal(0, 0.35, n))))
    model = 1 / (1 + np.exp(-(lt + rng.normal(0, 0.35, n))))
    y = (rng.uniform(size=n) < truth).astype(float)
    rows = pd.DataFrame({"联赛": "serie_a", "类型": "1x2", "中间价": mid, "公允价": model, "YES结果": y})
    c = combo.fit_table(rows)["serie_a"]["1x2"]
    assert 0.3 < c["b"] < 0.7  # 两个同样准、误差独立的信号：各占一半左右
    useless = rows.assign(公允价=rng.uniform(0.1, 0.9, n))
    assert abs(combo.fit_table(useless)["serie_a"]["1x2"]["b"]) < 0.1  # 没用的模型拿不到权重
    assert combo.fit_table(rows.head(30)) == {}  # 样本太少不拟合


def test_tables_by_day_no_lookahead():
    rows = pd.DataFrame({"联赛": "serie_a", "类型": "1x2", "中间价": 0.5, "公允价": 0.6,
                         "YES结果": [1.0, 0.0] * 50, "开球": pd.date_range("2026-01-01", periods=100, freq="6h")})
    days = [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-20"), pd.Timestamp("2026-02-01")]
    t = combo.tables_by_day(rows, days, min_rows=60)
    assert t[days[0]] == {}  # 此前只有 16 个盘口
    assert t[days[1]]["serie_a"]["1x2"]["n"] == int((rows["开球"] < days[1] - combo.SETTLE_LAG).sum())
    assert combo.pick({"2": {"serie_a": {"1x2": {"x": 1}}}, "24": {}}, "serie_a", "1x2", 30.0) == {"x": 1}


def test_scanner_combo_pricing(history):
    """融合模式：b = 0 时公允价 = PM 中间价（不下注）；b = 1、a = 1 时等于模型价。只有一边报价的盘口不定价。"""
    df, _ = add_proxy_xg(history)
    now = history.date.max() + pd.Timedelta(days=1)
    ko = (now + pd.Timedelta(days=1)).isoformat() + "Z"
    ev = {"title": "A00 vs. A01", "markets": [
        {**_pm_market("Will A00 win on 2026-01-15?", "moneyline", ["Yes", "No"], ["a1", "a2"]), "gameStartTime": ko},
        _pm_market("Will A00 vs. A01 end in a draw?", "moneyline", ["Yes", "No"], ["a3", "a4"]),
        _pm_market("Will A01 win on 2026-01-15?", "moneyline", ["Yes", "No"], ["a5", "a6"])]}

    def book(token):
        if token in ("a5", "a6"):  # 客胜只有卖单：没有中间价
            return {"bids": [], "asks": [(0.40 if token == "a5" else 0.65, 100.0)]}
        if token in ("a1", "a3"):
            return {"bids": [(0.29, 100.0)], "asks": [(0.31, 100.0)]}
        return {"bids": [(0.69, 100.0)], "asks": [(0.71, 100.0)]}

    def run(coef):
        cfg = ScanConfig(bankroll=1000, combo={"24": {"serie_a": {"1x2": coef}}})
        return scan(df, {"serie_a": [ev]}, book, cfg=cfg, now=now).set_index("token")

    s0 = run({"c": 0.0, "a": 1.0, "b": 0.0})
    assert abs(s0.loc["a1", "公允价"] - 0.30) < 1e-9 and abs(s0.loc["a2", "公允价"] - 0.70) < 1e-9
    assert (s0["动作"] == "观望").all()  # 完全相信 PM：没有优势
    assert pd.isna(s0.loc["a5", "PM中间价"]) and "不定价" in s0.loc["a5", "定价来源"]
    s1 = run({"c": 0.0, "a": 1.0, "b": 1.0})
    assert abs(s1.loc["a1", "公允价"] - s1.loc["a1", "模型价"]) < 1e-9
    assert s1.loc["a5", "动作"] == "观望"  # 没有中间价，模型再便宜也不下


def test_per_league_hyperparameters(history):
    """超参数可以按联赛给：同值的字典 = 标量；不同值时各联赛按自己的设定拟合（两个联赛仍一起拟合）。"""
    from calcio_edge.model.dixon_coles import fit_dixon_coles

    df, _ = add_proxy_xg(history)
    lgs = sorted(df["league"].unique())
    assert len(lgs) == 2
    ref = df["date"].max() + pd.Timedelta(days=1)
    kw = dict(ref_date=ref, half_life_days=120, xg_weight=0.5, prior_sd=0.6, level_half_life_days=45, level_from_goals=True)
    m1 = fit_dixon_coles(df, **kw)
    m2 = fit_dixon_coles(df, **{k: ({lg: v for lg in lgs} if k != "ref_date" else v) for k, v in kw.items()})
    assert np.allclose(m1.attack, m2.attack) and np.allclose(m1.intercept, m2.intercept)
    m3 = fit_dixon_coles(df, ref_date=ref, half_life_days={lgs[0]: 60, lgs[1]: 240}, xg_weight={lgs[0]: 0.0, lgs[1]: 0.9},
                         prior_sd={lgs[0]: 0.3, lgs[1]: 1.2}, level_half_life_days={lgs[0]: 30, lgs[1]: None},
                         level_from_goals={lgs[0]: True, lgs[1]: False})
    assert set(m3.info["mean_total"]) == set(lgs) and not np.allclose(m1.attack, m3.attack)


def test_scoreline_tilt():
    """比分形状修正：系数为 0 不变；c00 < 0 让 0-0 变少；平局修正随两队接近程度变；总和仍为 1；估计能找回真实系数。"""
    from calcio_edge.backtest.calibrate import fast_matrices, fit_tilt
    from calcio_edge.model.scoreline import apply_tilt

    P = score_matrix(1.3, 1.1, -0.05, 0.0, max_goals=10)
    assert apply_tilt(P, None) is P and apply_tilt(P, {"c00": 0.0, "cd": 0.0, "cdc": 0.0, "c1": 0.0}) is P
    Q = apply_tilt(P, {"c00": -0.2, "cd": 0.1, "cdc": 0.3, "c1": 0.2})
    assert abs(Q.sum() - 1) < 1e-12 and Q[0, 0] < P[0, 0] and Q[2, 1] > P[2, 1] and Q[2, 2] > P[2, 2]
    close = score_matrix(1.3, 1.25, 0.0, 0.0, max_goals=10)
    lopsided = score_matrix(2.6, 0.6, 0.0, 0.0, max_goals=10)
    up = lambda M: np.trace(apply_tilt(M, {"cdc": 0.5})) / np.trace(M)  # noqa: E731
    assert up(close) > 1 > up(lopsided)  # 实力接近时平局变多，悬殊时变少
    # 合成数据：真实比分来自加了修正的分布 → 能大致估回系数
    rng = np.random.default_rng(3)
    n = 4000
    lam, mu = rng.uniform(0.8, 2.0, n), rng.uniform(0.6, 1.6, n)
    P0 = fast_matrices(lam, mu, np.zeros(n), 0.0)
    true = {"c00": -0.3, "cd": 0.15, "cdc": 0.4, "c1": 0.25}
    P1 = apply_tilt(P0, true)
    flat = P1.reshape(n, -1)
    draws = np.array([rng.choice(flat.shape[1], p=row / row.sum()) for row in flat])
    hg, ag = draws // P1.shape[1], draws % P1.shape[1]
    est = fit_tilt(P0, hg, ag, sd=10.0)
    for k, v in true.items():
        assert abs(est[k] - v) < 0.15, (k, est[k], v)


def test_wf_calibration_includes_tilt():
    pred = _synthetic_preds(0.0, n_weeks=70, per_week=10)
    tab = calibrate.wf_calibration(pred, ks=(1.0,), thetas=(0.0,), min_matches=150)
    assert {"c00", "cd", "cdc", "c1"} <= set(tab.columns)
    p = calibrate.params_on(tab, tab["week_start"].max(), "L")
    assert set(p["tilt"]) == {"c00", "cd", "cdc", "c1"}
    early = tab[tab["n"] < calibrate.TILT_MIN]
    assert (early[["c00", "cd", "cdc", "c1"]] == 0).all().all()  # 样本不够时不修正


def test_italy_match_features():
    """意大利特有因素：距离、跨海、同城德比、升班马、赛季末没有目标。"""
    from calcio_edge.model.italy import match_features

    rows = []
    teams = ["Milan", "Inter", "Cagliari", "Napoli"]
    d0 = pd.Timestamp("2025-08-20")
    k = 0
    for r in range(38):  # 一个完整赛季，4 队双循环凑 38 轮（只为测试积分榜）
        h, a = teams[r % 4], teams[(r + 1 + r // 4) % 4]
        if h == a:
            a = teams[(r + 2) % 4]
        rows.append({"date": d0 + pd.Timedelta(days=7 * r), "league": "serie_a", "season": "2526", "home": h, "away": a,
                     "hg": 3 if h == "Inter" else 0, "ag": 0})
        k += 1
    prev = [{"date": pd.Timestamp("2025-03-01"), "league": "serie_b", "season": "2425", "home": "Cagliari", "away": "Napoli",
             "hg": 1, "ag": 1}]
    hist = pd.DataFrame(prev + rows)
    fx = pd.DataFrame([{"date": pd.Timestamp("2025-09-01"), "league": "serie_a", "home": "Milan", "away": "Inter"},
                       {"date": pd.Timestamp("2025-09-01"), "league": "serie_a", "home": "Milan", "away": "Cagliari"}])
    f = match_features(hist, fx)
    assert f.loc[0, "derby_city"] == 1 and f.loc[0, "dist"] == 0 and f.loc[0, "island"] == 0
    assert f.loc[1, "island"] == 1 and 6 < f.loc[1, "dist"] < 8  # 米兰到卡利亚里约 700 公里，跨海
    assert f.loc[1, "prom_a"] == 1 and f.loc[0, "prom_a"] == 0  # 卡利亚里上赛季在意乙


def test_scanner_kinds_filter(history):
    """只做指定盘口：其余盘口照样定价、记录，但不下单。"""
    df, _ = add_proxy_xg(history)
    now = history.date.max() + pd.Timedelta(days=1)
    ko = (now + pd.Timedelta(days=1)).isoformat() + "Z"
    ev = {"title": "A00 vs. A01", "markets": [
        {**_pm_market("Will A00 win on 2026-01-15?", "moneyline", ["Yes", "No"], ["a1", "a2"]), "gameStartTime": ko},
        _pm_market("A00 vs. A01: O/U 2.5", "totals", ["Over", "Under"], ["t1", "t2"], line=2.5)]}

    def cheap(token):  # 每个盘口都便宜到一定会下
        return {"bids": [(0.01, 100.0)], "asks": [(0.02, 100.0)]}

    all_ = scan(df, {"serie_a": [ev]}, cheap, cfg=ScanConfig(bankroll=1000, fair_band=(0.0, 1.0), price_band=(0.0, 1.0), edge_max=1.0), now=now)
    only = scan(df, {"serie_a": [ev]}, cheap, cfg=ScanConfig(bankroll=1000, fair_band=(0.0, 1.0), price_band=(0.0, 1.0), edge_max=1.0,
                                                            kinds=("1x2",)), now=now)
    acted = lambda s, t: (s.set_index("token").loc[t, "动作"] != "观望")  # noqa: E731
    assert acted(all_, "t1") or acted(all_, "t2")
    assert not acted(only, "t1") and not acted(only, "t2") and len(only) == len(all_)



def test_scanner_act_window(history):
    """只对离开球一定小时数内的比赛下单：时段外照样定价、记录，但不下单。"""
    df, _ = add_proxy_xg(history)
    now = history.date.max() + pd.Timedelta(days=1)

    def ev_at(hours):
        ko = (now + pd.Timedelta(hours=hours)).isoformat() + "Z"
        return {"title": "A00 vs. A01", "markets": [
            {**_pm_market("Will A00 win on 2026-01-15?", "moneyline", ["Yes", "No"], ["a1", "a2"]), "gameStartTime": ko}]}

    def cheap(token):
        return {"bids": [(0.01, 100.0)], "asks": [(0.02, 100.0)]}

    cfg = dict(bankroll=1000, fair_band=(0.0, 1.0), price_band=(0.0, 1.0), edge_max=1.0, act_hours=(1.0, 3.0))
    near = scan(df, {"serie_a": [ev_at(2)]}, cheap, cfg=ScanConfig(**cfg), now=now)
    far = scan(df, {"serie_a": [ev_at(20)]}, cheap, cfg=ScanConfig(**cfg), now=now)
    assert (near["动作"] != "观望").any() and (far["动作"] == "观望").all() and len(far) == len(near)


def test_append_log_schema_change(tmp_path):
    """信号日志：新版本多了列，旧记录保留、按新列重写，不会新旧格式混在一起。"""
    from calcio_edge.live.scanner import append_log

    f = tmp_path / "s.csv"
    append_log(pd.DataFrame({"a": [1], "b": [2]}), f)
    append_log(pd.DataFrame({"a": [3], "b": [4]}), f)
    append_log(pd.DataFrame({"a": [5], "x": [9], "b": [6]}), f)
    d = pd.read_csv(f)
    assert list(d.columns) == ["a", "x", "b"] and d["a"].tolist() == [1, 3, 5] and d["x"].isna().sum() == 2
