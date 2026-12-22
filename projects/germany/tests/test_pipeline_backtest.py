import numpy as np
import pandas as pd
import pytest

from blpoly.backtest.walkforward import prepare_odds_columns, rps, simulate_value_bets, summarize, walk_forward
from blpoly.config import load_config
from blpoly.features.availability import Absence
from blpoly.model.dixon_coles import fit_dixon_coles
from blpoly.model.markets import MarketSpec, one_x_two, price
from blpoly.model.simulate import simulate_league
from blpoly.pipeline import MatchInput, evaluate_tokens, price_match, size_match
from blpoly.polymarket.clob import Book
from blpoly.polymarket.gamma import PMToken


@pytest.fixture(scope="module")
def setup():
    hist, truth = simulate_league(seasons=3, seed=9, league="BL1")
    cfg = load_config(None)
    model = fit_dixon_coles(hist, half_life_days=180, kappa=3.0, league="BL1")
    return hist, truth, cfg, model


def test_rps_known_values():
    assert rps([1, 0, 0], 0) == 0
    assert rps([0, 0, 1], 0) == pytest.approx(1.0)


def test_price_match_with_market_and_absence(setup):
    hist, _, cfg, model = setup
    ko = pd.Timestamp(hist["date"].max() + pd.Timedelta(days=7), tz="UTC")
    base = price_match(MatchInput("BL1", "Team00", "Team01", ko), model, cfg, hist)
    inp = MatchInput("BL1", "Team00", "Team01", ko, odds={"h": 2.1, "d": 3.5, "a": 3.6, "total_line": 2.5, "over": 1.9, "under": 1.95},
                     absences={"Team00": [Absence("Star", "Team00", 1.0, "injury", "test", position="FWD")]})
    p = price_match(inp, model, cfg, hist)
    assert p.lam_market is not None and sum(one_x_two(p.matrix)) == pytest.approx(1.0)
    assert p.lam_final[0] < p.lam_base[0]  # 前锋缺阵 → 主队 λ 下降
    assert base.lam_market is None


def test_priced_in_news_not_double_counted(setup):
    """赔率之前就公开的伤病只修正模型那一份（权重 w）；赔率之后的新消息同时修正市场那一份。"""
    hist, _, cfg, model = setup
    cfg = _blend_cfg(cfg)
    ko = pd.Timestamp(hist["date"].max() + pd.Timedelta(days=7), tz="UTC")
    odds_t = pd.Timestamp("2026-12-07 10:00", tz="UTC")
    odds = {"h": 2.1, "d": 3.5, "a": 3.6, "total_line": 2.5, "over": 1.9, "under": 1.95, "asof": odds_t}
    star = lambda t: {"Team00": [Absence("Star", "Team00", 1.0, "injury", "news", t, position="FWD", importance="key")]}  # noqa: E731
    base = price_match(MatchInput("BL1", "Team00", "Team01", ko, odds=odds), model, cfg, hist)
    old = price_match(MatchInput("BL1", "Team00", "Team01", ko, odds=odds, absences=star(odds_t - pd.Timedelta(days=1))), model, cfg, hist)
    new = price_match(MatchInput("BL1", "Team00", "Team01", ko, odds=odds, absences=star(odds_t + pd.Timedelta(minutes=30))), model, cfg, hist)
    w = cfg.market_prior.w_model
    full = old.adjustments.loc[old.adjustments["target"] == "模型", "pct"].iloc[0]
    assert full < -0.05
    assert old.lam_final[0] / base.lam_final[0] - 1 == pytest.approx((1 + full) ** w - 1, abs=1e-6)
    assert new.lam_final[0] / base.lam_final[0] - 1 == pytest.approx(full, abs=1e-6)
    assert (new.adjustments["target"] == "市场（新消息）").any() and not (old.adjustments["target"] == "市场（新消息）").any()


def _blend_cfg(cfg, w=0.35):
    """默认已改为「赔率只作参考」；这里测的是融合机制，显式设一个融合权重。"""
    import copy

    c = copy.deepcopy(cfg)
    c.market_prior.w_model = w
    c.edge.w_model = 0.5
    return c


def test_evaluate_and_size(setup):
    hist, _, cfg, model = setup
    cfg = _blend_cfg(cfg)
    ko = pd.Timestamp(hist["date"].max() + pd.Timedelta(days=7), tz="UTC")
    m0 = model.matrix("Team00", "Team01")
    h, d, a = one_x_two(m0)
    po = price(m0, MarketSpec("total_over", 2.5))["p_win"]
    odds = {"h": 1 / h, "d": 1 / d, "a": 1 / a, "total_line": 2.5, "over": 1 / po, "under": 1 / (1 - po)}
    # 有市场先验时模型不确定性按 w² 缩小；没有市场先验时 z 门槛通常过不了（这是有意的保守设计）
    p = price_match(MatchInput("BL1", "Team00", "Team01", ko, odds=odds), model, cfg, hist)
    spec = MarketSpec("total_over", 2.5)
    q = p.prob(spec)
    ask = round(max(0.05, q - 0.12), 2)
    toks = [PMToken("t1", "Over", spec, "O/U 2.5", "m1", "totals"), PMToken("t2", "Under", spec.complement(), "O/U 2.5", "m1", "totals", is_first_outcome=False)]
    books = {"t1": Book("t1", bids=[(ask - 0.01, 500)], asks=[(ask, 500), (ask + 0.05, 500)]),
             "t2": Book("t2", bids=[(1 - ask - 0.01, 500)], asks=[(1 - ask + 0.01, 500)])}
    cands = evaluate_tokens(p, toks, books, cfg)
    assert cands.loc[cands["token_id"] == "t1", "passed"].item()
    sized = size_match(p, cands, cfg, 1000.0)
    assert len(sized) == 1 and 0 < sized["stake_usd"].item() <= 20.0 + 1e-9
    assert sized["limit_price"].item() == pytest.approx(ask)


def test_walk_forward_with_fake_closing_odds():
    hist, truth = simulate_league(seasons=3, seed=4, league="BL1")
    idx = {t: k for k, t in enumerate(truth["teams"])}
    rows = []
    for r in hist.itertuples():
        i, j = idx[r.home], idx[r.away]
        lh = np.exp(truth["mu"] + truth["home_adv"] + truth["attack"][i] - truth["defence"][j])
        la = np.exp(truth["mu"] + truth["attack"][j] - truth["defence"][i])
        from blpoly.model.score_matrix import score_matrix

        m = score_matrix(lh, la, truth["rho"])
        h, d, a = one_x_two(m)
        po = price(m, MarketSpec("total_over", 2.5))["p_win"]
        rows.append({"PSCH": 1 / (h * 1.02), "PSCD": 1 / (d * 1.02), "PSCA": 1 / (a * 1.02), "PC>2.5": 1 / (po * 1.02),
                     "PC<2.5": 1 / ((1 - po) * 1.02), "AvgH": 1 / (h * 1.05), "AvgD": 1 / (d * 1.05), "AvgA": 1 / (a * 1.05),
                     "Avg>2.5": 1 / (po * 1.05), "Avg<2.5": 1 / ((1 - po) * 1.05)})
    hist = prepare_odds_columns(pd.concat([hist, pd.DataFrame(rows)], axis=1))
    start = hist["date"].min() + pd.Timedelta(days=420)
    pred = walk_forward(hist, "BL1", start, start + pd.Timedelta(days=120), w_model=0.3)
    s = summarize(pred).set_index("source")
    assert {"model", "pre", "mkt", "blend"} <= set(s.index)
    assert s.loc["mkt", "rps"] <= s.loc["model", "rps"] + 0.01  # 「真实」市场应不差于模型
    assert (pred["pre_src"] == "AvgH").all() and (pred["mkt_src"] == "PSCH").all()  # 没有 PSH 时赛前退用平均赔率
    # 融合只用赛前赔率：把收盘赔率改掉，融合概率不应变化
    hist2 = hist.copy()
    hist2["close_h"] *= 1.3
    pred2 = walk_forward(hist2, "BL1", start, start + pd.Timedelta(days=120), w_model=0.3)
    assert np.allclose(pred["blend_h"], pred2["blend_h"])
    bets = simulate_value_bets(pred, src="model")
    assert isinstance(bets, pd.DataFrame)


def test_reference_only_ignores_odds_but_reports_them(setup):
    """w_model=1：赔率不影响定价，但给出参考概率；差距大时标注。"""
    hist, _, cfg, model = setup
    ko = pd.Timestamp(hist["date"].max() + pd.Timedelta(days=7), tz="UTC")
    odds = {"h": 1.5, "d": 4.2, "a": 6.5, "total_line": 2.5, "over": 1.7, "under": 2.2}
    with_odds = price_match(MatchInput("BL1", "Team00", "Team01", ko, odds=odds), model, cfg, hist)
    without = price_match(MatchInput("BL1", "Team00", "Team01", ko), model, cfg, hist)
    assert with_odds.lam_final == pytest.approx(without.lam_final)
    spec = MarketSpec("home_win")
    assert with_odds.ref_prob(spec) == with_odds.ref_prob(spec)  # 有参考
    assert without.ref_prob(spec) != without.ref_prob(spec)      # 没赔率时为 NaN
    toks = [PMToken("t1", "Yes", spec, "Team00", "m1", "moneyline")]
    books = {"t1": Book("t1", bids=[(0.30, 100)], asks=[(0.31, 100)])}
    c = evaluate_tokens(with_odds, toks, books, cfg)
    assert {"q_ref", "gap", "gap_big"} <= set(c.columns)
    assert c["gap_big"].item() == (abs(c["q_model"].item() - c["q_ref"].item()) >= cfg.market_prior.gap_flag)
    from blpoly.pipeline import pricing_summary

    txt = pricing_summary(with_odds)
    assert "Pinnacle 参考（不参与计算）" in txt and "⚠ 与 Pinnacle 差距" in txt  # 这组赔率与模型差得很远
