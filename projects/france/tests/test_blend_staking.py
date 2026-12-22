import numpy as np
import pytest

from ligue_poly.betting.staking import (Candidate, RiskConfig, apply_daily_cap, effective_price, evaluate_candidate,
                                        kelly_binary, max_usdc_within_slippage, portfolio_kelly, size_match_bets,
                                        taker_fee_per_share, walk_book, win_mask)
from ligue_poly.data.odds_api import OddsApi, cache_ttl_minutes, consensus
from ligue_poly.model.market_blend import (blend_lambdas, devig_multiplicative, devig_power, devig_shin,
                                           implied_lambdas, implied_params)
from ligue_poly.model.markets import MarketPricer, score_matrix


@pytest.mark.parametrize("fn", [devig_multiplicative, devig_power, devig_shin])
def test_devig_sums_to_one(fn):
    p = fn([1.8, 3.6, 4.8])
    assert p.sum() == pytest.approx(1.0)
    assert np.all(p > 0)


def test_devig_power_penalizes_longshot_more():
    pm = devig_multiplicative([1.25, 6.0, 12.0])
    pp = devig_power([1.25, 6.0, 12.0])
    assert pp[2] < pm[2] and pp[0] > pm[0]


def test_implied_lambdas_roundtrip():
    pr = MarketPricer(score_matrix(1.65, 0.95, -0.06))
    lam, mu = implied_lambdas(pr.home_win, pr.draw, pr.away_win, pr.total_over(2.5), rho=-0.06)
    assert lam == pytest.approx(1.65, rel=0.01)
    assert mu == pytest.approx(0.95, rel=0.01)


def test_total_over_fair_asian_lines():
    pr = MarketPricer(score_matrix(1.5, 1.2, -0.05))
    assert pr.total_over_fair(2.5) == pytest.approx(pr.total_over(2.5))
    t = pr._total
    w, lo = pr.P[t >= 4].sum(), pr.P[t <= 2].sum()  # 3.0 球：进 3 球走盘
    assert pr.total_over_fair(3.0) == pytest.approx(w / (w + lo))
    w2 = 0.5 * (pr.P[t >= 3].sum() + pr.P[t >= 4].sum())  # 2.75 = 一半 2.5 + 一半 3.0
    l2 = 0.5 * (pr.P[t <= 2].sum() + pr.P[t <= 2].sum())
    assert pr.total_over_fair(2.75) == pytest.approx(w2 / (w2 + l2))


def test_implied_params_any_total_line_and_draw():
    """真实案例（2026-12-07 法乙 Rodez–Reims）：Pinnacle 只开 3.0 球盘。以前只看 2.5 线，于是只用胜平负反解，
    总进球被解成 2.4（市场约 3.05），在小球和"双方进球-否"上造出 5 个假信号。"""
    truth = MarketPricer(score_matrix(1.43, 1.64, -0.14))
    p_over = truth.total_over_fair(3.0)
    lam, mu, rho = implied_params(truth.home_win, truth.draw, truth.away_win, rho=0.02, total_line=3.0, p_over=p_over)
    fit = MarketPricer(score_matrix(lam, mu, rho))
    assert fit.draw == pytest.approx(truth.draw, abs=0.003)  # 平局也要对上（所以 ρ 一起解）
    assert fit.total_over(2.5) == pytest.approx(truth.total_over(2.5), abs=0.01)
    assert fit.btts_yes == pytest.approx(truth.btts_yes, abs=0.015)
    # 没有任何大小球信息：总进球由先验决定，而不是被胜平负随意拉低
    l2, m2, _ = implied_params(truth.home_win, truth.draw, truth.away_win, rho=0.02, total_prior=3.0)
    assert l2 + m2 == pytest.approx(3.0, rel=0.08)


def test_consensus_reads_main_totals_line():
    ev = [{"home_team": "Rodez AF", "away_team": "Stade de Reims", "commence_time": "2026-12-07T19:45:00Z",
           "bookmakers": [
               {"key": "pinnacle", "last_update": "2026-12-07T05:17:59Z", "markets": [
                   {"key": "h2h", "outcomes": [{"name": "Rodez AF", "price": 3.04}, {"name": "Draw", "price": 3.6},
                                               {"name": "Stade de Reims", "price": 2.37}]},
                   {"key": "totals", "outcomes": [{"name": "Over", "point": 3.0, "price": 2.05},
                                                  {"name": "Under", "point": 3.0, "price": 1.82}]}]},
               {"key": "unibet_nl", "markets": [
                   {"key": "totals", "outcomes": [{"name": "Over", "point": 2.5, "price": 1.6},
                                                  {"name": "Under", "point": 2.5, "price": 2.25}]}]}]}]
    rec = consensus(ev)[("Rodez", "Reims", "2026-12-07")]
    assert rec["source"] == "pinnacle" and rec["total_line"] == 3.0 and rec["total_source"] == "pinnacle"
    assert 0.45 < rec["over_fair"] < 0.49 and "over25" not in rec


class _OddsResp:
    def __init__(self, data, status=200, remaining="321"):
        self.data, self.status_code, self.headers = data, status, {"x-requests-remaining": remaining}

    def raise_for_status(self):
        if self.status_code >= 400:  # 和 requests 一样：错误信息里带完整 URL（含 apiKey）
            import requests

            raise requests.HTTPError(f"{self.status_code} Client Error: Unauthorized for url: "
                                     "https://api.the-odds-api.com/v4/sports/x/odds?apiKey=SECRETKEY&regions=eu")

    def json(self):
        return self.data


class _OddsSession:
    """假的 requests.Session：只数请求次数。"""

    def __init__(self, data, status=200):
        self.data, self.status, self.calls = data, status, 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return _OddsResp(self.data, self.status)


def test_odds_cache_ttl_and_offline(tmp_path):
    ev = [{"home_team": "Rodez AF", "away_team": "Stade de Reims", "commence_time": "2026-12-07T19:45:00Z",
           "bookmakers": []}]
    sk, s = "soccer_france_ligue_two", _OddsSession(ev)
    oa = OddsApi("SECRETKEY", session=s, cache_dir=tmp_path)
    assert oa.odds(sk, max_age_minutes=30) == ev and s.calls == 1 and oa.status[sk]["status"] == "ok"
    assert oa.status[sk]["remaining"] == 321 and (tmp_path / f"{sk}.json").exists()
    assert oa.odds(sk, max_age_minutes=30) == ev and s.calls == 1  # 缓存时限内：第二次不发请求
    assert oa.status[sk]["status"] == "cache" and oa.status[sk]["age_min"] < 1
    oa.odds(sk, max_age_minutes=0)
    assert s.calls == 2  # 时限 0 = 每次都请求（旧行为）
    off = OddsApi("SECRETKEY", session=s, cache_dir=tmp_path, cache_only=True)  # scan --offline
    assert off.odds(sk, max_age_minutes=0) == ev and s.calls == 2 and off.status[sk]["status"] == "stale"
    assert off.odds("soccer_france_ligue_one", max_age_minutes=360) == [] and s.calls == 2
    assert off.status["soccer_france_ligue_one"]["status"] == "missing"
    OddsApi("", session=s, cache_dir=tmp_path).odds(sk, max_age_minutes=0)  # 没有 key：只读缓存
    assert s.calls == 2
    low = OddsApi("SECRETKEY", session=s, cache_dir=tmp_path, min_remaining=400)  # 已知剩余 321 < 400
    assert low.odds(sk, max_age_minutes=0) == ev and s.calls == 2 and "额度" in low.status[sk]["error"]
    bad = _OddsSession(ev, status=401)
    fail = OddsApi("SECRETKEY", session=bad, cache_dir=tmp_path)
    assert fail.odds(sk, max_age_minutes=0) == ev and fail.status[sk]["status"] == "stale"  # 请求失败：退回旧缓存
    assert "SECRETKEY" not in fail.status[sk]["error"] and "***" in fail.status[sk]["error"]
    with pytest.raises(RuntimeError) as err:  # 没有缓存可退：抛出（错误信息里不带 key）
        OddsApi("SECRETKEY", session=bad, cache_dir=tmp_path / "empty").odds(sk)
    assert "SECRETKEY" not in str(err.value) and err.value.__cause__ is None
    assert [cache_ttl_minutes(None, h) for h in (50, 10, 1, None)] == [360, 120, 30, 360]
    assert cache_ttl_minutes({"near": 0}, 1) == 0


def test_blend_endpoints():
    assert blend_lambdas((1.2, 1.0), (1.6, 0.8), 1.0) == pytest.approx((1.2, 1.0))
    assert blend_lambdas((1.2, 1.0), (1.6, 0.8), 0.0) == pytest.approx((1.6, 0.8))
    lam, _ = blend_lambdas((1.2, 1.0), (1.6, 0.8), 0.5)
    assert lam == pytest.approx(np.sqrt(1.2 * 1.6))


def test_fee_formula_matches_docs_table():
    # 文档：100 份、价格 0.50 → 手续费 1.25 USDC；价格 0.30 → 1.05
    assert 100 * taker_fee_per_share(0.5, 0.05) == pytest.approx(1.25)
    assert 100 * taker_fee_per_share(0.3, 0.05) == pytest.approx(1.05)
    assert effective_price(0.5, 0.05, maker=True) == 0.5


def test_kelly_binary():
    assert kelly_binary(0.6, 0.5) == pytest.approx(0.2)
    assert kelly_binary(0.4, 0.5) == 0.0


def test_walk_book_and_slippage():
    asks = [(0.40, 100), (0.42, 100), (0.50, 1000)]
    r = walk_book(asks, 60)
    assert r["shares"] == pytest.approx(60 / 0.40 if 60 <= 40 else 100 + (60 - 40) / 0.42)
    cap = max_usdc_within_slippage(asks, 0.02)
    fill = walk_book(asks, cap)
    assert fill["avg_price"] <= 0.42 + 1e-9


def test_win_masks_consistent_with_pricer():
    P = score_matrix(1.4, 1.2, -0.05)
    pr = MarketPricer(P)
    n = P.shape[0]
    tot = sum(P[win_mask(n, "1x2", result=r)].sum() for r in ("home", "draw", "away"))
    assert tot == pytest.approx(1.0)
    assert P[win_mask(n, "spread", side="away", line=-1.5)].sum() == pytest.approx(pr.spread_cover("away", -1.5))
    assert P[win_mask(n, "total", direction="over", line=2.5)].sum() == pytest.approx(pr.total_over(2.5))
    assert P[win_mask(n, "team_total", side="home", direction="under", line=1.5)].sum() == pytest.approx(
        pr.team_under("home", 1.5))
    yes = win_mask(n, "btts", answer="yes")
    no = win_mask(n, "btts", answer="no")
    assert not np.any(yes & no) and np.all(yes | no)
    assert np.array_equal(win_mask(n, "1x2", result="draw", negate=True), ~win_mask(n, "1x2", result="draw"))


def test_portfolio_kelly_single_bet_matches_binary():
    P = score_matrix(1.4, 1.2, 0.0)
    m = win_mask(P.shape[0], "1x2", result="home")
    p = P[m].sum()
    a = p - 0.08
    f = portfolio_kelly(P, [m], [a])
    assert f[0] == pytest.approx(kelly_binary(p, a), rel=1e-3)


def test_portfolio_kelly_ignores_negative_ev_and_handles_correlation():
    P = score_matrix(1.6, 0.9, 0.0)
    n = P.shape[0]
    m1 = win_mask(n, "1x2", result="home")
    m2 = win_mask(n, "spread", side="home", line=-1.5)  # 与 m1 高度相关
    m3 = win_mask(n, "1x2", result="away")
    p1, p2, p3 = P[m1].sum(), P[m2].sum(), P[m3].sum()
    f = portfolio_kelly(P, [m1, m2, m3], [p1 - 0.06, p2 - 0.04, p3 + 0.05])
    assert f[2] == 0.0
    single = kelly_binary(p1, p1 - 0.06) + kelly_binary(p2, p2 - 0.04)
    assert f[0] + f[1] < single  # 相关性 → 合计仓位小于各自凯利之和


def _cand(p_model, ask, bid, mask, depth=500):
    return Candidate("m", "x", "t", mask, p_model, bid, ask, asks=[(ask, depth), (ask + 0.01, depth)])


def test_evaluate_candidate_rules():
    risk = RiskConfig()
    m = np.ones((11, 11), dtype=bool)
    assert evaluate_candidate(_cand(0.60, 0.50, 0.40, m), risk).reason.startswith("买卖价差")
    ok = evaluate_candidate(_cand(0.65, 0.50, 0.49, m), risk)
    assert ok.accepted, ok.reason
    no = evaluate_candidate(_cand(0.51, 0.50, 0.49, m), risk)
    assert not no.accepted


def test_size_match_bets_respects_caps():
    P = score_matrix(1.5, 1.0, 0.0)
    n = P.shape[0]
    risk = RiskConfig(bankroll=1000, max_bet_frac=0.02, max_match_frac=0.03)
    m1 = win_mask(n, "1x2", result="home")
    m2 = win_mask(n, "total", direction="over", line=1.5)
    c1 = evaluate_candidate(_cand(P[m1].sum(), round(P[m1].sum() - 0.12, 2), round(P[m1].sum() - 0.13, 2), m1), risk)
    c2 = evaluate_candidate(_cand(P[m2].sum(), round(P[m2].sum() - 0.12, 2), round(P[m2].sum() - 0.13, 2), m2), risk)
    out = size_match_bets(P, [c1, c2], risk)
    total = sum(c.stake for c in out if c.accepted)
    assert total <= 0.03 * 1000 + 1e-6
    assert all(c.stake <= 0.02 * 1000 + 1e-6 for c in out)


def _sized(match_key, stake, ask=0.5, min_size=5.0):
    """已通过筛选、已定好金额的候选（单日限额的输入）。"""
    c = Candidate(match_key, "x", f"{match_key}-{stake}", None, 0.6, ask - 0.01, ask, min_size=min_size)
    c.accepted, c.reason, c.stake, c.shares = True, "通过", stake, stake / ask
    return c


def test_daily_cap_is_per_kickoff_day():
    risk = RiskConfig(bankroll=1000, max_day_frac=0.10)
    fri, sat = _sized("F1:2026-12-11:A-B", 80.0), _sized("F1:2026-12-12:C-D", 80.0)
    apply_daily_cap([fri, sat], risk, {fri.match_key: "2026-12-11", sat.match_key: "2026-12-12"})
    assert fri.stake == sat.stake == 80.0 and fri.day_scale == sat.day_scale == 1.0  # 两天各 80：都不缩放
    a, b = _sized("F1:2026-12-12:A-B", 80.0), _sized("F1:2026-12-12:C-D", 80.0)
    apply_daily_cap([a, b], risk, {a.match_key: "2026-12-12", b.match_key: "2026-12-12"})
    assert a.stake + b.stake == pytest.approx(100.0) and a.day_scale == pytest.approx(100 / 160)  # 同一天 160 → 100
    assert a.shares == pytest.approx(a.stake / 0.5) and a.accepted and b.accepted
    old_a, old_b = _sized("F1:2026-12-11:A-B", 80.0), _sized("F1:2026-12-12:C-D", 80.0)
    apply_daily_cap([old_a, old_b], risk)  # 不传 day_of：旧行为，整个窗口共用一个上限
    assert old_a.stake + old_b.stake == pytest.approx(100.0)


def test_daily_cap_drops_below_min_size():
    risk = RiskConfig(bankroll=1000, max_day_frac=0.10)
    big, small = _sized("F1:2026-12-12:A-B", 200.0), _sized("F1:2026-12-12:C-D", 4.0)  # 小注 8 份
    day = {big.match_key: "2026-12-12", small.match_key: "2026-12-12"}
    apply_daily_cap([big, small], risk, day)
    assert not small.accepted and small.stake == small.shares == 0.0 and "最小下单量" in small.reason
    assert big.accepted and big.stake == pytest.approx(200.0 * 100 / 204)  # 释放的额度不再二次分配
    na = _sized("F1:na:E-F", 150.0)
    apply_daily_cap([na], risk, {})  # 没有开球日：归入 "na" 组，照样受上限约束
    assert na.stake == pytest.approx(100.0)


def test_other_days_do_not_change_stake():
    """周五 60、周六 90、周一 20 USDC：周一那一注不论和别的开球日同窗扫描、还是单独扫描，金额都一样。"""
    risk = RiskConfig(bankroll=1000, max_day_frac=0.10)
    day_of = {"F2:2026-12-11:A-B": "2026-12-11", "F1:2026-12-12:C-D": "2026-12-12", "F2:2026-12-14:E-F": "2026-12-14"}
    window = [_sized(k, s) for k, s in zip(day_of, (60.0, 90.0, 20.0))]
    apply_daily_cap(window, risk, day_of)
    alone = _sized("F2:2026-12-14:E-F", 20.0)
    apply_daily_cap([alone], risk, day_of)
    assert window[2].stake == alone.stake == 20.0
    assert [c.stake for c in window] == [60.0, 90.0, 20.0] and all(c.day_scale == 1.0 for c in window)
    old = [_sized(k, s) for k, s in zip(day_of, (60.0, 90.0, 20.0))]
    apply_daily_cap(old, risk)  # 旧行为：三天合计 170 → 全部 ×100/170，周一那注被周五、周六压低
    assert old[2].stake == pytest.approx(20.0 * 100 / 170)


def test_deep_fill_rechecks_edge():
    P = score_matrix(1.5, 1.0, 0.0)
    n = P.shape[0]
    m = win_mask(n, "1x2", result="home")
    p = P[m].sum()
    risk = RiskConfig(bankroll=100000, max_bet_frac=0.02, max_match_frac=0.04, max_slippage=0.05, shrink=1.0)
    ask = round(p - 0.06, 2)
    c = Candidate("m", "x", "t", m, p, ask - 0.01, ask, asks=[(ask, 20), (ask + 0.05, 5000)])
    c = evaluate_candidate(c, risk)
    assert c.accepted
    out = size_match_bets(P, [c], risk)[0]
    # 深档价格会吃掉优势 → 吃到"累计均价仍满足门槛"为止（WP-15；以前只成交最优一档 = 20 份）
    assert 20 < out.shares < 20 + 5000
    assert out.edge >= risk.min_edge - 1e-9


def test_price_outcomes_reference_flags_without_blocking():
    from types import SimpleNamespace

    from ligue_poly.model.markets import score_matrix
    from ligue_poly.pipeline import Prediction, price_outcomes

    P = score_matrix(1.6, 1.0, -0.05, 10)
    ref = score_matrix(1.1, 1.3, -0.05, 10)  # 参考价明显看好客队
    pred = Prediction("F1", "A", "B", None, 1.6, 1.0, 1.6, 1.0, 1.6, 1.0, -0.05, P, 1.1, 1.3, None, None, {}, ref)

    def out(tok, kind, **sel):
        return SimpleNamespace(accepting_orders=True, kind=kind, selection=sel, token_id=tok, label_zh=tok,
                               gamma_best_bid=0.37, gamma_best_ask=0.38, tick=0.01, min_size=5.0, fee_rate=0.05,
                               fee_exponent=1.0)

    pm = SimpleNamespace(outcomes=[out("home", "1x2", result="home"), out("btts", "btts", answer="yes")])
    books = {t: {"best_bid": 0.37, "best_ask": 0.38, "asks": [(0.38, 5000.0)], "tick_size": 0.01, "min_order_size": 5}
             for t in ("home", "btts")}
    risk = RiskConfig(shrink=1.0)
    cands = {c.token_id: c for c in price_outcomes(pred, pm, books, risk, flag_pts=0.08)}
    home = cands["home"]
    assert home.p_ref == pytest.approx(float(ref[win_mask(11, "1x2", result="home")].sum()))
    assert home.flag and home.p_model - home.p_ref > 0.08
    assert home.accepted and home.stake > 0  # 只标注、不拦截
    assert home.as_dict()["flag"] and home.as_dict()["divergence"] == pytest.approx(home.p_model - home.p_ref, abs=1e-4)
    assert not cands["btts"].flag
    blocked = price_outcomes(Prediction("F1", "A", "B", None, 1.6, 1.0, 1.6, 1.0, 1.6, 1.0, -0.05, P),
                             pm, books, risk, require_anchor=True)
    assert not any(c.accepted for c in blocked) and all(c.p_ref is None for c in blocked)


def test_probability_band_uses_model_probability_only():
    """只保留模型概率 35%–65% 的注：判断只看我方模型概率，不看市场价。"""
    risk = RiskConfig(shrink=1.0, min_prob=0.35, max_prob=0.65)
    m = np.ones((11, 11), dtype=bool)
    hi = evaluate_candidate(_cand(0.72, 0.50, 0.49, m), risk)  # 低赔率高概率：再便宜也不下
    lo = evaluate_candidate(_cand(0.30, 0.20, 0.19, m), risk)  # 高赔率低概率
    mid = evaluate_candidate(_cand(0.60, 0.50, 0.49, m), risk)
    assert not hi.accepted and "不在 35%–65%" in hi.reason and "1.39" in hi.reason
    assert not lo.accepted and "不在 35%–65%" in lo.reason
    assert mid.accepted and mid.p_used == pytest.approx(0.60)  # shrink=1：决策概率 = 我方模型概率
    edge = evaluate_candidate(_cand(0.65, 0.50, 0.49, m), risk)
    assert edge.accepted  # 边界含在内


def test_select_bets_band():
    import pandas as pd

    from ligue_poly.research.model_lab import select_bets

    t = pd.DataFrame({"idx": [1, 2, 3, 4], "group": ["1x2", "ou25", "ah", "1x2"], "p": [0.30, 0.50, 0.70, 0.64],
                      "cost": [0.20, 0.40, 0.55, 0.50]})
    t["edge"], t["ev"] = t["p"] - t["cost"], t["p"] / t["cost"] - 1
    s = select_bets(t, min_edge=0.03, min_ev=0.05, min_prob=0.35, max_prob=0.65)
    assert sorted(s["p"]) == [0.50, 0.64]


def test_deep_fill_takes_all_levels_that_keep_edge():
    """审计 P1-10 后半：凯利金额的逐档均价不满足门槛时，吃到"累计均价仍满足优势与 EV 门槛"为止（以前只吃最优一档）。"""
    from ligue_poly.betting.staking import (Candidate, RiskConfig, deep_fill_usdc, effective_price,
                                            evaluate_candidate, size_match_bets, walk_book, win_mask)
    from ligue_poly.model.markets import score_matrix

    P = score_matrix(1.5, 1.2, -0.05)
    mask = win_mask(11, "btts", answer="yes")
    p = float(P[mask].sum())
    asks = [(round(p - 0.055, 2), 10.0), (round(p - 0.015, 2), 30.0), (round(p + 0.005, 2), 200.0)]
    risk = RiskConfig(shrink=1.0, max_slippage=0.10, min_prob=0.0, max_prob=1.0)  # 让深度门槛起作用
    c = evaluate_candidate(Candidate("F1:x:A-B", "双方进球·是", "t", mask, p, asks[0][0] - 0.01, asks[0][0], asks=asks,
                                     kind="btts", selection={"answer": "yes"}), risk)
    assert c.accepted
    full = walk_book(asks, risk.max_bet_frac * risk.bankroll)
    a_full = effective_price(full["avg_price"])
    assert p - a_full < risk.min_edge  # 凯利/单注上限的金额吃到第三档：均价不满足门槛 → 触发回退
    size_match_bets(P, [c], risk)
    best_level = asks[0][0] * asks[0][1]
    assert c.accepted and c.stake > best_level + 1.0  # 不再只吃最优一档
    assert c.edge >= risk.min_edge - 1e-9 and c.ev >= risk.min_ev - 1e-9  # 吃到的部分仍满足门槛
    more = walk_book(asks, c.stake + 0.5)  # 再多吃一点就不满足了：确实吃到了门槛
    a_more = effective_price(more["avg_price"])
    assert p - a_more < risk.min_edge or p / a_more - 1 < risk.min_ev
    assert c.stake == pytest.approx(deep_fill_usdc(asks, p, risk), abs=1e-6)
