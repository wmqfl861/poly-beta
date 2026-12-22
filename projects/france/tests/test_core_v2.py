"""统计核心 v2（强弱/总进球分开 + 身价先验）、赛前特征（含未赛赛程）与修正层。"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ligue_poly.config import load_config
from ligue_poly.model.core import CoreSpec, SplitModel, fit_core, proxy_goals
from ligue_poly.model.features import all_features, form_features, team_log
from ligue_poly.pipeline import Engine, MatchInfo
from ligue_poly.synthetic import synthetic_league


@pytest.fixture(scope="module")
def league():
    hist, truth = synthetic_league("F1", seed=11)
    rng = np.random.default_rng(3)
    # 补上射门与角球（合成数据只有射正）
    hist["hs"] = hist["hst"] * 2.6 + rng.poisson(2, len(hist))
    hist["as_"] = hist["ast"] * 2.6 + rng.poisson(2, len(hist))
    hist["hc"] = rng.poisson(5, len(hist)).astype(float)
    hist["ac"] = rng.poisson(4, len(hist)).astype(float)
    return hist, truth


def test_proxy_goals_unbiased_and_handles_missing(league):
    hist, _ = league
    ref = hist["date"].max() + pd.Timedelta(days=1)
    w = {"goals": 0.2, "sot": 0.4, "shots": 0.2, "corners": 0.2}
    he, ae = proxy_goals(hist, ref, w, conv_half_life=1e9)  # 不衰减时，均值应与真实进球相同
    assert he.mean() + ae.mean() == pytest.approx(hist["hg"].mean() + hist["ag"].mean(), rel=1e-6)
    h2 = hist.copy()
    h2.loc[h2.index[:50], ["hs", "as_", "hc", "ac", "hst", "ast"]] = np.nan
    he2, _ = proxy_goals(h2, ref, w, conv_half_life=1e9)
    assert np.allclose(he2[:50], h2["hg"].to_numpy()[:50])  # 全部统计缺失 → 退回真实进球


def test_split_model_combines_ratio_and_total(league):
    hist, truth = league
    ref = hist["date"].max() + pd.Timedelta(days=1)
    sup = fit_core(CoreSpec(weights={"goals": 1.0}, xi=0.003, ridge=1.0), hist, ref, "F1")
    tot = fit_core(CoreSpec(weights={"goals": 0.2, "sot": 0.4, "shots": 0.2, "corners": 0.2}, xi=0.003, ridge=1.0,
                            level_half_life=180), hist, ref, "F1")
    m = SplitModel(sup, tot)
    h, a = truth["teams"][0], truth["teams"][1]
    lam, mu = m.expected_goals(h, a)
    ls, ms = sup.expected_goals(h, a)
    lt, mt = tot.expected_goals(h, a)
    assert lam / mu == pytest.approx(ls / ms, rel=1e-9) and lam + mu == pytest.approx(lt + mt, rel=1e-9)
    assert m.rho == sup.rho and m.has_team(h)


def test_value_prior_used_for_teams_without_data(league):
    hist, truth = league
    ref = hist["date"].max() + pd.Timedelta(days=1)
    vr = {"Rich FC": 1.0, "Poor FC": -1.0}
    spec = CoreSpec(weights={"goals": 1.0}, ridge=1.0, value_beta=(0.3, 0.18))
    p = fit_core(spec, hist, ref, "F1", prior_means={}, value_rel=vr)
    assert p.team_rating("Rich FC") == pytest.approx((0.3, 0.18)) and p.team_rating("Poor FC") == pytest.approx((-0.3, -0.18))
    m = SplitModel(p, fit_core(CoreSpec(weights={"goals": 1.0}, value_beta=(0.45, 0.27)), hist, ref, "F1"),
                   spec, CoreSpec(value_beta=(0.45, 0.27)))
    m.set_prior("New FC", (-0.2, -0.15), 0.5)
    assert m.sup.prior_means["New FC"] == pytest.approx((0.15, 0.09))
    assert m.tot.prior_means["New FC"] == pytest.approx((0.225, 0.135))
    m.set_prior("Unknown FC", (-0.2, -0.15), None)
    assert m.sup.prior_means["Unknown FC"] == (-0.2, -0.15)


def test_features_for_upcoming_fixture_use_last_played_state(league):
    hist, truth = league
    team = truth["teams"][0]
    last = hist[(hist["home"] == team) | (hist["away"] == team)].tail(5)
    nxt = pd.DataFrame([{"league": "F1", "season": int(hist["season"].max()), "date": hist["date"].max() + pd.Timedelta(days=4),
                         "home": team, "away": truth["teams"][1], "hg": np.nan, "ag": np.nan}], index=[10 ** 6])
    hp = pd.concat([hist, nxt])
    f = all_features(hp)
    row = f.loc[10 ** 6]
    gf = np.where(last["home"] == team, last["hg"], last["ag"])
    assert row["h_gf_l5"] == pytest.approx(gf.mean())
    assert row["h_rest"] == 4 and row["h_n_ssn"] > 0
    # 训练行（已赛）不受未赛行影响
    f0 = all_features(hist)
    assert np.allclose(f0["h_gf_l5"].to_numpy(float), f.loc[hist.index, "h_gf_l5"].to_numpy(float), equal_nan=True)
    lg = team_log(hp)
    assert lg["pts"].isna().sum() == 2 and len(form_features(lg)) == len(lg)


def test_residual_train_and_apply(league, tmp_path):
    pytest.importorskip("sklearn")
    from ligue_poly.model import residual as R

    hist, truth = league
    rows = hist.copy()
    rng = np.random.default_rng(0)
    rows["lam"], rows["mu"] = 1.45 * np.exp(rng.normal(0, 0.2, len(rows))), 1.1 * np.exp(rng.normal(0, 0.2, len(rows)))
    rows = rows.join(all_features(hist))
    m = R.train(rows, params=dict(learning_rate=0.1, max_iter=30, max_leaf_nodes=4, min_samples_leaf=50))
    mult = m.multipliers(rows.head(20))
    assert mult.shape == (20, 2) and mult.values.min() >= R.MULT_CLIP[0] and mult.values.max() <= R.MULT_CLIP[1]
    path = tmp_path / "residual.pkl"
    m.save(path)
    m2 = R.ResidualModel.load(path)
    assert np.allclose(m2.multipliers(rows.head(20)).values, mult.values) and m2.age_days() < 1
    # 引擎：修正层乘数进入基线
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    style = dict(cfg["model"]["style"]["F1"])
    cfg["model"]["style"] = {}  # 先单独检查修正层
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist["date"].max() + pd.Timedelta(days=3))
    h, a = truth["teams"][0], truth["teams"][1]
    kick = datetime.now(timezone.utc) + timedelta(days=1)
    plain = e.predict(MatchInfo("F1", h, a, kick), use_info=False)
    info = MatchInfo("F1", h, a, kick)
    info.extra["residual"] = {"mult_home": 1.1, "mult_away": 0.9}
    adj = e.predict(info, use_info=False)
    assert adj.lam_base == pytest.approx(plain.lam_base * 1.1) and adj.mu_base == pytest.approx(plain.mu_base * 0.9)
    assert adj.details["residual"]["core"] == [round(plain.lam_base, 3), round(plain.mu_base, 3)]
    assert isinstance(e.models["F1"], SplitModel)
    # 再打开联赛风格校准：在修正层之后作用
    from ligue_poly.model.core import apply_style

    e.cfg["model"]["style"] = {"F1": style}
    styled = e.predict(info, use_info=False)
    exp = apply_style(plain.lam_base * 1.1, plain.mu_base * 0.9, style)
    assert (styled.lam_base, styled.mu_base) == pytest.approx(exp) and "style" in styled.details


def test_model_never_reads_bookmaker_odds(league, tmp_path):
    """删掉全部博彩赔率列，统计核心、特征和引擎的预测必须完全不变（概率只来自我们自己的模型）。"""
    hist, truth = league
    odds_cols = [c for c in hist.columns if c.startswith(("open_", "close_", "ah_line"))]
    assert odds_cols  # 合成数据里确实有赔率列
    no_odds = hist.drop(columns=odds_cols)
    ref = hist["date"].max() + pd.Timedelta(days=1)
    spec = CoreSpec(weights={"goals": 0.5, "sot": 0.3, "shots": 0.2}, ridge=2.0, level_half_life=180)
    a = fit_core(spec, hist, ref, "F1")
    b = fit_core(spec, no_odds, ref, "F1")
    assert np.allclose(a.attack, b.attack) and np.allclose(a.defence, b.defence) and a.rho == b.rho
    fa, fb = all_features(hist), all_features(no_odds)
    assert fa.equals(fb)
    preds = []
    for h in (hist, no_odds):
        cfg = load_config(None)
        cfg["data_dir"] = str(tmp_path)
        cfg["leagues"] = ["F1"]
        e = Engine(cfg)
        e.load_history(history=h)
        e.fit(ref_date=ref)
        p = e.predict(MatchInfo("F1", truth["teams"][0], truth["teams"][1], datetime.now(timezone.utc)))
        preds.append(p.matrix)
    assert np.array_equal(preds[0], preds[1])


def test_style_calibration():
    from ligue_poly.model.core import apply_style

    lam, mu = 1.5, 1.1
    assert apply_style(lam, mu, None) == (lam, mu) and apply_style(lam, mu, {}) == (lam, mu)
    l2, m2 = apply_style(lam, mu, {"home_shift": 0.033})
    assert l2 + m2 == pytest.approx(lam + mu) and np.log(l2 / m2) == pytest.approx(np.log(lam / mu) + 0.033)
    l3, m3 = apply_style(lam, mu, {"goal_bias": 0.031})
    assert l3 / m3 == pytest.approx(lam / mu) and l3 + m3 == pytest.approx((lam + mu) * np.exp(0.031))
    l4, m4 = apply_style(lam, mu, {"sup_scale": 0.0})
    assert l4 == pytest.approx(m4)
