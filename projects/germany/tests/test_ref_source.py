"""F5：取不到参考赔率（Pinnacle）时不能当成「差距不大」；报告和汇总按参考来源显示（Pinnacle / 市场平均）。"""
import numpy as np
import pandas as pd
import pytest

from blpoly import paper, sim
from blpoly.betting.edge import effective_cost, ev_per_dollar
from blpoly.config import load_config
from blpoly.model.dixon_coles import fit_dixon_coles
from blpoly.model.markets import MarketSpec
from blpoly.model.simulate import simulate_league
from blpoly.pipeline import MatchInput, evaluate_tokens, pricing_summary, price_match, write_report
from blpoly.polymarket.clob import Book
from blpoly.polymarket.gamma import PMToken

NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=24)
ODDS = {"h": 2.1, "d": 3.5, "a": 3.6, "total_line": 2.5, "over": 1.9, "under": 1.95}


def _cand(token, q_ref, gap_big, ref_book=None, ask=0.40, q=0.50):
    c = effective_cost(ask)
    return {"league": "BL1", "home": "A", "away": "B", "home_label": "A", "away_label": "B", "kickoff_utc": KO,
            "market": f"A 进球 小 1.5 ({token})", "pm_type": "soccer_team_totals", "outcome": "Under", "token_id": token,
            "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": q, "q_ref": q_ref, "gap_big": gap_big,
            "ref_book": ref_book, "best_bid": ask - 0.02, "best_ask": ask, "cost": c, "ev": ev_per_dollar(q, c),
            "fee_rate": 0.05, "fee_exp": 1.0, "_asks": [(ask, 500.0)]}


RES = pd.DataFrame({"league": ["BL1"], "kickoff": [KO], "home": ["A"], "away": ["B"], "finished": [True], "hg": [1], "ag": [0]})


def test_paper_three_groups_and_source_split(tmp_path):
    """审核复现 F5：有参考差距小 / 有参考差距大 / 没有参考，各 1 注；以前是「⚠ 1 注、差距不大 2 注」。"""
    path = tmp_path / "experimental.csv"
    c = pd.DataFrame([_cand("small", 0.47, False, "pinnacle"), _cand("big_pin", 0.38, True, "pinnacle"),
                      _cand("big_avg", 0.39, True, "fdcouk_avg"), _cand("noref", np.nan, None)])
    assert paper.record(c, NOW, path, q_band=(0.35, 0.65)) == 4
    d = paper.load(path).set_index("token_id")
    assert pd.isna(d.loc["noref", "gap_big"]) and pd.isna(d.loc["noref", "ref_book"])   # 不是 False
    assert d.loc["big_avg", "ref_book"] == "fdcouk_avg" and d.loc["small", "ref_book"] == "pinnacle"
    assert list(paper.ref_group(paper.load(path))) == ["差距不大", "和参考差距大（⚠）", "和参考差距大（⚠）", "没有参考赔率"]
    assert paper.settle(path, RES, now=KO + pd.Timedelta(hours=3)) == 4
    text = "\n".join(paper.summary_lines(path))
    assert "和参考差距大（⚠）：2 注" in text and "差距不大：1 注" in text and "没有参考赔率：1 注" in text
    assert "按参考来源：Pinnacle 1 注" in text and "市场平均 1 注" in text


def test_paper_old_rows_without_ref_book(tmp_path):
    """旧记录（没有 ref_book 列）：有 q_ref 就按 gap_big 分组，来源写「未记录」。"""
    path = tmp_path / "experimental.csv"
    paper.record(pd.DataFrame([_cand("old", 0.38, True)]), NOW, path, q_band=(0.35, 0.65))
    d = paper.load(path).drop(columns=["ref_book"])
    d.to_csv(path, index=False)
    paper.settle(path, RES, now=KO + pd.Timedelta(hours=3))
    text = "\n".join(paper.summary_lines(path))
    assert "和参考差距大（⚠）：1 注" in text and "来源未记录" in text


def test_sim_no_ref_is_blank_and_summary_groups(tmp_path):
    cfg = sim.SimConfig()
    path = tmp_path / "sim.csv"
    rows = [_cand(t, qr, gb, rb) for t, qr, gb, rb in (("p", 0.38, True, "pinnacle"), ("n", np.nan, None, None))]
    for r in rows:
        r["kickoff_utc"] = str(NOW + pd.Timedelta(hours=6))
        r["home"] = r["home_label"] = f"H{r['token_id']}"     # 不同场，免得单场上限挡住
    new = sim.trade(pd.DataFrame(rows), NOW, path, cfg)
    assert {r["token_id"] for r in new} == {"p", "n"}
    d = sim.load(path).set_index("token_id")
    assert pd.isna(d.loc["n", "gap_big"]) and d.loc["p", "ref_book"] == "pinnacle"
    res = pd.DataFrame({"league": ["BL1", "BL1"], "kickoff": [NOW + pd.Timedelta(hours=6)] * 2, "home": ["Hp", "Hn"], "away": ["B", "B"],
                        "finished": [True, True], "hg": [1, 1], "ag": [0, 0]})
    assert sim.settle(path, res, cfg, now=NOW + pd.Timedelta(hours=9)) == 2
    text = "\n".join(sim.summary_lines(path, cfg))
    assert "已结算按参考赔率分组" in text and "和参考差距大（⚠） 1 注" in text and "Pinnacle 1 注" in text and "没有参考赔率 1 注" in text


@pytest.fixture(scope="module")
def setup():
    hist, _ = simulate_league(seasons=3, seed=9, league="BL1")
    cfg = load_config(None)
    model = fit_dixon_coles(hist, half_life_days=180, kappa=3.0, league="BL1")
    ko = pd.Timestamp(hist["date"].max() + pd.Timedelta(days=7), tz="UTC")
    return hist, cfg, model, ko


def _tokens():
    spec = MarketSpec("total_over", 2.5)
    return [PMToken("t1", "Over", spec, "O/U 2.5", "m1", "totals"),
            PMToken("t2", "Under", spec.complement(), "O/U 2.5", "m1", "totals", is_first_outcome=False)]


def test_evaluate_tokens_without_reference_has_blank_gap(setup):
    hist, cfg, model, ko = setup
    p = price_match(MatchInput("BL1", "Team00", "Team01", ko), model, cfg, hist)
    books = {t.token_id: Book(t.token_id, bids=[(0.45, 100)], asks=[(0.47, 100)]) for t in _tokens()}
    c = evaluate_tokens(p, _tokens(), books, cfg)
    assert c["gap_big"].isna().all() and c["q_ref"].isna().all() and c["ref_book"].isna().all()


def test_report_labels_follow_reference_source(setup, tmp_path):
    hist, cfg, model, ko = setup
    books = {t.token_id: Book(t.token_id, bids=[(0.45, 100)], asks=[(0.47, 100)]) for t in _tokens()}
    p_avg = price_match(MatchInput("BL1", "Team00", "Team01", ko, odds={**ODDS, "book_1x2": "fdcouk_avg"}), model, cfg, hist)
    p_pin = price_match(MatchInput("BL1", "Team02", "Team03", ko, odds={**ODDS, "book_1x2": "pinnacle"}), model, cfg, hist)
    assert p_avg.ref_book == "fdcouk_avg" and p_pin.ref_book == "pinnacle"
    s_avg, s_pin = pricing_summary(p_avg), pricing_summary(p_pin)
    assert "参考（市场平均）" in s_avg and "Pinnacle" not in s_avg
    assert "Pinnacle 参考" in s_pin
    c = evaluate_tokens(p_avg, _tokens(), books, cfg)
    assert set(c["ref_book"]) == {"fdcouk_avg"} and c["q_ref"].notna().all()
    c = c.assign(pm_type="both_teams_to_score", ev=0.20, q_model=0.5)          # 让它进试验性清单
    path = write_report([p_avg], c, pd.DataFrame(), tmp_path, "20261218_0130", q_band=(0.35, 0.65))
    text = path.read_text(encoding="utf-8")
    assert "（市场平均）" in text and "不是来自 Pinnacle" in text
    q = pd.read_csv(tmp_path / "20261218_0130_all_quotes.csv")
    assert list(q.columns[:22]) == ["league", "home_label", "away_label", "home", "away", "kickoff_utc", "market", "pm_type", "outcome",
                                    "token_id", "q_model", "q_used", "best_bid", "best_ask", "cost", "ev", "z", "q_ref", "gap",
                                    "gap_big", "passed", "why_not"]
    assert "ref_book" in q.columns and set(q["ref_book"]) == {"fdcouk_avg"}
