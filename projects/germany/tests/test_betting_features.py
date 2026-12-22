import math

import numpy as np
import pandas as pd
import pytest

from blpoly.betting.edge import EdgeConfig, evaluate_edge, kelly_binary, taker_fee_per_share, walk_book
from blpoly.betting.kelly import joint_kelly_full, size_match
from blpoly.features.availability import Absence, Player, availability_adjustments, lineup_loss
from blpoly.features.discipline import CardEvent, compute_suspensions, red_card_adjustments, suspensions_from_dfb_text
from blpoly.model.markets import MarketSpec, price
from blpoly.model.score_matrix import score_matrix


@pytest.mark.parametrize("p,fee100", [(0.10, 0.45), (0.30, 1.05), (0.50, 1.25), (0.70, 1.05), (0.90, 0.45)])
def test_fee_matches_polymarket_docs_table(p, fee100):
    assert 100 * taker_fee_per_share(p) == pytest.approx(fee100)


def test_kelly_single_and_joint():
    m = score_matrix(1.6, 1.2, -0.05)
    spec = MarketSpec("total_over", 2.5)
    q = price(m, spec)["p_win"]
    c = q - 0.06
    f_single = kelly_binary(q, c)
    assert f_single == pytest.approx((q - c) / (1 - c))
    f_joint = joint_kelly_full(m, [(spec, c)])
    assert f_joint[0] == pytest.approx(f_single, abs=2e-3)
    f_dup = joint_kelly_full(m, [(spec, c), (spec, c)])
    assert f_dup.sum() == pytest.approx(f_single, abs=3e-3)  # 完全相关的两注不应加倍


def test_size_match_caps():
    m = score_matrix(1.6, 1.2, -0.05)
    bets = [(MarketSpec("total_over", 2.5), 0.40), (MarketSpec("btts_yes"), 0.40)]
    f = size_match(m, bets, fraction=0.25, max_single=0.02, max_match=0.03)
    assert np.all(f <= 0.02 + 1e-12) and f.sum() <= 0.03 + 1e-12


def test_walk_book_and_edge_filter():
    r = walk_book([(0.40, 100), (0.45, 100)], usd=60)
    assert r["filled"] and 0.40 < r["avg_cost"] < 0.47
    cfg = EdgeConfig()
    good = evaluate_edge(0.60, 0.01, 0.48, 0.46, cfg)
    assert good.passed and good.ev > 0.04
    noisy = evaluate_edge(0.60, 0.10, 0.48, 0.46, cfg)
    assert not noisy.passed  # 优势小于 2 倍标准误
    flagged = evaluate_edge(0.60, 0.01, 0.48, 0.46, cfg, flags=["需复核：换帅"])
    assert not flagged.passed


def _squad():
    sq = [Player("Tom Torwart", "A", "GK", 1.4, None, 0.95)]
    sq += [Player(f"D{k}", "A", "DEF", 1.0, None, 0.9) for k in range(4)]
    sq += [Player(f"M{k}", "A", "MID", 1.0, 0.1, 0.9) for k in range(4)]
    sq += [Player("Harry Kane", "A", "FWD", 2.0, 0.30, 1.0), Player("Backup Nine", "A", "FWD", 1.0, 0.05, 0.1)]
    return sq


def test_key_striker_absence_about_minus_ten_percent():
    d_att, d_def, det = lineup_loss(_squad(), [Absence("H. Kane", "A", 1.0, "injury", "test")])
    assert det.iloc[0]["player"] == "Harry Kane"
    assert d_att == pytest.approx(0.30 * (1 - 0.5))
    adj = availability_adjustments("home", "A", d_att, d_def, k_att=0.7)
    own = [a for a in adj if a.side == "home"][0]
    assert math.exp(own.log_mult) == pytest.approx(math.exp(-0.105), abs=1e-6)


def test_unknown_squad_gives_mild_effect():
    d_att, d_def, _ = lineup_loss([], [Absence("Someone", "B", 1.0, "injury", "test")])
    assert 0 < d_att < 0.05 and 0 < d_def < 0.05


def test_yellow_card_suspension_logic():
    dates = [pd.Timestamp("2026-08-22") + pd.Timedelta(days=7 * k) for k in range(10)]
    ev = [CardEvent(dates[k], "A", "P", "Y") for k in range(5)]
    s, risk = compute_suspensions(ev, {"A": dates}, dates[5])
    assert len(s) == 1 and s[0].matches_left == 1 and "第 5 张" in s[0].reason
    s2, _ = compute_suspensions(ev, {"A": dates}, dates[6])
    assert s2 == []  # 已在 dates[5] 停赛
    ev4 = ev[:4]
    _, risk4 = compute_suspensions(ev4, {"A": dates}, dates[5])
    assert list(risk4["player"]) == ["P"]
    yr = [CardEvent(dates[0], "A", "Q", "Y"), CardEvent(dates[0], "A", "Q", "YR")]
    s3, _ = compute_suspensions(yr, {"A": dates}, dates[1])
    assert len(s3) == 1 and s3[0].reason == "两黄变红"


def test_red_card_adjustment_size_and_dfb_text():
    adj = red_card_adjustments("home", "A", 0.10, 0.05)
    own = math.exp([a for a in adj if a.side == "home"][0].log_mult) - 1
    assert own == pytest.approx(-0.05 * 0.35 * 0.35)
    assert suspensions_from_dfb_text("zwei Meisterschaftsspiele") == 2
    assert suspensions_from_dfb_text("noch ein Meisterschaftsspiel") == 1
    assert suspensions_from_dfb_text("ein Pokalspiel") is None


def test_same_player_different_spellings_counted_once():
    from blpoly.features.availability import Absence, lineup_loss

    one = lineup_loss([], [Absence("Gustaf Nilsson", "Hertha", 0.75, "news", "news", position="FWD")])
    two = lineup_loss([], [Absence("Gustaf Nilsson", "Hertha", 0.75, "news", "news", position="FWD"),
                           Absence("Nilsson", "Hertha", 0.5, "news", "news", position="FWD")])
    assert two[0] == one[0] and two[1] == one[1]
    assert len(two[2]) == 1
