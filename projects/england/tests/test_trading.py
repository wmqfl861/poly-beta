import json

import numpy as np
import pandas as pd
import pytest

from engpoly.betting.edge import quote, required_edge, round_to_tick, taker_fee_per_share
from engpoly.betting.kelly import joint_kelly, single_kelly
from engpoly.data.polymarket import Book, assign_selections, group_games, parse_book, parse_market
from engpoly.model.markets import Selection, payoff_matrix
from engpoly.model.score_matrix import dc_matrix
from engpoly.utils.teams import TeamResolver


# ---------------------------------------------------------------- fees / quotes
def test_fee_matches_polymarket_table():
    # 官方体育费率表：100 股、价格 0.50 → 1.25 USDC；0.10 → 0.45 USDC
    assert abs(100 * taker_fee_per_share(0.50) - 1.25) < 1e-9
    assert abs(100 * taker_fee_per_share(0.10) - 0.45) < 1e-9
    assert abs(100 * taker_fee_per_share(0.70) - 1.05) < 1e-9


def test_quote_maker_and_taker():
    book = Book("t", bids=[(0.48, 100)], asks=[(0.50, 50), (0.52, 500)], tick_size=0.01, min_order_size=5)
    q = quote("t", p_model=0.58, book=book, target_usd=40, min_edge=0.03)
    # 40 USDC / 0.50 = 80 股：吃完 0.50 档的 50 股再吃 0.52 → 限价 0.52
    assert q.taker_price == 0.52
    assert abs(q.taker_cost - (0.52 + 0.05 * 0.52 * 0.48)) < 1e-12
    # 挂单：最优买价 + 1 跳 = 0.49，低于上限 0.55 与卖一 − 1 跳 0.49
    assert q.maker_price == 0.49 and abs(q.maker_edge - 0.09) < 1e-9
    assert round_to_tick(0.5549, 0.01) == 0.55


def test_required_edge_adds_penalties():
    cfg = {"min_edge": {"totals": 0.025}, "no_market_extra_edge": 0.01, "uncertainty_extra_edge": 0.015}
    assert required_edge("totals", cfg, True, False) == 0.025
    assert abs(required_edge("totals", cfg, False, True) - 0.05) < 1e-12


# ---------------------------------------------------------------- kelly
def test_joint_kelly_single_bet_matches_closed_form():
    # 二元合约：比分矩阵上的“主胜”概率 p，成本 c → f* = (p − c)/(1 − c)
    m = dc_matrix(1.6, 1.0, 0.0)
    pay = payoff_matrix(Selection("home_win"), m.shape[0])
    p = float((m * pay).sum())
    c = p - 0.06
    f = joint_kelly(m, [pay], [c], max_total=1.0, fraction=1.0)
    assert abs(f[0] - single_kelly(p, c)) < 2e-3


def test_joint_kelly_no_edge_no_bet_and_caps():
    m = dc_matrix(1.3, 1.3, -0.05)
    pays = [payoff_matrix(Selection("home_win"), 16), payoff_matrix(Selection("away_win"), 16)]
    ps = [float((m * x).sum()) for x in pays]
    f = joint_kelly(m, pays, [ps[0] + 0.02, ps[1] + 0.02], max_total=0.5, fraction=1.0)
    assert np.allclose(f, 0)
    f2 = joint_kelly(m, pays, [ps[0] - 0.1, ps[1] - 0.1], max_total=0.05, fraction=0.25)
    assert f2.sum() <= 0.05 * 0.25 + 1e-6


def test_joint_kelly_reduces_correlated_positions():
    m = dc_matrix(1.8, 0.9, -0.05)
    pw, po = payoff_matrix(Selection("home_win"), 16), payoff_matrix(Selection("total_over", line=2.5), 16)
    p1, p2 = float((m * pw).sum()), float((m * po).sum())
    c1, c2 = p1 - 0.05, p2 - 0.05
    joint = joint_kelly(m, [pw, po], [c1, c2], max_total=1.0, fraction=1.0)
    alone = [single_kelly(p1, c1), single_kelly(p2, c2)]
    assert joint.sum() < sum(alone)  # 正相关的两注一起下时总仓位更小


# ---------------------------------------------------------------- polymarket parsing
def _ev(home="Aston Villa FC", away="Liverpool FC", v2=False):
    def mk(q, git, smt, outcomes, line=None, mid="m"):
        ids = [f"{mid}-0", f"{mid}-1"]
        d = {"id": mid, "question": q, "groupItemTitle": git, "sportsMarketType": smt, "line": line,
             "outcomes": json.dumps(outcomes), "gameStartTime": "2026-12-13 15:00:00+00", "conditionId": "0x" + mid}
        if v2:
            d.update({"version": "v2", "positionIds": ids, "clobTokenIds": None})
        else:
            d.update({"version": "v1", "clobTokenIds": json.dumps(ids)})
        return d
    main = {"id": "e1", "slug": "epl-ast-liv-2026-12-13", "title": f"{home} vs. {away}",
            "teams": [{"name": home, "ordering": "home"}, {"name": away, "ordering": "away"}],
            "markets": [mk(f"Will {home} win on 2026-12-13?", home, "moneyline", ["Yes", "No"], mid="ml-h"),
                        mk(f"Will {home} vs. {away} end in a draw?", f"Draw ({home} vs. {away})", "moneyline", ["Yes", "No"], mid="ml-d"),
                        mk(f"Will {away} win on 2026-12-13?", away, "moneyline", ["Yes", "No"], mid="ml-a")]}
    more = {"id": "e2", "slug": "epl-ast-liv-2026-12-13-more-markets", "title": f"{home} vs. {away} - More Markets",
            "markets": [mk(f"Spread: {away} (-1.5)", f"{away} (-1.5)", "spreads", [away, home], -1.5, "sp"),
                        mk(f"{home} vs. {away}: O/U 2.5", "O/U 2.5", "totals", ["Over", "Under"], 2.5, "tot"),
                        mk(f"{home} Totals: O/U 1.5", f"{home} O/U 1.5", "team_totals", ["Over", "Under"], 1.5, "tt"),
                        mk(f"{home} vs. {away}: Both Teams to Score", "Both Teams to Score", "both_teams_to_score", ["Yes", "No"], None, "bt"),
                        mk("1st Half O/U 0.5", "1st Half O/U 0.5", "first_half_totals", ["Over", "Under"], 0.5, "fh")]}
    return [main, more]


@pytest.mark.parametrize("v2", [False, True])
def test_group_and_assign_selections(v2):
    r = TeamResolver()
    games = group_games(_ev(v2=v2), "epl", r)
    assert len(games) == 1
    g = games[0]
    assert (g.home, g.away) == ("Aston Villa", "Liverpool")
    assert g.kickoff_utc == pd.Timestamp("2026-12-13 15:00:00+00:00")
    assign_selections(g, r)
    sel = {o.token_id: o.selection for m in g.markets for o in m.outcomes}
    assert sel["ml-h-0"] == Selection("home_win") and sel["ml-h-1"] == Selection("not_home_win")
    assert sel["ml-d-0"] == Selection("draw") and sel["ml-a-0"] == Selection("away_win")
    # Spread: Liverpool (-1.5) → 代币 0 = 客队 -1.5，代币 1 = 主队 +1.5
    assert sel["sp-0"] == Selection("spread", "away", -1.5) and sel["sp-1"] == Selection("spread", "home", 1.5)
    assert sel["tot-0"] == Selection("total_over", line=2.5) and sel["tot-1"] == Selection("total_under", line=2.5)
    assert sel["tt-0"] == Selection("team_over", "home", 1.5)
    assert sel["bt-0"] == Selection("btts_yes") and sel["bt-1"] == Selection("btts_no")
    assert sel["fh-0"] is None  # 半场盘口不在范围内


def test_spread_tokens_are_complementary_on_matrix():
    r = TeamResolver()
    g = group_games(_ev(), "epl", r)[0]
    assign_selections(g, r)
    sp = next(m for m in g.markets if m.market_type == "spreads")
    mtx = dc_matrix(1.2, 1.7, -0.05)
    ps = [float((mtx * payoff_matrix(o.selection, 16)).sum()) for o in sp.outcomes]
    assert abs(sum(ps) - 1) < 1e-12


def test_kickoff_falls_back_to_slug_date_when_stale():
    ev = _ev()
    for e in ev:
        for m in e["markets"]:
            m["gameStartTime"] = "2026-12-10 19:00:00+00"  # 三天前的旧值
    g = group_games(ev, "epl", TeamResolver())[0]
    assert g.kickoff_utc.date() == pd.Timestamp("2026-12-13").date()


def test_parse_book_sorts_levels():
    b = parse_book({"asset_id": "x", "bids": [{"price": "0.40", "size": "10"}, {"price": "0.45", "size": "5"}],
                    "asks": [{"price": "0.55", "size": "7"}, {"price": "0.50", "size": "3"}], "tick_size": "0.01"})
    assert b.best_bid == 0.45 and b.best_ask == 0.50
    vwap, got, last = b.ask_vwap(6)
    assert got == 6 and last == 0.55 and abs(vwap - (3 * 0.50 + 3 * 0.55) / 6) < 1e-12


def test_parse_market_rejects_non_binary():
    assert parse_market({"outcomes": json.dumps(["A", "B", "C"]), "clobTokenIds": json.dumps(["1", "2", "3"])}, {}) is None


def test_team_totals_side_uses_the_named_team_not_the_longer_name():
    """真实问题文字以“主队 vs 客队:”开头；曾把伊普斯维奇的单队大小球全标成纽卡斯尔（名字更长）。"""
    from engpoly.data.polymarket import PolyGame, PolyMarket, PolyOutcome
    from engpoly.utils.teams import default_resolver

    def tt(team_full, line, git=True, tok=""):
        q = f"Ipswich Town FC vs. Newcastle United FC: {team_full} O/U {line}"
        return PolyMarket(market_id=tok, condition_id=tok, slug=tok, event_slug="e", question=q,
                          group_item_title=f"{team_full} O/U {line}" if git else "", market_type="soccer_team_totals",
                          line=line, outcomes=[PolyOutcome("Over", tok + "o"), PolyOutcome("Under", tok + "u")])

    def spread(git):
        return PolyMarket(market_id="s", condition_id="s", slug="s", event_slug="e",
                          question="Ipswich Town FC vs. Newcastle United FC: Spread Ipswich Town FC (-1.5)",
                          group_item_title="Ipswich Town FC (-1.5)" if git else "", market_type="spreads", line=-1.5,
                          outcomes=[PolyOutcome("Ipswich Town FC", "s1"), PolyOutcome("Newcastle United FC", "s2")])

    g = PolyGame(base_slug="epl-ips-new-2026-12-12", sport="epl", title="Ipswich Town FC vs. Newcastle United FC",
                 home="Ipswich", away="Newcastle", kickoff_utc=None)
    g.markets = [tt("Ipswich Town FC", 1.5, tok="a"), tt("Ipswich Town FC", 2.5, git=False, tok="b"),
                 tt("Newcastle United FC", 1.5, tok="c"), spread(False)]
    assign_selections(g, default_resolver())
    sel = {o.token_id: o.selection for m in g.markets for o in m.outcomes}
    assert (sel["ao"].kind, sel["ao"].side, sel["ao"].line) == ("team_over", "home", 1.5)
    assert (sel["bu"].kind, sel["bu"].side) == ("team_under", "home")          # 没有分组标题时用冒号后的部分
    assert (sel["co"].kind, sel["co"].side) == ("team_over", "away")
    assert (sel["s1"].side, sel["s1"].line, sel["s2"].side, sel["s2"].line) == ("home", -1.5, "away", 1.5)


def test_one_sided_and_wide_books_are_not_traded():
    """只有买价、没有卖价（或价差过宽）的盘口不下单；正常双边盘口照常。"""
    from engpoly.betting.planner import evaluate_game
    from engpoly.data.polymarket import PolyGame, PolyMarket, PolyOutcome, Selection
    from engpoly.model.pipeline import MatchForecast
    from engpoly.model.score_matrix import dc_matrix

    mat = dc_matrix(1.6, 1.1, -0.05, 10)
    fc = MatchForecast(inputs=None, lam_base=(1.6, 1.1), lam_model=(1.6, 1.1), lam_market=(1.6, 1.1),
                       lam_final=(1.6, 1.1), rho=-0.05, p_red=(0.05, 0.05), matrix=mat, uncertain=False,
                       notes=[], items=[])

    def mk(tok, line):
        return PolyMarket(market_id=tok, condition_id=tok, slug=tok, event_slug="e", question=f"O/U {line}",
                          group_item_title=f"O/U {line}", market_type="totals", line=line,
                          outcomes=[PolyOutcome("Under", tok, Selection("total_under", line=line, label=f"小 {line}"))])

    g = PolyGame(base_slug="epl-a-b", sport="epl", title="A vs B", home="Arsenal", away="Chelsea", kickoff_utc=None)
    g.markets = [mk("one", 7.5), mk("wide", 3.5), mk("ok", 2.5)]
    books = {"one": parse_book({"asset_id": "one", "bids": [{"price": "0.02", "size": "100"}], "asks": []}),
             "wide": parse_book({"asset_id": "wide", "bids": [{"price": "0.40", "size": "100"}],
                                 "asks": [{"price": "0.80", "size": "100"}]}),
             "ok": parse_book({"asset_id": "ok", "bids": [{"price": "0.44", "size": "100"}],
                               "asks": [{"price": "0.48", "size": "100"}]})}
    cfg = {"min_edge": {"totals": 0.025}, "min_ev": 0.04, "order_mode": "maker", "max_spread": 0.10}
    c = {x.outcome.token_id: x for x in evaluate_game(g, fc, books, cfg)}
    assert c["one"].order_kind == "none" and "单边" in c["one"].note
    assert c["wide"].order_kind == "none" and "价差" in c["wide"].note
    assert c["ok"].p > 0.48 and c["ok"].order_kind == "maker" and c["ok"].price == 0.45   # 小 2.5 约 0.49
