import json
from datetime import datetime, timedelta, timezone

import numpy as np

from lpoly.betting.decide import evaluate, size_match
from lpoly.model.markets import Outcome
from lpoly.model.score_matrix import score_matrix
from lpoly.news.aggregate import player_availability
from lpoly.news.extract import Extractor
from lpoly.news.llm import extract_json
from lpoly.news.sources import Article, parse_feed
from lpoly.poly.mapping import map_market
from lpoly.storage import Store
from lpoly.teams import TeamRegistry
from lpoly.util.text import contains_fuzzy

REG = TeamRegistry()
H, A = "Villarreal", "Barcelona"


def mk(question, mtype, outcomes, line=None, git=""):
    return {"question": question, "groupItemTitle": git, "sportsMarketType": mtype, "line": line,
            "outcomes": json.dumps(outcomes), "clobTokenIds": json.dumps([f"t{i}" for i in range(len(outcomes))]),
            "active": True, "closed": False, "acceptingOrders": True}


def kinds(m):
    outs, why = map_market(m, H, A, REG)
    assert why is None, why
    return [(o.outcome.kind, o.outcome.team, o.outcome.line, o.outcome.negate) for o in outs]


def test_moneyline_and_draw():
    assert kinds(mk("Will Villarreal CF win on 2025-12-21?", "moneyline", ["Yes", "No"])) == [
        ("home", None, None, False), ("home", None, None, True)]
    assert kinds(mk("Will FC Barcelona win on 2025-12-21?", "moneyline", ["Yes", "No"]))[0][0] == "away"
    assert kinds(mk("Will Villarreal CF vs. FC Barcelona end in a draw?", "moneyline", ["Yes", "No"]))[0][0] == "draw"


def test_spread_team_outcomes():
    ks = kinds(mk("Spread: FC Barcelona (-1.5)", "spreads", ["FC Barcelona", "Villarreal CF"], line=-1.5))
    assert ks == [("spread", "away", -1.5, False), ("spread", "home", 1.5, False)]
    M = score_matrix(1.2, 1.8, -0.05)
    outs, _ = map_market(mk("Spread: FC Barcelona (-1.5)", "spreads", ["FC Barcelona", "Villarreal CF"], -1.5), H, A, REG)
    assert abs(outs[0].outcome.prob(M) + outs[1].outcome.prob(M) - 1) < 1e-12


def test_totals_team_totals_btts():
    assert kinds(mk("Villarreal CF vs. FC Barcelona: O/U 2.5", "totals", ["Over", "Under"], 2.5)) == [
        ("total_over", None, 2.5, False), ("total_under", None, 2.5, False)]
    assert kinds(mk("FC Barcelona Team Total: O/U 1.5", "soccer_team_totals", ["Over", "Under"], 1.5))[0][:3] == (
        "team_over", "away", 1.5)
    # 没有类型、只提到一支球队的 O/U → 单队大小
    assert kinds(mk("Villarreal CF O/U 0.5", "", ["Over", "Under"]))[0][:3] == ("team_over", "home", 0.5)
    assert kinds(mk("Both Teams to Score?", "both_teams_to_score", ["Yes", "No"])) == [
        ("btts_yes", None, None, False), ("btts_no", None, None, False)]


def test_bad_markets_are_skipped():
    _, why = map_market(mk("Spread: FC Barcelona (-1)", "spreads", ["FC Barcelona", "Villarreal CF"], -1.0), H, A, REG)
    assert why
    _, why = map_market(mk("Will Real Madrid win?", "moneyline", ["Yes", "No"]), H, A, REG)
    assert why


def test_evaluate_never_quotes_both_sides():
    M = score_matrix(1.5, 1.1, -0.05)
    q = Outcome("home").prob(M)
    outs, _ = map_market(mk("Will Villarreal CF win?", "moneyline", ["Yes", "No"]), H, A, REG)
    books = {"t0": {"asks": [(round(q - 0.04, 2), 500.0)], "bids": [(round(q - 0.07, 2), 500.0)], "tick": 0.01, "min_size": 5},
             "t1": {"asks": [(round(1 - q + 0.07, 2), 500.0)], "bids": [(round(1 - q + 0.04, 2), 500.0)], "tick": 0.01, "min_size": 5}}
    cfg = {"markets": ["moneyline"], "min_ev": 0.04, "min_edge_pts": 0.025, "min_price": 0.05, "max_price": 0.95,
           "prefer_maker": True, "maker_offset": 0.01, "mapping_sanity_max_diff": 0.25, "kelly_fraction": 0.25,
           "max_stake_frac_bet": 0.02, "max_stake_frac_match": 0.04, "min_liquidity_usdc": 10}
    match = {"match_key": "k", "div": "SP1", "kickoff": "2026-12-13T20:00:00+00:00", "home": H, "away": A}
    cands, _ = evaluate(match, M, outs, books, cfg, minutes_to_kickoff=60)
    assert len(cands) == 1 and cands[0].outcome["negate"] is False
    sized = size_match(M, cands, 1000, cfg)
    assert sized and 0 < sized[0].stake <= 20.0001


def test_feed_parse_and_evidence():
    xml = b"""<?xml version="1.0"?><rss><channel><item><title>Isco, baja ante el Sevilla - MARCA</title>
    <link>https://www.marca.com/x.html</link><description>&lt;p&gt;El Betis no podr\xc3\xa1 contar con Isco&lt;/p&gt;</description>
    <pubDate>Mon, 07 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"""
    arts = parse_feed(xml, "marca")
    assert len(arts) == 1 and arts[0].published.year == 2026 and "Isco" in arts[0].summary
    assert contains_fuzzy("El Betis no podrá contar con Isco, que sufre una lesión", "no podra contar con Isco")
    assert not contains_fuzzy("El Betis no podrá contar con Isco", "Fornals también es baja por gripe")


def test_extract_json_tolerant():
    assert extract_json('```json\n{"facts": []}\n```') == {"facts": []}
    assert extract_json('Sure! {"a": {"b": "}"}} trailing') == {"a": {"b": "}"}}


class FakeLLM:
    def chat_json(self, system, user, cache=True):
        aid = user.split("article_id: ")[1].split(" |")[0]
        return {"facts": [
            {"article_id": aid, "team": "Real Betis", "player": "Isco", "status": "out", "role": "key",
             "confidence": 0.9, "evidence": "no podrá contar con Isco", "applies_to_next_match": True},
            {"article_id": aid, "team": "Manchester United", "player": "X", "status": "out", "confidence": 1,
             "evidence": "no podrá contar con Isco"}], "team_events": []}, "fake"


def test_extractor_and_aggregation(tmp_path):
    store = Store(tmp_path / "t.sqlite")
    now = datetime.now(timezone.utc)
    a = Article(url="https://www.marca.com/a.html", title="Isco, baja", summary="El Betis no podrá contar con Isco.",
                published=now - timedelta(hours=2), domain="marca.com")
    st = Extractor(FakeLLM(), store, REG, lambda d: 0.8).run_team("Real Betis", "Sevilla", "Betis vs Sevilla", [a])
    assert st["facts"] == 1 and st["verified"] == 1          # 外队事实被丢弃
    av = player_availability(store, "Real Betis", now, {"out": 0.95})
    assert len(av) == 1 and abs(av[0]["p_out"] - 0.95) < 1e-9 and av[0]["role"] == "key"
    # 已处理过的文章不会再次调用大模型
    st2 = Extractor(FakeLLM(), store, REG, lambda d: 0.8).run_team("Real Betis", "Sevilla", "x", [a])
    assert st2["articles"] == 0


def test_only_full_time_goal_markets_are_mapped():
    """真实 Polymarket 盘口（2026-12 实测）：半场 / 下半场 / 角球 / 球员 / 先进球的盘口标题和全场的很像，必须跳过。"""
    q0 = "Villarreal CF vs. FC Barcelona: "
    skip = [
        mk(q0 + "1st Half O/U 0.5", "first_half_totals", ["Over", "Under"], 0.5),
        mk(q0 + "2nd Half O/U 1.5", "second_half_totals", ["Over", "Under"], 1.5),
        mk(q0 + "Villarreal CF 1st Half O/U 0.5", "soccer_first_half_team_totals", ["Over", "Under"], 0.5),
        mk(q0 + "Both Teams to Score in First Half", "both_teams_to_score_first_half", ["Yes", "No"]),
        mk(q0 + "O/U 7.5 Total Corners", "total_corners", ["Over", "Under"], 7.5),
        mk(q0 + "Villarreal CF O/U 4.5 Corners", "soccer_team_total_corners", ["Over", "Under"], 4.5),
        mk("1st Half Spread: Villarreal CF (-1.5)", "first_half_spreads", ["Villarreal CF", "FC Barcelona"], -1.5),
        mk("Villarreal CF leading at halftime?", "soccer_halftime_result", ["Yes", "No"]),
        mk("Villarreal CF to win the second half?", "soccer_second_half_result", ["Yes", "No"]),
        mk("1st Half Exact Score: Villarreal CF 0 - 0 FC Barcelona?", "soccer_first_half_exact_score", ["Yes", "No"]),
        mk("Villarreal CF to score first vs. FC Barcelona?", "soccer_first_to_score", ["Yes", "No"]),
        # 没有 sportsMarketType 时按标题判断
        mk(q0 + "1st Half O/U 1.5", "", ["Over", "Under"], 1.5),
        mk(q0 + "O/U 9.5 Total Corners", "", ["Over", "Under"], 9.5),
        mk("Will Villarreal CF win the first half?", "", ["Yes", "No"]),
    ]
    for m in skip:
        outs, why = map_market(m, H, A, REG)
        assert outs == [] and why and "非全场" in why, m["question"]
    # 全场盘口照常映射
    assert kinds(mk(q0 + "O/U 2.5", "totals", ["Over", "Under"], 2.5))[0][:3] == ("total_over", None, 2.5)
    assert kinds(mk(q0 + "Both Teams to Score", "both_teams_to_score", ["Yes", "No"]))[0][0] == "btts_yes"
    assert kinds(mk("Exact Score: Villarreal CF 2 - 1 FC Barcelona?", "soccer_exact_score", ["Yes", "No"]))[0][0] == "exact"


def test_gamma_quotes_belong_to_first_token():
    m = mk("Villarreal CF vs. FC Barcelona: O/U 2.5", "totals", ["Over", "Under"], 2.5)
    m.update(bestAsk=0.56, bestBid=0.54)
    outs, _ = map_market(m, H, A, REG)
    assert (outs[0].best_ask, outs[0].best_bid) == (0.56, 0.54)
    assert (outs[1].best_ask, outs[1].best_bid) == (0.46, 0.44)           # Under = 1 − Over 的买价 / 卖价


def test_evaluate_book_is_authoritative_and_junk_is_skipped():
    from lpoly.betting.decide import evaluate
    from lpoly.config import DEFAULTS
    cfg = {**DEFAULTS["betting"], "model_prob_range": [0.0, 1.0], "sides": "both", "kickoff_window_hours": None}
    rc = DEFAULTS["review"]
    m = mk("Will Villarreal CF win on 2025-12-21?", "moneyline", ["Yes", "No"])
    m.update(bestAsk=0.30, bestBid=0.28)
    outs, _ = map_market(m, H, A, REG)
    M = score_matrix(2.2, 0.6, -0.05)                                     # 主胜约 70%
    match = {"match_key": "k", "div": "SP1", "kickoff": "2025-12-21T20:00:00+00:00", "home": H, "away": A}
    # 默认规则：离开球 14–38 小时、只买第一个代币、模型概率 50%–65%
    book = {"t0": {"asks": [(0.50, 500.0)], "bids": [(0.48, 500.0)]}, "t1": {"asks": [(0.52, 500.0)], "bids": [(0.50, 500.0)]}}
    c, rej = evaluate(match, M, outs[:1], book, DEFAULTS["betting"], 600, rc)
    assert not c and "不在 14–38 小时" in rej[0]["reason"]
    c, rej = evaluate(match, M, outs[:1], book, DEFAULTS["betting"], 24 * 60, rc)
    assert not c and "不在 50%–65%" in rej[0]["reason"]                   # 70% 的主胜排除
    c, rej = evaluate(match, M, outs[1:2], book, DEFAULTS["betting"], 24 * 60, rc)
    assert not c and "第一个队方向" in rej[0]["reason"] and outs[0].first and not outs[1].first
    # 订单簿里没有卖单：不能再用 Gamma 的旧卖价 0.30 下单
    c, rej = evaluate(match, M, outs[:1], {"t0": {"asks": [], "bids": [(0.6, 100.0)]}}, cfg, 600, rc)
    assert not c and any("没有可参考" in r["reason"] or "没有报价" in r["reason"] for r in rej)
    # 两边都有但价差 40 个点：不是“和市场有分歧”，直接排除
    c, rej = evaluate(match, M, outs[:1], {"t0": {"asks": [(0.50, 100.0)], "bids": [(0.10, 100.0)]}}, cfg, 600, rc)
    assert not c and "没有可参考的市场价" in rej[0]["reason"]
    # 正常盘口、差距 ≥10 个点：标记待复核
    c, _ = evaluate(match, M, outs[:1], {"t0": {"asks": [(0.50, 500.0)], "bids": [(0.48, 500.0)]}}, cfg, 600, rc)
    assert c and c[0].flag == "review" and c[0].gap > 0.10


def test_wide_spread_is_never_a_bet():
    """价差 30 个点的薄盘口：差距不大也不下注（中间价没有参考意义）。"""
    from lpoly.betting.decide import evaluate
    from lpoly.config import DEFAULTS
    m = mk("Will Villarreal CF win on 2025-12-21?", "moneyline", ["Yes", "No"])
    outs, _ = map_market(m, H, A, REG)
    M = score_matrix(1.6, 1.0, -0.05)
    match = {"match_key": "k", "div": "SP1", "kickoff": "2025-12-21T20:00:00+00:00", "home": H, "away": A}
    q = outs[0].outcome.prob(M)
    books = {"t0": {"asks": [(round(q + 0.15, 2), 100.0)], "bids": [(round(q - 0.15, 2), 100.0)]}}
    cfg = {**DEFAULTS["betting"], "model_prob_range": [0.0, 1.0], "sides": "both", "kickoff_window_hours": None}
    c, rej = evaluate(match, M, outs[:1], books, cfg, 600, DEFAULTS["review"])
    assert not c and "价差过大" in rej[0]["reason"]
