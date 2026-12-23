"""2026-12-14 审核修复：盘口归属（P0-1）、同一场比赛的事件合并（P0-2）、重复兑付、回测范围标记（P1-4）。
用真实 Gamma 响应的裁剪版（tests/fixtures/），离线。"""
import copy
import json
from pathlib import Path

import pytest

from lpoly.model.markets import Outcome
from lpoly.poly.gamma import Gamma, base_slug_of
from lpoly.poly.mapping import bt_universe, check_unique_payoffs, map_market, payoff_key
from lpoly.teams import TeamRegistry
from tests.test_parsers import FakeHttp, Resp

FIX = Path(__file__).parent / "fixtures"
REG = TeamRegistry()                      # 不带 team_aliases.yaml 的热修别名：只靠代码修复
REG_RSB = TeamRegistry()                  # 带 12-14 热修别名（皇家社会和皇家社会B队同场时，别名判断要能分出嵌套的队名）
REG_RSB.add("Real Sociedad B", ["Real Sociedad de Fútbol B"])


def _ovi_rso():
    ev = json.loads((FIX / "gamma_es2_ovi_rso_more_markets.json").read_text(encoding="utf-8"))[0]
    return ev, {str(m["id"]): m for m in ev["markets"]}


def _map(m, home="Oviedo", away="Real Sociedad B", raw=("Real Oviedo", "Real Sociedad de Fútbol B"), abbr=("ovi", "rso")):
    return map_market({**m, "closed": False, "active": True}, home, away, REG, 0.05, raw[0], raw[1], abbr[0], abbr[1])


def test_team_total_side_from_slug_and_raw_name():
    _, ms = _ovi_rso()
    o42, why42 = _map(ms["7690042"])
    o48, why48 = _map(ms["7690048"])
    assert why42 is None and o42[0].outcome == Outcome("team_over", team="home", line=1.5)
    assert why48 is None and o48[0].outcome == Outcome("team_over", team="away", line=1.5)   # 以前被判给奥维耶多
    assert o48[0].condition_id and o48[0].opp_token_id == json.loads(ms["7690048"]["clobTokenIds"])[1]


def test_side_never_falls_back_to_vs_prefix():
    """标题里本队名认不出时跳过，不能判给 “A vs. B:” 前缀里的另一队（没有原名、slug 也去掉）。"""
    _, ms = _ovi_rso()
    m = {k: v for k, v in ms["7690048"].items() if k != "slug"}
    outs, why = map_market({**m, "closed": False, "active": True}, "Oviedo", "Real Sociedad B", REG, 0.05)
    assert not outs and why and "归属" in why


def test_side_conflict_is_skipped():
    _, ms = _ovi_rso()
    m = dict(ms["7690048"], slug=ms["7690048"]["slug"].replace("-away-", "-home-"))   # slug 说主队，标题是客队
    outs, why = _map(m)
    assert not outs and "冲突" in why


def test_spreads_and_all_team_totals_resolved_on_real_event():
    ev, ms = _ovi_rso()
    for m in ev["markets"]:
        t = m.get("sportsMarketType")
        if t not in ("spreads", "soccer_team_totals"):
            continue
        outs, why = _map(m)
        assert why is None, (m["slug"], why)
        side = "home" if ("-home-" in m["slug"]) else "away"
        assert outs[0].outcome.team == side, m["slug"]


def test_moneyline_side_from_abbreviation():
    evs = json.loads((FIX / "gamma_es2_rm_bur_events.json").read_text(encoding="utf-8"))
    main = next(e for e in evs if e["slug"] == "es2-rm-bur-2026-12-13")
    got = {}
    for m in main["markets"]:
        outs, why = map_market({**m, "closed": False, "active": True}, "Mallorca", "Burgos", REG, 0.05,
                               "RCD Mallorca", "Burgos CF", "rm", "bur")
        assert why is None
        got[m["slug"].rsplit("-", 1)[-1]] = outs[0].outcome.kind
    assert got == {"rm": "home", "draw": "draw", "bur": "away"}


@pytest.mark.parametrize("home,away,hraw,araw,title,side", [
    ("Espanyol", "Barcelona", "RCD Espanyol de Barcelona", "FC Barcelona", "RCD Espanyol de Barcelona O/U 1.5", "home"),
    ("Espanyol", "Barcelona", "RCD Espanyol de Barcelona", "FC Barcelona", "FC Barcelona O/U 1.5", "away"),
    ("Alaves", "Deportivo La Coruna", "Deportivo Alavés", "RC Deportivo de La Coruña", "Deportivo Alavés O/U 1.5", "home"),
    ("Alaves", "Deportivo La Coruna", "Deportivo Alavés", "RC Deportivo de La Coruña", "RC Deportivo de La Coruña O/U 1.5", "away"),
    ("Real Sociedad", "Real Sociedad B", "Real Sociedad de Fútbol", "Real Sociedad de Fútbol B", "Real Sociedad de Fútbol B O/U 1.5", "away"),
    ("Real Sociedad", "Real Sociedad B", "Real Sociedad de Fútbol", "Real Sociedad de Fútbol B", "Real Sociedad de Fútbol O/U 1.5", "home"),
])
def test_nested_team_names(home, away, hraw, araw, title, side):
    """一队名字包含另一队名字（西班牙人 vs 巴塞罗那、阿拉维斯 vs 拉科鲁尼亚、皇家社会 vs 皇家社会B队）。"""
    m = {"id": "x1", "question": f"{hraw} vs. {araw}: {title}", "groupItemTitle": title, "sportsMarketType": "soccer_team_totals",
         "line": 1.5, "outcomes": '["Over", "Under"]', "clobTokenIds": '["t1", "t2"]', "active": True,
         "slug": f"es2-a-b-2026-12-12-team-total-{side}-1pt5"}
    reg = REG_RSB if away == "Real Sociedad B" else REG
    outs, why = map_market(m, home, away, reg, 0.05, hraw, araw)
    assert why is None and outs[0].outcome.team == side
    m2 = {k: v for k, v in m.items() if k != "slug"}                     # 没有 slug 也要靠原名判对
    outs2, why2 = map_market(m2, home, away, reg, 0.05, hraw, araw)
    assert why2 is None and outs2[0].outcome.team == side
    m3 = {k: v for k, v in m2.items() if k != "groupItemTitle"}           # 只有 question：去掉 “A vs. B:” 前缀再判
    outs3, why3 = map_market(m3, home, away, reg, 0.05, hraw, araw)
    assert why3 is None and outs3[0].outcome.team == side


@pytest.mark.parametrize("line", [1.0, 2.0, 1.25, 0.75])
def test_team_totals_on_whole_and_quarter_lines_are_skipped(line):
    """整数线会退款、四分之一线会退一半，这里只会按赢 / 输结算，所以不碰。"""
    m = {"id": "x1", "question": f"FC Barcelona O/U {line}", "groupItemTitle": f"FC Barcelona O/U {line}",
         "sportsMarketType": "soccer_team_totals", "line": line, "outcomes": '["Over", "Under"]',
         "clobTokenIds": '["t1", "t2"]', "active": True}
    names = ("RCD Espanyol de Barcelona", "FC Barcelona")
    outs, why = map_market(m, "Espanyol", "Barcelona", REG, 0.05, *names)
    assert outs == [] and "half line" in why
    m = {**m, "question": "FC Barcelona O/U 1.5", "groupItemTitle": "FC Barcelona O/U 1.5", "line": 1.5}
    assert map_market(m, "Espanyol", "Barcelona", REG, 0.05, *names)[1] is None


def test_duplicate_payoff_markets_are_dropped():
    """以前的错映射：同一场两个盘口都映射成“奥维耶多进球大 1.5” → 两个盘口的代币都拿掉。"""
    _, ms = _ovi_rso()
    good, _ = _map(ms["7690042"])
    bad_m = dict(ms["7690048"], slug=ms["7690048"]["slug"].replace("-away-", "-home-"),
                 groupItemTitle="Real Oviedo O/U 1.5")                     # 模拟以前错判成主队
    bad, _ = _map(bad_m)
    keep, drop = check_unique_payoffs(good + bad)
    assert not keep and len(drop) == 4
    other, _ = _map(ms["7690041"])                                         # 不同的线不受影响
    keep2, drop2 = check_unique_payoffs(good + other)
    assert len(keep2) == 4 and not drop2


def test_payoff_key_same_for_same_result_and_bt_universe():
    a = Outcome("team_over", team="home", line=1.5)
    assert payoff_key(a) == payoff_key(a.to_dict()) != payoff_key(Outcome("team_over", team="away", line=1.5))
    assert bt_universe(a) == 1 and bt_universe(Outcome("team_over", team="home", line=0.5)) == 0
    assert bt_universe(Outcome("total_over", line=2.5)) == 1 and bt_universe(Outcome("total_over", line=3.5)) == 0
    assert bt_universe(Outcome("spread", team="away", line=1.5)) == 1 and bt_universe(Outcome("btts_yes")) == 1
    assert bt_universe(Outcome("home")) == 1


def test_base_slug_merges_all_suffixes():
    for s in ("es2-rm-bur-2026-12-13", "es2-rm-bur-2026-12-13-more-markets", "es2-rm-bur-2026-12-13-total-corners",
              "es2-rm-bur-2026-12-13-first-to-score", "es2-rm-bur-2026-12-13-halftime-result"):
        assert base_slug_of(s) == "es2-rm-bur-2026-12-13"


def _gamma_with(events):
    ko = "2099-01-01T15:00:00Z"
    evs = copy.deepcopy(events)
    for e in evs:
        for m in e["markets"]:
            m["gameStartTime"] = ko.replace("T", " ").replace("Z", "+00")
            m["closed"], m["active"], m["acceptingOrders"] = False, True, True
    fake = FakeHttp([("/sports", Resp([{"sport": "es2", "series": "10245"}])),
                     ('"series_id": 10245', Resp({"events": evs})),
                     ("game_id", Resp({"events": evs}))])
    return Gamma(fake, REG)


def test_games_merge_all_event_suffixes():
    """同一场比赛的主事件、-more-markets、-first-to-score、-halftime-result、-exact-score → 1 个 PMGame，
    gameId 取事件级的值，原名和缩写来自带 teams 的事件。"""
    evs = json.loads((FIX / "gamma_es2_rm_bur_events.json").read_text(encoding="utf-8"))
    corners = copy.deepcopy(next(e for e in evs if e["slug"].endswith("-first-to-score")))
    corners["slug"] = "es2-rm-bur-2026-12-13-total-corners"
    corners["markets"] = [dict(m, id=str(m["id"]) + "c") for m in corners["markets"]]
    g = _gamma_with(evs + [corners])
    games = g.games("SP2", "es2", lookahead_days=100000)
    assert len(games) == 1
    G = games[0]
    assert (G.home, G.away) == ("Mallorca", "Burgos") and (G.home_abbr, G.away_abbr) == ("rm", "bur")
    assert G.game_id == "90117695" and len(G.slugs) == 6
    assert len(G.markets) == sum(len(e["markets"]) for e in evs) + len(corners["markets"])


def test_mapping_invariants_on_real_events():
    """真实格式的全部盘口：映射后同一兑付只出现一次；同一盘口两个代币的兑付互补（概率之和为 1）。"""
    import numpy as np
    from lpoly.model.score_matrix import score_matrix
    evs = json.loads((FIX / "gamma_es2_rm_bur_events.json").read_text(encoding="utf-8"))
    M = score_matrix(1.3, 1.1, -0.05)
    outs = []
    for e in evs:
        for m in e["markets"]:
            o, why = map_market({**m, "closed": False, "active": True}, "Mallorca", "Burgos", REG, 0.05,
                                "RCD Mallorca", "Burgos CF", "rm", "bur")
            outs += o
            if len(o) == 2:
                assert abs(o[0].outcome.prob(M) + o[1].outcome.prob(M) - 1) < 1e-9
    keep, drop = check_unique_payoffs(outs)
    assert not drop and len(keep) == len(outs) > 50
    assert np.isfinite([o.outcome.prob(M) for o in keep]).all()
