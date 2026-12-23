from __future__ import annotations

import market as M
import pytest
from polysoccer.contracts import LINE, SIDE, TITLE, Contract, read


def test_reads_every_market_of_a_real_match():
    (match,), left_out = read(M.events())
    assert (match.key, match.league, match.home, match.away) == (M.KEY, "es2", "RCD Mallorca", "Burgos CF")
    assert match.kickoff == M.KICKOFF and not match.live
    assert len(match.listings) == sum(len(e["markets"]) for e in M.EVENTS) == 92
    assert not left_out


@pytest.mark.parametrize(
    "slug, contract",
    [
        ("rm", Contract("win", "home")),
        ("bur", Contract("win", "away")),
        ("draw", Contract("draw")),
        ("total-2pt5", Contract("over", line=2.5)),
        ("spread-away-1pt5", Contract("spread", "away", -1.5)),
        ("team-total-home-0pt5", Contract("team_over", "home", 0.5)),
        ("first-half-total-1pt5", Contract("over", line=1.5, period="half")),
        ("first-half-team-total-away-0pt5", Contract("team_over", "away", 0.5, "half")),
        ("btts", Contract("btts")),
        ("btts-first-half", Contract("btts", period="half")),
        ("halftime-result-draw", Contract("draw", period="half")),
        ("halftime-result-away", Contract("win", "away", period="half")),
        ("exact-score-2-1", Contract("score", score=(2, 1))),
        ("exact-score-any-other", Contract("other_score", listed=6)),
        ("first-to-score-home", Contract("first", "home")),
        ("first-to-score-neither", Contract("first")),
    ],
)
def test_contracts(slug, contract):
    assert M.LISTINGS[slug].contract == contract


def _with(ending: str, **changes):
    listed = M.events()
    for event in listed:
        for market in event["markets"]:
            if market["slug"] == f"{M.KEY}-{ending}":
                market.update(changes)
    return read(listed)


@pytest.mark.parametrize(
    "slug, changes, why",
    [
        ("total-2pt5", {"line": 3.5}, TITLE),  # the title says 2.5
        ("total-2pt5", {"line": None}, TITLE),
        ("total-2pt5", {"groupItemTitle": "Total Corners O/U 2.5"}, TITLE),
        ("total-2pt5", {"line": 2, "groupItemTitle": "O/U 2"}, LINE),
        ("total-2pt5", {"line": 2.25, "groupItemTitle": "O/U 2.25"}, LINE),
        ("total-2pt5", {"outcomes": '["Under", "Over"]'}, TITLE),
        ("total-2pt5", {"sportsMarketType": "total_corners"}, "不做的盘口 total_corners"),
        ("team-total-home-0pt5", {"slug": f"{M.KEY}-team-total-away-0pt5"}, SIDE),
        ("team-total-home-0pt5", {"groupItemTitle": "Mallorca O/U 0.5"}, TITLE),
        ("spread-home-1pt5", {"outcomes": '["Burgos CF", "RCD Mallorca"]'}, TITLE),
        ("spread-home-1pt5", {"line": 1.5}, TITLE),
        ("btts", {"groupItemTitle": "Both Teams to Score in Both Halves"}, TITLE),
        ("exact-score-2-1", {"groupItemTitle": "Burgos CF 2 - 1 RCD Mallorca"}, TITLE),
        ("halftime-result-home", {"slug": f"{M.KEY}-halftime-result-away"}, SIDE),
        ("btts", {"clobTokenIds": None, "positionIds": None}, "没有代币号"),
    ],
)
def test_what_does_not_agree_is_left_out(slug, changes, why):
    (match,), left_out = _with(slug, **changes)
    assert left_out[why] >= 1
    assert len(match.listings) <= 91


def test_two_markets_for_one_contract_drop_both():
    (match,), left_out = _with("total-3pt5", line=2.5, groupItemTitle="O/U 2.5")
    assert left_out["同一个盘口列了两次"] == 2
    assert Contract("over", line=2.5) not in {i.contract for i in match.listings}


def test_any_other_score_needs_the_full_list():
    (match,), left_out = _with("exact-score-2-1", sportsMarketType="")
    assert not any(i.contract.kind == "other_score" for i in match.listings)
    assert left_out["“其他比分”，列出的比分不全"] == 1


def test_teams_come_from_the_match_itself():
    listed = M.events()
    listed[0]["title"] = "Burgos CF vs. RCD Mallorca"  # home and away no longer agree with the slug
    matches, left_out = read(listed)
    assert not matches and left_out["认不出主客队的比赛"] == 1
    matches, left_out = read(M.events()[1:])
    assert not matches and left_out["没有主事件的比赛"] == 1


def test_other_competitions_are_not_ours():
    listed = M.events()
    for event in listed:
        event["slug"] = event["slug"].replace("es2-", "ucl-")
    assert read(listed) == ([], {})


def test_closed_markets_and_free_ones():
    (match,), _ = _with("btts", acceptingOrders=False, feesEnabled=False)
    item = next(i for i in match.listings if i.contract == Contract("btts"))
    assert not item.open and item.fee.per_share(0.5) == 0
    assert M.LISTINGS["btts"].open and M.LISTINGS["btts"].fee.per_share(0.5) == pytest.approx(0.0125)
