"""用与 Gamma 真实返回一致的字段（2026-11 核实的法甲事件）测试盘口识别。"""
import json
from datetime import datetime, timezone

import pytest

from ligue_poly.betting.staking import win_mask
from ligue_poly.model.markets import MarketPricer, score_matrix
from ligue_poly.polymarket.clob import normalize_book
from ligue_poly.polymarket.gamma import MAIN_SLUG_RE, classify_market, parse_kickoff, parse_title

H, A = "Olympique Lyonnais", "AS Monaco FC"
FEE = {"exponent": 1, "rate": 0.05, "takerOnly": True, "rebateRate": 0.15}


def mkt(**kw):
    base = {"id": "1", "outcomes": json.dumps(["Yes", "No"]), "clobTokenIds": json.dumps(["111", "222"]),
            "gameStartTime": "2026-11-29 19:45:00+00", "feeSchedule": FEE, "orderPriceMinTickSize": 0.01,
            "orderMinSize": 5, "acceptingOrders": True, "negRisk": True}
    base.update(kw)
    return base


def test_slug_regex():
    assert MAIN_SLUG_RE.match("fl1-lyo-asm-2026-11-29")
    assert MAIN_SLUG_RE.match("fr2-fcs-usd-2026-11-23")
    assert not MAIN_SLUG_RE.match("fl1-lyo-asm-2026-11-29-more-markets")
    assert not MAIN_SLUG_RE.match("fl1-ang-tro-2026-09-19-total-corners")


def test_title_and_kickoff():
    assert parse_title("Olympique Lyonnais vs. AS Monaco FC") == (H, A)
    assert parse_title("Olympique Lyonnais vs. AS Monaco FC - More Markets") == (H, A)
    k = parse_kickoff({"gameStartTime": "2026-11-29 19:45:00+00"})
    assert k == datetime(2026, 11, 29, 19, 45, tzinfo=timezone.utc)


def test_moneyline_markets():
    home = mkt(question="Will Olympique Lyonnais win on 2026-11-29?", sportsMarketType="moneyline",
               marketMetadata={"opticOddsSelectionLine": "home"}, slug="fl1-lyo-asm-2026-11-29-lyo")
    draw = mkt(question="Will Olympique Lyonnais vs. AS Monaco FC end in a draw?", sportsMarketType="moneyline",
               marketMetadata={"opticOddsSelectionLine": "draw"})
    away_no_meta = mkt(question="Will AS Monaco FC win on 2026-11-29?", sportsMarketType="moneyline")
    o = classify_market(home, H, A, "k") + classify_market(draw, H, A, "k") + classify_market(away_no_meta, H, A, "k")
    assert [x.selection for x in o] == [
        {"result": "home", "negate": False}, {"result": "home", "negate": True},
        {"result": "draw", "negate": False}, {"result": "draw", "negate": True},
        {"result": "away", "negate": False}, {"result": "away", "negate": True}]
    assert o[0].token_id == "111" and o[1].token_id == "222"
    assert o[0].fee_rate == 0.05 and o[0].fee_exponent == 1


def test_spread_total_btts_team_total():
    sp = mkt(question="Spread: AS Monaco FC (-1.5)", sportsMarketType="spreads", line=-1.5,
             slug="fl1-lyo-asm-2026-11-29-spread-away-1pt5", outcomes=json.dumps([A, H]))
    tot = mkt(question=f"{H} vs. {A}: O/U 2.5", sportsMarketType="totals", line=2.5,
              outcomes=json.dumps(["Over", "Under"]))
    btts = mkt(question=f"{H} vs. {A}: Both Teams to Score", sportsMarketType="both_teams_to_score")
    tt = mkt(question=f"{H} vs. {A}: {H} O/U 1.5", sportsMarketType="soccer_team_totals", line=1.5,
             slug="fl1-lyo-asm-2026-11-29-team-total-home-1pt5", outcomes=json.dumps(["Over", "Under"]))
    fh = mkt(question=f"{H} vs. {A}: 1st Half O/U 0.5", sportsMarketType="first_half_totals", line=0.5)
    closed = mkt(question=f"{H} vs. {A}: O/U 3.5", sportsMarketType="totals", line=3.5, closed=True)
    s = classify_market(sp, H, A, "k")
    assert s[0].selection == {"side": "away", "line": -1.5}
    assert s[1].selection == {"side": "away", "line": -1.5, "negate": True}
    t = classify_market(tot, H, A, "k")
    assert [x.selection["direction"] for x in t] == ["over", "under"]
    b = classify_market(btts, H, A, "k")
    assert [x.selection["answer"] for x in b] == ["yes", "no"]
    q = classify_market(tt, H, A, "k")
    assert q[0].selection == {"side": "home", "direction": "over", "line": 1.5}
    assert classify_market(fh, H, A, "k") == []
    assert classify_market(closed, H, A, "k") == []


def test_fallback_regex_without_market_type():
    tot = mkt(question=f"{H} vs. {A}: O/U 2.5", outcomes=json.dumps(["Over", "Under"]))
    tt = mkt(question=f"{H} vs. {A}: {A} O/U 0.5", outcomes=json.dumps(["Over", "Under"]))
    sp = mkt(question="Spread: Olympique Lyonnais (-2.5)", outcomes=json.dumps([H, A]))
    assert classify_market(tot, H, A, "k")[0].kind == "total"
    r = classify_market(tt, H, A, "k")
    assert r[0].kind == "team_total" and r[0].selection["side"] == "away" and r[0].selection["line"] == 0.5
    s = classify_market(sp, H, A, "k")
    assert s[0].selection == {"side": "home", "line": -2.5}


def test_outcome_pairs_are_complementary():
    P = score_matrix(1.3, 1.4, -0.05)
    n = P.shape[0]
    for m in [mkt(question="Spread: Olympique Lyonnais (-1.5)", sportsMarketType="spreads", line=-1.5,
                  slug="x-spread-home-1pt5", outcomes=json.dumps([H, A])),
              mkt(question=f"{H} vs. {A}: O/U 2.5", sportsMarketType="totals", line=2.5,
                  outcomes=json.dumps(["Over", "Under"])),
              mkt(question=f"{H} vs. {A}: Both Teams to Score", sportsMarketType="both_teams_to_score")]:
        a, b = classify_market(m, H, A, "k")
        pa = P[win_mask(n, a.kind, **a.selection)].sum()
        pb = P[win_mask(n, b.kind, **b.selection)].sum()
        assert pa + pb == pytest.approx(1.0)


def test_book_normalization_best_first():
    raw = {"asset_id": "111", "bids": [{"price": "0.40", "size": "10"}, {"price": "0.45", "size": "5"}],
           "asks": [{"price": "0.55", "size": "7"}, {"price": "0.50", "size": "3"}], "tick_size": "0.01",
           "min_order_size": "5"}
    b = normalize_book(raw)
    assert b["best_bid"] == 0.45 and b["best_ask"] == 0.50
    assert b["asks"][0] == (0.50, 3.0)


class _Resp:
    def __init__(self, code, payload):
        self.status_code, self._p = code, payload

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _Sess:
    def __init__(self, pages, by_slug):
        self.pages, self.by_slug, self.params = list(pages), by_slug, []

    def get(self, url, params=None, timeout=None):
        if "/events/slug/" in url:
            slug = url.rsplit("/", 1)[-1]
            return _Resp(200, self.by_slug[slug]) if slug in self.by_slug else _Resp(404, None)
        self.params.append(dict(params))
        return _Resp(200, self.pages.pop(0) if self.pages else [])


def test_gamma_listing_and_load_match():
    from datetime import timedelta

    from ligue_poly.polymarket.gamma import GammaClient

    day = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
    start = f"{day} 19:45:00+00"
    main = {"slug": f"fl1-lyo-asm-{day}", "title": f"{H} vs. {A}", "markets": [
        mkt(question=f"Will {H} win on {day}?", sportsMarketType="moneyline", gameStartTime=start,
            marketMetadata={"opticOddsSelectionLine": "home"})]}
    old = {"slug": "fl1-ang-tro-2026-09-19", "title": "Angers SCO vs. ES Troyes AC", "markets": []}
    corners = {"slug": f"fl1-lyo-asm-{day}-total-corners", "title": "x", "markets": []}
    more = {"slug": f"fl1-lyo-asm-{day}-more-markets", "markets": [
        mkt(question=f"{H} vs. {A}: Both Teams to Score", sportsMarketType="both_teams_to_score",
            gameStartTime=start)]}
    sess = _Sess([[main, old, corners]], {more["slug"]: more})
    g = GammaClient(session=sess)
    evs = g.list_upcoming_main_events(102070, days=3, series_id="10195", page_size=50)
    assert [e["slug"] for e in evs] == [main["slug"]]
    p = sess.params[0]
    assert p["tag_id"] == 102070 and p["closed"] == "false" and "end_date_min" in p and p["offset"] == 0
    m = g.load_match(evs[0])
    assert m.home == "Lyon" and m.away == "Monaco" and m.league == "F1"
    assert {o.kind for o in m.outcomes} == {"1x2", "btts"} and len(m.outcomes) == 4
    assert m.kickoff.hour == 19


def test_spread_outcome_order_is_verified():
    """审计 P1-8：让球市场核对 outcomes 的队名，不再假定 outcomes[0] 就是问题里点名的那队。"""
    base = dict(question=f"Spread: {H} (-1.5)", sportsMarketType="spreads", line=-1.5,
                slug="fl1-lyo-asm-2026-11-29-spread-home-1pt5")
    ok = classify_market(mkt(**base, outcomes=json.dumps([H, A])), H, A, "k")
    assert [(o.token_id, o.selection.get("negate", False)) for o in ok] == [("111", False), ("222", True)]
    skipped, warnings = {}, {}
    rev = classify_market(mkt(**base, outcomes=json.dumps([A, H])), H, A, "k", skipped=skipped, warnings=warnings)
    by_tok = {o.token_id: o for o in rev}
    # outcomes[1]（token 222）才是"里昂 −1.5"：两个份额的含义交换
    assert by_tok["222"].selection == {"side": "home", "line": -1.5} and by_tok["222"].label_zh == "让球·主队 -1.5"
    assert by_tok["111"].selection == {"side": "home", "line": -1.5, "negate": True}
    assert warnings == {"spread_swapped": 1} and skipped == {}
    P = score_matrix(1.6, 1.0, -0.05)
    assert abs(MarketPricer(P).spread_cover("home", -1.5) - float(P[win_mask(11, "spread", **by_tok["222"].selection)].sum())) < 1e-12
    # 两个名字都认不出：丢弃并计数
    bad = classify_market(mkt(**base, outcomes=json.dumps(["Team X", "Team Y"])), H, A, "k", skipped=skipped)
    assert bad == [] and skipped["spread_unknown_outcome"] == 1
    # Yes/No 形式：Yes = 点名的那队赢盘
    yn = classify_market(mkt(**base, outcomes=json.dumps(["No", "Yes"])), H, A, "k")
    assert {o.token_id: o.selection.get("negate", False) for o in yn} == {"222": False, "111": True}


def test_integer_line_markets_are_skipped():
    skipped, warnings = {}, {}
    tot = mkt(question=f"{H} vs. {A}: O/U 2", sportsMarketType="totals", line=2.0,
              outcomes=json.dumps(["Over", "Under"]))
    quarter = mkt(question=f"{H} vs. {A}: {A} O/U 1.25", sportsMarketType="soccer_team_totals", line=1.25,
                  outcomes=json.dumps(["Over", "Under"]), slug="fl1-lyo-asm-2026-11-29-team-total-away-1pt25")
    spr = mkt(question=f"Spread: {H} (-1)", sportsMarketType="spreads", line=-1.0, outcomes=json.dumps([H, A]),
              slug="fl1-lyo-asm-2026-11-29-spread-home-1pt0")
    half = mkt(question=f"{H} vs. {A}: O/U 2.5", sportsMarketType="totals", line=2.5,
               outcomes=json.dumps(["Over", "Under"]))
    ht = mkt(question=f"{H} vs. {A}: 1H O/U 0.5", sportsMarketType="first_half_totals", line=0.5)
    for m in (tot, quarter, spr, ht):
        assert classify_market(m, H, A, "k", skipped=skipped, warnings=warnings) == []
    assert len(classify_market(half, H, A, "k", skipped=skipped, warnings=warnings)) == 2
    assert skipped == {"non_half_line": 3, "type:first_half_totals": 1} and warnings == {}
    # feeSchedule 缺失：照旧按 0.05，但记告警；feesEnabled=False 时按 0 且不告警
    nofee = classify_market(mkt(**{**half, "feeSchedule": None}), H, A, "k", warnings=warnings)
    assert nofee[0].fee_rate == 0.05 and warnings == {"fee_default": 1}
    free = classify_market(mkt(**{**half, "feeSchedule": None, "feesEnabled": False}), H, A, "k", warnings=warnings)
    assert free[0].fee_rate == 0.0 and warnings == {"fee_default": 1}
