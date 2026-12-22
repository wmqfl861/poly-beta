"""F20：Polymarket Gamma 的题目格式、手续费字段、比赛发现（假 session，不联网）。"""
import json

import pandas as pd
import pytest

from blpoly.polymarket.gamma import GammaClient, _fee, parse_market

H, A = "TSG 1899 Hoffenheim", "FC Bayern München"


def mk(q, smt, outcomes, line=None, git="", **extra):
    m = {"id": "1", "question": q, "sportsMarketType": smt, "line": line, "groupItemTitle": git, "outcomes": json.dumps(outcomes),
         "clobTokenIds": json.dumps(["a", "b"]), "feeSchedule": {"rate": 0.05, "exponent": 1, "takerOnly": True, "rebateRate": 0.15},
         "feesEnabled": True}
    m.update(extra)
    return m


# 线上真实市场的 9 种写法（审核时核对过，全部正确；这里防止以后改坏）
CASES = [
    (mk(f"{H} vs. {A}: {H} O/U 1.5", "soccer_team_totals", ["Over", "Under"]), ("team_over", 1.5, "home", False), ("team_over", 1.5, "home", True)),
    (mk(f"{H} vs. {A}: {A} O/U 2.5", "soccer_team_totals", ["Under", "Over"]), ("team_under", 2.5, "away", False), ("team_under", 2.5, "away", True)),
    (mk(f"{H} vs. {A}: Both Teams to Score", "both_teams_to_score", ["No", "Yes"]), ("btts_yes", None, None, True), ("btts_yes", None, None, False)),
    (mk(f"Spread: {A} (-1.5)", "spreads", [A, H], -1.5), ("spread", -1.5, "away", False), ("spread", -1.5, "away", True)),
    (mk(f"Spread: {A} (-1.5)", "spreads", [H, A], -1.5), ("spread", -1.5, "away", True), ("spread", -1.5, "away", False)),
    (mk(f"Spread: {H} (+2.5)", "spreads", [H, A], 2.5), ("spread", 2.5, "home", False), ("spread", 2.5, "home", True)),
    (mk(f"{H} vs. {A}: O/U 3.5", "totals", ["Over", "Under"], 3.5), ("total_over", 3.5, None, False), ("total_over", 3.5, None, True)),
    (mk(f"Will {A} win on 2026-12-13?", "moneyline", ["Yes", "No"], git=A), ("away_win", None, None, False), ("away_win", None, None, True)),
    (mk(f"Will {H} vs. {A} end in a draw?", "moneyline", ["Yes", "No"], git=f"Draw ({H} vs. {A})"), ("draw", None, None, False), ("draw", None, None, True)),
]


@pytest.mark.parametrize("market,first,second", CASES, ids=[c[0]["question"][:40] for c in CASES])
def test_real_question_formats(market, first, second):
    t = parse_market(market, H, A)
    assert [(x.spec.kind, x.spec.line, x.spec.team, x.spec.negate) for x in t] == [first, second]
    assert [x.token_id for x in t] == ["a", "b"] and t[0].is_first_outcome and not t[1].is_first_outcome


@pytest.mark.parametrize("fs,enabled,expect", [
    ({"rate": 0.05, "exponent": 1}, True, (0.05, 1.0, True)),      # 线上市场的 feeSchedule
    (None, True, (0.05, 1.0, True)),                                # 没有 feeSchedule：按体育类默认
    ({"rate": 500, "exponent": 2}, True, (0.05, 2.0, True)),        # 以基点给出
    ({"rate": 0.05, "exponent": 1}, False, (0.05, 1.0, False)),     # feesEnabled=false
])
def test_fee_fields(fs, enabled, expect):
    m = {"feesEnabled": enabled}
    if fs is not None:
        m["feeSchedule"] = fs
    assert _fee(m) == expect


def test_unknown_market_is_skipped():
    assert parse_market(mk(f"{H} vs. {A}: First Half O/U 0.5", "first_half_totals", ["Over", "Under"], 0.5), H, A) == []
    assert parse_market(mk("Will someone win?", "moneyline", ["Yes", "No"], git="Somebody Else"), H, A) == []


class FakeResp:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeGammaSession:
    """按路径返回假的 /sports、/events、/events/slug/… 结果，记下每次请求。"""

    def __init__(self, events, companions):
        self.events, self.companions, self.calls = events, companions, []

    def get(self, url, params=None, timeout=None):
        path = url.split("gamma-api.polymarket.com", 1)[-1]
        self.calls.append((path, dict(params or {})))
        if path == "/sports":
            return FakeResp(200, [{"sport": "bun", "tags": "1,1494,100"}, {"sport": "epl", "tags": "1,100,82"}])
        if path == "/events":
            assert params["tag_id"] == "1494" and params["closed"] == "false"
            return FakeResp(200, self.events if params.get("offset", 0) == 0 else [])
        if path.startswith("/events/slug/"):
            slug = path.rsplit("/", 1)[-1]
            return FakeResp(200, self.companions[slug]) if slug in self.companions else FakeResp(404, None)
        return FakeResp(404, None)


def _event(slug, home, away, markets):
    return {"slug": slug, "title": f"{home} vs. {away}", "teams": [{"name": home, "ordering": "home"}, {"name": away, "ordering": "away"}],
            "markets": markets, "gameId": "g1"}


def test_discover_games_slug_window_and_companions():
    now = pd.Timestamp("2026-12-11T00:00:00Z")
    ml = mk(f"Will {H} win on 2026-12-13?", "moneyline", ["Yes", "No"], git=H, gameStartTime="2026-12-13 16:30:00+00")
    ml["id"] = "m1"
    tt = mk(f"{H} vs. {A}: {H} O/U 1.5", "soccer_team_totals", ["Over", "Under"])
    tt["id"], tt["clobTokenIds"] = "m2", json.dumps(["c", "d"])
    events = [_event("bun-hof-bay-2026-12-13", H, A, [ml]),
              _event("bun-hof-bay-2026-12-13-more-markets", H, A, [tt]),     # 伴随事件：不单独算一场
              _event("bun-sge-bvb-2027-01-20", "Eintracht Frankfurt", "Borussia Dortmund", [ml]),   # 超出 8 天
              _event("bun-2026-27-winner", "x", "y", [])]                     # 不是比赛
    s = FakeGammaSession(events, {"bun-hof-bay-2026-12-13-more-markets": events[1]})
    games = GammaClient(session=s).discover_games("BL1", horizon_days=8, now=now)
    assert [g.slug for g in games] == ["bun-hof-bay-2026-12-13"]
    g = games[0]
    assert (g.home, g.away, g.game_id) == (H, A, "g1") and g.kickoff == pd.Timestamp("2026-12-13 16:30", tz="UTC")
    assert sorted(t.token_id for t in g.tokens) == ["a", "b", "c", "d"]          # 主事件 + 伴随事件的市场
