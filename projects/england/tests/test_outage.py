"""接口读不到和“没有比赛”是两回事：读不到要报错、要能重试，不能记成已完成。"""
from __future__ import annotations

import pandas as pd
import pytest

from engpoly.data import polymarket as pm
from engpoly.research import shadow
from tests.test_shadow import BOOKS, Ctx, _game


def _api(fail):
    def get_json(url, params=None):
        ver, keyset = params.get("version", "v1"), url.endswith("/events/keyset")
        if fail(ver, keyset, params):
            raise ConnectionError("down")
        return {"events": [{"id": ver + str(params.get("after_cursor", ""))}],
                "next_cursor": None if params.get("after_cursor") or not keyset else "p2"} if keyset else [{"id": "legacy-" + ver}]
    return get_json


def test_total_outage_raises(monkeypatch):
    monkeypatch.setattr(pm, "get_json", _api(lambda *a: True))
    with pytest.raises(pm.PolymarketUnavailable):
        pm.list_events(306)


def test_one_working_version_is_enough(monkeypatch):
    monkeypatch.setattr(pm, "get_json", _api(lambda ver, keyset, p: ver == "v2"))
    assert {e["id"] for e in pm.list_events(306)} == {"v1", "v1p2"}


def test_legacy_pages_can_stand_in(monkeypatch):
    monkeypatch.setattr(pm, "get_json", _api(lambda ver, keyset, p: keyset))
    assert {e["id"] for e in pm.list_events(306)} == {"legacy-v1", "legacy-v2"}


def test_every_version_breaking_half_way_raises(monkeypatch):
    monkeypatch.setattr(pm, "get_json", _api(lambda ver, keyset, p: bool(p.get("after_cursor"))))
    with pytest.raises(pm.PolymarketUnavailable):
        pm.list_events(306)


def test_close_without_any_quote_is_not_recorded_as_done(tmp_path, monkeypatch):
    monkeypatch.setattr(shadow, "code_version", lambda: "t")
    ctx, now = Ctx(tmp_path), pd.Timestamp("2026-12-12 14:55", tz="UTC")
    g = _game(now + pd.Timedelta(minutes=5))
    assert shadow.record_close(ctx, "EPL", g, {}, now) == 0 and not shadow.recorded(ctx, "close", g.match_key)
    assert shadow.record_close(ctx, "EPL", g, BOOKS, now) == 2 and shadow.recorded(ctx, "close", g.match_key)
