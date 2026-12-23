"""模拟账本：撤单后的占用、开赛价补读；模型调用的总时限；球队名里的年份。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from calcio_edge.data.teams import TeamMapper
from calcio_edge.live import paper
from calcio_edge.news import llm_client

FAM = "挑剔规则v2+新闻"
T0, KO = pd.Timestamp("2026-12-12 17:00"), pd.Timestamp("2026-12-12 19:45")


def _row(k, **kw):
    r = {"编号": f"c{k}", "记录时间": str(T0), "规则": FAM, "联赛": "serie_a", "主队": "Como", "客队": "Bologna", "开球": str(KO),
         "盘口": "Como 胜", "方向": "YES", "token": f"t{k}", "condition_id": f"cid{k}", "盘口类型": "home_win", "动作": "挂单",
         "单价": 0.50, "份数": 20.0, "金额": 10.0, "买一": 0.49, "状态": "待开赛"}
    return {**r, **kw}


def _ledger(tmp_path, rows):
    p = tmp_path / "led.csv"
    paper.save(pd.DataFrame(rows).reindex(columns=paper.COLS), p)
    return p


def test_cancelled_order_releases_only_what_was_not_filled(tmp_path):
    p = _ledger(tmp_path, [_row(k) for k in range(4)])
    ts = int((T0 + pd.Timedelta(minutes=10)).tz_localize("UTC").timestamp())
    trades = {"cid0": [], "cid1": [[ts, "t1", 0.48, 5.0, "SELL"]], "cid2": [[ts + 7200, "t2", 0.48, 50.0, "SELL"]]}

    def fetch(cid):
        if cid == "cid3":
            raise ConnectionError
        return trades[cid]
    now = T0 + pd.Timedelta(minutes=30)
    assert paper.mark_cancelled(p, [(f"c{k}", FAM) for k in range(4)], now, trades_fn=fetch) == 4
    led = paper.load(p)
    assert led["成交比例"].iloc[:3].tolist() == [0.0, 0.25, 0.0] and np.isnan(led["成交比例"].iloc[3])
    committed, held, total = paper.open_exposure(led, FAM)
    assert total == pytest.approx(2.5 + 10.0) and committed == {("Como", "Bologna"): pytest.approx(12.5)}
    assert held == {"cid1", "t1", "cid3", "t3"}            # 没成交的两个盘口可以重新挂


def _pm(tok):
    return {"closed": True, "clobTokenIds": f'["{tok}","no"]', "outcomePrices": '["1","0"]', "conditionId": "cid0",
            "umaResolutionStatus": "resolved"}


def test_missing_opening_price_is_read_again_later(tmp_path):
    p = _ledger(tmp_path, [_row(0, 动作="吃单", 卖一=0.50)])
    ko = int(KO.tz_localize("UTC").timestamp())
    prices = {"up": False}

    def points(tok, a, b):
        return [(ko - 600, 0.55)] if prices["up"] else None
    kw = dict(get=lambda url, params: [_pm(params["clob_token_ids"])], trades_fn=lambda c: [], prices_fn=points, log=None)
    led = paper.settle(p, now=KO + pd.Timedelta(hours=3), **kw)
    assert led["状态"].iloc[0] == "已结算" and np.isnan(led["开赛价"].iloc[0])
    pnl = led["盈亏"].iloc[0]
    prices["up"] = True
    led = paper.settle(p, now=KO + pd.Timedelta(days=1), **kw)
    assert led["开赛价"].iloc[0] == 0.55 and led["收盘线价值"].iloc[0] == pytest.approx(0.05) and led["盈亏"].iloc[0] == pnl
    p2 = _ledger(tmp_path, [_row(0, 动作="吃单", 卖一=0.50, 状态="已结算")])
    assert np.isnan(paper.settle(p2, now=KO + pd.Timedelta(days=30), **kw)["开赛价"].iloc[0])      # 太久以前的不再读


@pytest.mark.parametrize("status", [{"resolutionStatus": "resolved"}, {"umaResolutionStatus": "resolved"}])
def test_called_off_match_pays_half(tmp_path, status):
    """Polymarket 把取消的比赛按 50-50 结算；它的新接口（V2）把结算状态写在 resolutionStatus 里。"""
    p = _ledger(tmp_path, [_row(0, 动作="吃单", 卖一=0.40, 单价=0.42), _row(1, 单价=0.55)])
    mk = {"closed": True, "outcomePrices": '["0.5","0.5"]', "conditionId": "c", "events": [], **status}

    def get(url, params):
        return [{**mk, "clobTokenIds": f'["{params["clob_token_ids"]}","no"]'}]
    kw = dict(trades_fn=lambda c: [], prices_fn=lambda *a: None, log=None)
    led = paper.settle(p, now=KO + pd.Timedelta(days=2), get=lambda u, q: [{**get(u, q)[0], "closed": False}], **kw)
    assert led["状态"].tolist() == ["待结算", "待结算"]                    # 改期、还没结算：继续等
    waits = {name: "proposed" for name in status}
    led = paper.settle(p, now=KO + pd.Timedelta(days=3), get=lambda u, q: [{**get(u, q)[0], **waits}], **kw)
    assert led["状态"].tolist() == ["待结算", "待结算"]                    # 停止交易、还没正式结算：0.5 只是价格
    led = paper.settle(p, now=KO + pd.Timedelta(days=9), get=get, **kw)
    assert led["状态"].tolist() == ["已结算", "未成交"] and led["结果"].tolist() == [0.5, 0.5]
    assert led["盈亏"].tolist() == pytest.approx([20.0 * (0.5 - 0.42), 0.0])
    assert paper.open_exposure(led, FAM)[2] == 0


def test_primary_model_deadline_covers_every_attempt(monkeypatch):
    clock, waits = {"t": 1000.0}, []
    monkeypatch.setattr(llm_client.time, "time", lambda: clock["t"])
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    def transport(url, headers, payload, timeout):
        waits.append(timeout)
        clock["t"] += min(timeout, 590.0)
        raise TimeoutError
    r = llm_client.LLMRouter.__new__(llm_client.LLMRouter)
    try:
        r = llm_client.LLMRouter(transport=transport)
    except TypeError:
        pytest.skip("LLMRouter 的构造参数变了")
    if not r.providers:
        r.providers = [llm_client.Provider(name="p", base_url="http://x", model="m", api_key_env="")]
    r._throttle = lambda p: None
    assert r.call_json_primary([{"role": "user", "content": "x"}], lambda s: None, "k-deadline") == (None, None)
    assert waits[0] == 600.0 and waits[1] == pytest.approx(5.0) and clock["t"] <= 1601.0


def test_founding_year_is_ignored_in_team_names():
    m = TeamMapper(["Carrarese", "Venezia", "Pisa", "Inter"])
    assert [m.map(x) for x in ("Carrarese Calcio 1908", "Venezia FC", "Pisa Sporting Club 1909", "FC Internazionale Milano")][:2] \
        == ["Carrarese", "Venezia"]
    assert m.map("Inter Milan") == "Inter"
