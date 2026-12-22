"""研究数据导出：离线（假事件、假价格历史），检查压缩包内容和续传缓存。"""
import json
import zipfile

import pandas as pd

from engpoly.data import polymarket as pm_api
from engpoly.demo import _fake_event
from engpoly.model.markets import summary
from engpoly.model.score_matrix import dc_matrix
from engpoly.research import export as ex
from tests.test_v11_scan import AWAY, HOME, _ctx


def test_export_research_offline(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    monkeypatch.setenv("ODDS_API_KEY", "SECRET-XYZ")
    ko = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10)
    events, _ = _fake_event(HOME, AWAY, ko.strftime("%Y-%m-%d %H:%M:%S+00"), summary(dc_matrix(1.5, 1.1, -0.05, 15)))
    for e in events:
        e["slug"] = e["slug"].replace("epl-", "elc-")
        for m in e["markets"]:
            m["closed"] = True
            m["outcomePrices"] = json.dumps(["1", "0"])
    monkeypatch.setattr(pm_api, "list_closed_events_recent", lambda tag, since, **kw: events)
    calls = []

    def fake_hist(tok, **kw):
        calls.append(tok)
        t = pd.date_range(ko - pd.Timedelta(days=2), ko, freq="h")
        return pd.DataFrame({"time": t, "price": 0.5})

    monkeypatch.setattr(pm_api, "price_history", fake_hist)

    def fake_download(code, season, data_dir, current=False):
        p = tmp_path / f"{code}_{season}.csv"
        p.write_text("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE1,01/12/2026,A,B,1,0\n")
        return p

    monkeypatch.setattr(ex, "download_season", fake_download)
    from engpoly.utils import http

    monkeypatch.setattr(http, "get_json", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline")))
    z = ex.export_research(ctx, since="2020-01-01", out_root=tmp_path / "out")
    names = zipfile.ZipFile(z).namelist()
    assert {"manifest.json", "polymarket_markets.csv", "polymarket_prices.csv.gz",
            "polymarket_rewards.json"} <= set(names)
    assert any(n.startswith("football_data_uk/E1_") for n in names)
    zf = zipfile.ZipFile(z)
    mk = pd.read_csv(zf.open("polymarket_markets.csv"))
    # 3 个胜平负“是”+ 5 条大小球“大”+ 4 个让球市场各一个 + 3 条单队大小“大”+ 双进“是”
    assert len(mk) == 16 and set(mk["family"]) == {"moneyline", "totals", "spreads", "team_totals",
                                                  "both_teams_to_score"}
    assert (mk["resolved_price"].dropna() == 1.0).all()
    prices = pd.read_csv(zf.open("polymarket_prices.csv.gz"), compression="gzip")
    assert prices["token_id"].nunique() == 16
    blob = b"".join(zf.read(n) for n in names)
    assert b"SECRET-XYZ" not in blob
    # 续传：第二次运行全部命中缓存，不再请求价格历史
    n = len(calls)
    ex.export_research(ctx, since="2020-01-01", out_root=tmp_path / "out")
    assert len(calls) == n
