"""F19：下单路径的闸门。全部用假 session、哨兵客户端，不联网、没有私钥，绝不会真的下单。"""
import builtins
import importlib.util
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

import blpoly.polymarket.trader as T

ROOT = Path(__file__).resolve().parents[1]


class Sentinel(RuntimeError):
    pass


@pytest.fixture
def sentinel(monkeypatch, tmp_path):
    def fake_build(self):
        raise Sentinel("走到了「创建交易客户端」这一步（哨兵，不会真的创建）")

    monkeypatch.setattr(T.Trader, "_build_client", fake_build)
    monkeypatch.setattr(builtins, "input", lambda *_a, **_k: "yes")
    return tmp_path / "orders.jsonl"


@pytest.mark.parametrize("geo,passes", [({"blocked": False, "country": "DE"}, True), ({"blocked": True, "country": "XX"}, False),
                                        ({}, False), ({"error": "rate limited"}, False), ({"blocked": "true"}, False)])
def test_geoblock_only_explicit_false_passes(monkeypatch, sentinel, geo, passes):
    """审核复现 F19-①：以前 {} 和 {"error": …} 会放行。"""
    monkeypatch.setattr(T, "check_geoblock", lambda *_a, **_k: geo)
    tr = T.Trader(dry_run=False, confirm=True, log_path=sentinel)
    if passes:
        with pytest.raises(Sentinel):
            tr.place(T.OrderRequest("tok", 0.40, 10))
    else:
        with pytest.raises(RuntimeError, match="地区检查没有明确放行"):
            tr.place(T.OrderRequest("tok", 0.40, 10))


def test_dry_run_never_checks_geo_or_builds_client(monkeypatch, sentinel):
    monkeypatch.setattr(T, "check_geoblock", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("dry-run 不该查地区")))
    res = T.Trader(dry_run=True, log_path=sentinel).place(T.OrderRequest("tok", 0.413, 10))
    assert res["status"] == "dry_run" and res["price"] == 0.41 and sentinel.exists()


def _load_place_orders():
    spec = importlib.util.spec_from_file_location("place_orders", ROOT / "scripts" / "place_orders.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["place_orders"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeTrader:
    made = []

    def __init__(self, dry_run=True, confirm=True, log_path=None):
        self.dry_run, self.placed = dry_run, []
        FakeTrader.made.append(self)

    def place(self, o):
        self.placed.append(o)
        return {"status": "dry_run" if self.dry_run else "submitted"}


def _recs(tmp_path, kickoff, limit=0.42, age_min=0.0):
    p = tmp_path / "20261218_0130_recommendations.csv"
    pd.DataFrame([{"league": "BL1", "home": "A", "away": "B", "kickoff_utc": str(kickoff), "market": "A 进球 小 1.5", "token_id": "tok1",
                   "q_model": 0.5, "ev": 0.1, "stake_usd": 10.0, "limit_price": limit, "shares": 23.4, "tick": 0.001,
                   "min_size": 5.0, "neg_risk": True}]).to_csv(p, index=False)
    t = time.time() - age_min * 60
    os.utime(p, (t, t))
    return p


def _run(monkeypatch, tmp_path, csv, live, cfg_text, ask=0.40):
    mod = _load_place_orders()
    FakeTrader.made = []
    monkeypatch.setattr(mod, "Trader", FakeTrader)
    import blpoly.polymarket.clob as clob

    class Book:
        best_ask = ask

    monkeypatch.setattr(clob.ClobPublic, "book", lambda self, token_id: Book())
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(cfg_text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["place_orders.py", str(csv), "--config", str(cfg), *(["--live"] if live else [])])
    mod.main()
    return FakeTrader.made[0]


FUTURE = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5)


def test_live_needs_config_dry_run_false(monkeypatch, tmp_path, capsys):
    csv = _recs(tmp_path, FUTURE)
    tr = _run(monkeypatch, tmp_path, csv, live=True, cfg_text="leagues: [BL1]\n")          # 配置没写：默认 dry_run=true
    assert tr.dry_run and len(tr.placed) == 1 and "仍按 dry-run 运行" in capsys.readouterr().out
    tr = _run(monkeypatch, tmp_path, csv, live=False, cfg_text="polymarket: {dry_run: false}\n")   # 没有 --live
    assert tr.dry_run
    tr = _run(monkeypatch, tmp_path, csv, live=True, cfg_text="polymarket: {dry_run: false}\n")
    assert not tr.dry_run and len(tr.placed) == 1
    o = tr.placed[0]
    assert (o.tick_size, o.neg_risk, o.price, o.size) == (0.001, True, 0.42, 23.4)               # tick / neg_risk 从建议文件传进来


@pytest.mark.parametrize("kw,why", [({"age_min": 45}, "分钟前生成的"), ({"kickoff": "past"}, "已经开球"), ({"ask": 0.45}, "高于限价")])
def test_live_checks_skip_stale_or_moved(monkeypatch, tmp_path, capsys, kw, why):
    ko = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=5) if kw.get("kickoff") == "past" else FUTURE
    csv = _recs(tmp_path, ko, age_min=kw.get("age_min", 0.0))
    tr = _run(monkeypatch, tmp_path, csv, live=True, cfg_text="polymarket: {dry_run: false}\n", ask=kw.get("ask", 0.40))
    assert tr.placed == [] and why in capsys.readouterr().out


def test_dry_run_skips_live_checks(monkeypatch, tmp_path):
    csv = _recs(tmp_path, FUTURE, age_min=120)                         # 旧文件：dry-run 照样记录（不联网、不检查）
    tr = _run(monkeypatch, tmp_path, csv, live=False, cfg_text="leagues: [BL1]\n")
    assert tr.dry_run and len(tr.placed) == 1
