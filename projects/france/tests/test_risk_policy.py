"""审计 P2-2 / P2-3 / P2-4：tier、risk.markets_allow（影子记账）、risk.max_edge、risk.flag_policy（默认都不生效）。"""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ligue_poly import runner
from ligue_poly.betting.staking import (Candidate, RiskConfig, evaluate_candidate, market_allowed, parse_flag_policy,
                                        parse_markets_allow, size_match_bets, tier_of, win_mask)
from ligue_poly.config import load_config
from ligue_poly.model.markets import score_matrix
from ligue_poly.pipeline import Prediction, price_outcomes, risk_from_cfg
from ligue_poly.polymarket.gamma import PMMatch, PMOutcome
from ligue_poly.research import ledger

from test_scan_flow import CheapClob, FakeGamma, NoEspn, _history

WHITELIST = ["total:2.5", "btts"]


def test_tier_and_whitelist_parsing():
    assert tier_of("total", {"line": 2.5}) == "A" and tier_of("btts", {"answer": "no"}) == "A"
    assert tier_of("total", {"line": 3.5}) == "B" and tier_of("1x2", {"result": "draw"}) == "B"
    assert tier_of("team_total", {"line": 1.5}) == "C" and tier_of("spread", {"line": -1.5}) == "C"
    allow = parse_markets_allow(WHITELIST)
    assert allow == (("total", 2.5), ("btts", None))
    assert market_allowed("total", {"direction": "under", "line": 2.5}, allow)
    assert market_allowed("btts", {"answer": "no"}, allow)
    assert not market_allowed("total", {"direction": "over", "line": 3.5}, allow)
    assert not market_allowed("team_total", {"side": "home", "line": 2.5}, allow)
    assert market_allowed("1x2", {"result": "home"}, None)  # null = 不限制
    assert parse_markets_allow([{"total": 2.5}, "spread:1.5", "corners", "total:x"]) == (("total", 2.5), ("spread", 1.5))
    assert market_allowed("spread", {"side": "home", "line": -1.5, "negate": True}, (("spread", 1.5),))
    assert parse_flag_policy("Skip") == "skip" and parse_flag_policy("skipp") == "none"
    assert parse_flag_policy({"F1": "skip", "F2": "half"}) == {"F1": "skip", "F2": "half"}


def test_flag_policy_default_is_none():
    cfg = load_config(None)
    r = risk_from_cfg(cfg)
    assert r.markets_allow is None and r.max_edge is None and r.flag_policy == "none"
    assert cfg["risk"]["flag_policy"] == "none"
    cfg["risk"].update(markets_allow=WHITELIST, max_edge=0.08, flag_policy={"F1": "skip", "F2": "half"})
    r = risk_from_cfg(cfg)
    assert r.markets_allow == (("total", 2.5), ("btts", None)) and r.max_edge == 0.08
    assert r.flag_policy == {"F1": "skip", "F2": "half"} and r.min_prob == 0.35


# ---------------------------------------------------------------- 固定输入：price_outcomes
def _fixed_match():
    P = score_matrix(1.55, 1.05, -0.05)
    pred = Prediction("F1", "Lyon", "Monaco", datetime(2026, 12, 20, 20, tzinfo=timezone.utc), 1.5, 1.0, 1.55, 1.05,
                      1.55, 1.05, -0.05, P)
    specs = [("1x2", {"result": "home"}), ("1x2", {"result": "home", "negate": True}), ("1x2", {"result": "draw"}),
             ("total", {"direction": "over", "line": 2.5}), ("total", {"direction": "under", "line": 2.5}),
             ("total", {"direction": "over", "line": 3.5}), ("btts", {"answer": "yes"}), ("btts", {"answer": "no"}),
             ("team_total", {"side": "home", "direction": "over", "line": 1.5}),
             ("spread", {"side": "home", "line": -1.5}), ("spread", {"side": "home", "line": -1.5, "negate": True})]
    outs = [PMOutcome(pred.match_key, f"m{k}", "q", kind, sel, "o", f"{kind}{k}", f"t{k}") for k, (kind, sel) in
            enumerate(specs)]
    pm = PMMatch("F1", "s", "t", "Lyon", "Monaco", "Lyon", "Monaco", pred.kickoff, outs)
    books = {}
    for k, (kind, sel) in enumerate(specs):
        p = float(P[win_mask(11, kind, **sel)].sum())
        ask = round(max(0.05, min(0.95, p - 0.06 + 0.012 * (k % 3))), 2)  # 多数份额有 3–6pp 的优势
        books[f"t{k}"] = {"best_bid": ask - 0.01, "best_ask": ask, "asks": [(ask, 60.0), (ask + 0.01, 400.0)],
                          "tick_size": 0.01, "min_order_size": 5.0}
    return pred, pm, books


def _snapshot(cands):
    return [(c.token_id, c.accepted, round(c.stake, 6), round(c.a_eff, 6), round(c.ev, 6), c.reason) for c in cands]


def test_default_config_signal_list_unchanged():
    """默认配置：price_outcomes 与"evaluate_candidate + size_match_bets"（加策略开关之前的函数体）逐项相同。"""
    pred, pm, books = _fixed_match()
    risk = risk_from_cfg(load_config(None))
    new = price_outcomes(pred, pm, books, risk)
    old = []
    for o in pm.outcomes:
        b = books[o.token_id]
        c = Candidate(pred.match_key, o.label_zh, o.token_id, win_mask(11, o.kind, **o.selection),
                      float(pred.matrix[win_mask(11, o.kind, **o.selection)].sum()), b["best_bid"], b["best_ask"],
                      asks=b["asks"], kind=o.kind, selection=dict(o.selection))
        old.append(evaluate_candidate(c, risk))
    old = size_match_bets(pred.matrix, old, risk)
    assert _snapshot(new) == _snapshot(old)
    assert sum(c.accepted for c in new) >= 3 and not any(c.shadow for c in new)


def test_markets_allow_filters_but_keeps_shadow():
    pred, pm, books = _fixed_match()
    base = price_outcomes(pred, pm, books, risk_from_cfg(load_config(None)))
    cfg = load_config(None)
    cfg["risk"]["markets_allow"] = WHITELIST
    got = price_outcomes(pred, pm, books, risk_from_cfg(cfg))
    by_b, by_g = {c.token_id: c for c in base}, {c.token_id: c for c in got}
    regained = 0
    for t, c in by_g.items():
        b = by_b[t]
        assert (c.p_model, c.best_ask) == (b.p_model, b.best_ask)  # 概率与价格都不变
        if market_allowed(c.kind, c.selection, (("total", 2.5), ("btts", None))):
            assert not c.shadow
            if b.accepted:
                assert c.accepted
            elif c.accepted:  # 默认配置下被同场的非白名单注挤掉了凯利份额；白名单后按自己的组合定额
                assert b.reason.startswith(("组合凯利分配为 0", "份数"))  # 分到 0 或分到的太少（低于最小下单量）
                regained += 1
        elif b.accepted:
            # 默认配置下会推荐的非白名单份额 → 不推荐、影子、原因写明；假想金额 = 默认配置给它的金额
            assert not c.accepted and c.stake == 0 and c.reason == "盘口不在白名单" and c.shadow
            assert c.shadow_stake == pytest.approx(b.stake)
        else:
            assert not c.shadow
    assert any(c.shadow for c in got) and any(c.accepted for c in got) and regained >= 1


def test_max_edge_rejects_with_reason():
    pred, pm, books = _fixed_match()
    cfg = load_config(None)
    cfg["risk"]["max_edge"] = 0.045
    got = price_outcomes(pred, pm, books, risk_from_cfg(cfg))
    base = {c.token_id: c for c in price_outcomes(pred, pm, books, risk_from_cfg(load_config(None)))}
    held = [c for c in got if "超过上限" in c.reason]
    assert held and all(not c.accepted and c.edge > 0.045 for c in held)
    # 影子 = 默认配置下真的会下的那些（分到金额、够最小下单量）
    assert all(c.shadow == (base[c.token_id].accepted and base[c.token_id].stake > 0) for c in held)
    assert any(c.shadow for c in held)
    assert all(c.edge <= 0.045 + 1e-9 for c in got if c.accepted)


def test_flag_policy_skip_and_half():
    pred, pm, books = _fixed_match()
    ref = score_matrix(1.20, 1.30, -0.05)  # 博彩参考与模型差很多 → 胜平负份额被标 flag
    pred.ref_matrix = ref
    base = price_outcomes(pred, pm, books, risk_from_cfg(load_config(None)))
    flagged = [c.token_id for c in base if c.flag and c.accepted]
    assert flagged  # 默认 none：flag 只标注，照常推荐
    cfg = load_config(None)
    cfg["risk"]["flag_policy"] = {"F1": "skip"}
    skip = {c.token_id: c for c in price_outcomes(pred, pm, books, risk_from_cfg(cfg))}
    assert all(not skip[t].accepted and "flag_policy=skip" in skip[t].reason for t in flagged)
    cfg["risk"]["flag_policy"] = "half"
    half = {c.token_id: c for c in price_outcomes(pred, pm, books, risk_from_cfg(cfg))}
    bb = {c.token_id: c for c in base}
    assert any(half[t].accepted and half[t].stake == pytest.approx(bb[t].stake / 2) for t in flagged)
    cfg["risk"]["flag_policy"] = {"F2": "skip"}  # 只对法乙：法甲这场不受影响
    assert _snapshot(price_outcomes(pred, pm, books, risk_from_cfg(cfg))) == _snapshot(base)


# ---------------------------------------------------------------- 扫描 + 账本：推荐 vs 影子
def _scan(tmp_path, monkeypatch, **risk):
    cfg = load_config(None)
    cfg["model"]["residual"]["required"] = False  # 测试里没有训练好的修正层，只用统计核心
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["risk"].update(risk)
    monkeypatch.setattr(runner, "Espn", NoEspn)
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", CheapClob)
    return cfg, runner.run_scan(cfg, days=4, offline_history=True)


def test_scan_whitelist_shadow_report_and_ledger_split(tmp_path, monkeypatch):
    cfg0, base = _scan(tmp_path / "a", monkeypatch)
    cfg, res = _scan(tmp_path / "b", monkeypatch, markets_allow=WHITELIST)
    assert base["shadow_list"] == [] and base["risk_policy"]["markets_allow"] is None
    allowed = {"总进球·大 2.5", "总进球·小 2.5", "双方进球·是", "双方进球·否"}
    assert res["signal_list"] and {s["bet"] for s in res["signal_list"]} <= allowed
    assert all(s["tier"] == "A" for s in res["signal_list"])
    keep = [s for s in base["signal_list"] if s["bet"] in allowed]
    pick = lambda s: (s["bet"], s["p_model"], s["price"], s["ev"])  # noqa: E731
    assert set(map(pick, keep)) <= set(map(pick, res["signal_list"]))  # 白名单内的信号照旧（概率、价格、EV 不变）
    sh = res["shadow_list"]
    assert {s["bet"] for s in sh} == {s["bet"] for s in base["signal_list"]} - allowed
    assert all(s["reason"] == "盘口不在白名单" and s["shadow_stake"] > 0 and s["tier"] in "BC" for s in sh)
    assert res["risk_policy"]["markets_allow"] == ["total:2.5", "btts"] and res["risk_policy"]["shadow"] == len(sh)
    assert not res["risk_policy"]["bookmaker_influenced"]
    html = open(res["report"], encoding="utf-8").read()
    assert "影子记录（不推荐）" in html and "盘口不在白名单" in html and "本次信号受博彩参考影响" not in html
    conn = runner.Engine(cfg).store.conn
    rows = pd.read_sql("select market, accepted, shadow, shadow_stake, tier, reason from signals", conn)
    assert set(rows.loc[rows["shadow"] == 1, "reason"]) == {"盘口不在白名单"}
    assert (rows.loc[rows["shadow"] == 1, "accepted"] == 0).all() and rows["tier"].notna().all()
    # 账本：开球后记录 → 推荐组与影子组都有入场行，报表能拆开
    kick = pd.Timestamp(res["signal_list"][0]["kickoff"]).to_pydatetime()
    # 赛果按巴黎日期记；UTC 23 点以后开球时，巴黎已经是第二天
    day = pd.Timestamp(pd.Timestamp(kick).tz_convert("Europe/Paris").date())
    hist = pd.DataFrame({"league": ["F1"], "date": [day], "home": ["Lyon"], "away": ["Monaco"],
                         "hg": [2.0], "ag": [1.0]})
    up = ledger.update(conn, cfg, hist, offline=True, now=kick + timedelta(hours=3))
    assert up["settle"]["settled"] > 0
    led = pd.read_sql("select policy, shadow, stake, reason, tier, won from ledger where policy='last'", conn)
    assert (led["shadow"] == 1).sum() == len(sh) and (led["shadow"] == 0).sum() == len(res["signal_list"])
    assert (led.loc[led["shadow"] == 1, "stake"] > 0).all()  # 影子记的是假想金额
    rep = ledger.report(conn, n_boot=200)
    sp = rep["policies"]["last"]["split"]
    assert sp["recommended"]["bets"] == len(res["signal_list"]) and sp["shadow"]["bets"] == len(sh)
    assert rep["policies"]["last"]["raw"]["total"]["bets"] == len(res["signal_list"])  # 原有视图只含推荐组
    assert set(sp["by_tier"]) >= {"A"} and "盘口不在白名单" in sp["shadow_by_reason"]
    assert "diff_pnl_flat" in sp
    lines = []
    ledger.print_report(rep, out=lines.append)
    assert any("推荐 vs 影子" in x for x in lines)
    assert "split" in ledger.calibrate_summary(rep)["last"]


def test_flag_policy_banner_in_report(tmp_path, monkeypatch):
    cfg, res = _scan(tmp_path, monkeypatch, flag_policy="skip")
    assert res["risk_policy"]["bookmaker_influenced"] and res["risk_policy"]["flag_policy"] == "skip"
    assert "本次信号受博彩参考影响" in open(res["report"], encoding="utf-8").read()
