"""模拟账户：选单、凯利金额与上限、按挂单量成交、结算。"""
import pandas as pd

from blpoly import sim
from blpoly.model.markets import MarketSpec

NOW = pd.Timestamp("2026-12-13 11:00", tz="UTC")


def _cand(token, q, ask, asks, hrs=6.0, kind="team_under", line=1.5, team="home", home="Bochum", pm_type="soccer_team_totals"):
    from blpoly.betting.edge import effective_cost, ev_per_dollar
    cost = effective_cost(ask)
    return {"token_id": token, "pm_type": pm_type, "q_model": q, "q_ref": q - 0.05, "gap_big": False,
            "best_ask": ask, "best_bid": ask - 0.02, "cost": cost, "ev": ev_per_dollar(q, cost), "fee_rate": 0.05, "fee_exp": 1.0,
            "_asks": asks, "spec": MarketSpec(kind, line, team), "league": "BL2", "home": home, "away": "Gegner",
            "home_label": home, "away_label": "Gegner", "kickoff_utc": str(NOW + pd.Timedelta(hours=hrs)),
            "market": f"{home} 进球 小 {line}", "outcome": "Yes"}


def test_trade_sizes_caps_and_depth(tmp_path):
    cfg = sim.SimConfig(bankroll=5000, fx=6.75)
    path = tmp_path / "sim.csv"
    c = pd.DataFrame([
        _cand("a", 0.541, 0.47, [(0.47, 1000.0)]),                          # 凯利 1/4 超过 2%，按单注上限 100 元
        _cand("b", 0.45, 0.40, [(0.40, 20.0), (0.47, 1000.0)]),             # 挂单只有 20 份是 EV ≥ 8% 的：部分成交
        _cand("c", 0.70, 0.60, [(0.60, 1000.0)]),                           # 模型概率超出 35%–65%：不下
        _cand("d", 0.50, 0.40, [(0.40, 1000.0)], hrs=40.0),                 # 离开球 40 小时：不在窗口
    ])
    new = sim.trade(c, NOW, path, cfg)
    got = {r["token_id"]: r for r in new}
    assert set(got) == {"a", "b"}
    assert abs(got["a"]["stake_cny"] - 100.0) < 0.5 and not got["a"]["partial"]
    assert got["b"]["partial"] and got["b"]["shares"] <= 20.0 + 1e-9
    # 同一个结果不重复下
    assert sim.trade(c, NOW, path, cfg) == []
    a = sim.account(sim.load(path), cfg)
    assert a["n_open"] == 2 and abs(a["cash"] - (5000 - a["at_risk"])) < 1e-6


def test_match_cap_and_settle(tmp_path):
    cfg = sim.SimConfig(bankroll=5000, fx=6.75, max_single=0.04, max_match=0.05)
    path = tmp_path / "sim.csv"
    c = pd.DataFrame([_cand("x", 0.60, 0.45, [(0.45, 5000.0)]),
                      _cand("y", 0.55, 0.40, [(0.40, 5000.0)], kind="team_over", line=1.5, team="away")])
    new = sim.trade(c, NOW, path, cfg)
    assert sum(r["stake_cny"] for r in new) <= 0.05 * 5000 + 0.5      # 同一场合计不超过 5%
    res = pd.DataFrame([{"league": "BL2", "kickoff": NOW + pd.Timedelta(hours=6), "home": "Bochum", "away": "Gegner",
                         "finished": True, "hg": 1, "ag": 3}])
    assert sim.settle(path, res, cfg, now=NOW + pd.Timedelta(hours=9)) == len(new)
    d = sim.load(path)
    x = d[d["token_id"] == "x"].iloc[0]          # 主队进球小 1.5：1 球 → 赢
    assert x["win"] == 1.0 and abs(x["payout_cny"] - x["shares"] * 6.75) < 0.01   # CSV 存 4 位小数
    lines = sim.summary_lines(path, cfg)
    assert any("模拟账户" in s for s in lines) and any("已结算" in s for s in lines)


# ---------------- F20：现金、最低金额、部分成交、逐档 EV 门槛、免手续费、账目恒等 ----------------
import pytest  # noqa: E402

from blpoly.betting.edge import effective_cost, ev_per_dollar  # noqa: E402


def _open_row(stake_cny, token="old"):
    r = {c: None for c in sim.COLS}
    r.update({"placed_at": str(NOW - pd.Timedelta(days=1)), "league": "BL2", "home": "Alt", "away": "X", "home_label": "Alt",
              "away_label": "X", "kickoff_utc": str(NOW + pd.Timedelta(hours=30)), "token_id": token, "status": "open",
              "stake_cny": stake_cny, "stake_usd": stake_cny / 6.75, "shares": 1.0, "kind": "btts_yes", "negate": False})
    return r


def _invariant(path, cfg):
    d = sim.load(path)
    a = sim.account(d, cfg)
    open_stake = float(d.loc[d["status"] == "open", "stake_cny"].sum()) if not d.empty else 0.0
    assert abs(a["cash"] + open_stake - (cfg.bankroll + a["realized"])) < 1e-6


def test_cash_limits_and_min_stake(tmp_path):
    cfg = sim.SimConfig(bankroll=1000, max_single=0.5, max_match=1.0, max_day=1.0)
    path = tmp_path / "sim.csv"
    pd.DataFrame([_open_row(950.0)], columns=sim.COLS).to_csv(path, index=False)
    new = sim.trade(pd.DataFrame([_cand("a", 0.60, 0.40, [(0.40, 5000.0)])]), NOW, path, cfg)
    assert len(new) == 1 and abs(new[0]["stake_cny"] - 50.0) < 0.01          # 只剩 50 元现金：按现金下
    _invariant(path, cfg)
    path2 = tmp_path / "sim2.csv"
    pd.DataFrame([_open_row(985.0)], columns=sim.COLS).to_csv(path2, index=False)
    assert sim.trade(pd.DataFrame([_cand("b", 0.60, 0.40, [(0.40, 5000.0)])]), NOW, path2, cfg) == []   # 不足 20 元：不下


def test_partial_fill_below_min_stake_is_not_recorded(tmp_path):
    cfg = sim.SimConfig()
    path = tmp_path / "sim.csv"
    assert sim.trade(pd.DataFrame([_cand("a", 0.55, 0.40, [(0.40, 2.0), (0.60, 5000.0)])]), NOW, path, cfg) == []
    assert not path.exists()


def test_ev_gate_per_level_boundary(tmp_path):
    """逐档吃单：只吃含费 EV ≥ 8% 的档位（恰好在门槛上的那档要吃，略低于门槛的不吃）。"""
    q = 0.55
    c1 = effective_cost(0.40)
    p_edge = 0.47
    c_edge = effective_cost(p_edge)
    for factor, expect_two in ((1 + 1e-9, True), (1 - 1e-6, False)):
        qq = 1.08 * c_edge * factor                      # 让第二档的 EV 落在 8% 两侧
        assert (ev_per_dollar(qq, c_edge) >= 0.08) == expect_two and ev_per_dollar(qq, c1) > 0.08
        cfg = sim.SimConfig(max_single=0.5, max_match=1.0, max_day=1.0)
        path = tmp_path / f"sim_{expect_two}.csv"
        cand = _cand("a", qq, 0.40, [(0.40, 10.0), (p_edge, 1000.0)])
        cand["q_model"] = qq if 0.35 <= qq <= 0.65 else q
        new = sim.trade(pd.DataFrame([cand]), NOW, path, cfg)
        assert len(new) == 1
        assert (new[0]["shares"] > 10.0 + 1e-9) == expect_two


def test_fees_disabled_cost_equals_price(tmp_path):
    cfg = sim.SimConfig()
    path = tmp_path / "sim.csv"
    cand = _cand("a", 0.541, 0.47, [(0.47, 1000.0)])
    cand.update(fee_rate=0.0, cost=0.47, ev=0.541 / 0.47 - 1)
    new = sim.trade(pd.DataFrame([cand]), NOW, path, cfg)
    assert len(new) == 1 and abs(new[0]["avg_cost"] - 0.47) < 1e-12 and abs(new[0]["avg_price"] - 0.47) < 1e-12


def test_accounting_identity_through_trade_and_settle(tmp_path):
    cfg = sim.SimConfig(bankroll=5000, fx=6.75, max_single=0.04, max_match=0.05)
    path = tmp_path / "sim.csv"
    sim.trade(pd.DataFrame([_cand("x", 0.60, 0.45, [(0.45, 5000.0)]),
                            _cand("y", 0.55, 0.40, [(0.40, 5000.0)], kind="team_over", line=1.5, team="away")]), NOW, path, cfg)
    _invariant(path, cfg)
    res = pd.DataFrame([{"league": "BL2", "kickoff": NOW + pd.Timedelta(hours=6), "home": "Bochum", "away": "Gegner",
                         "finished": True, "hg": 1, "ag": 3}])
    sim.settle(path, res, cfg, now=NOW + pd.Timedelta(hours=9))
    _invariant(path, cfg)
    a = sim.account(sim.load(path), cfg)
    assert a["n_open"] == 0 and abs(a["cash"] - (5000 + a["realized"])) < 1e-6


# ---------------- F21：四个开关（D5 没答复：默认全部保持现状），每个开和关各一条 ----------------
from blpoly.betting.edge import kelly_binary  # noqa: E402

BJ2350 = pd.Timestamp("2026-12-19 15:50", tz="UTC")               # 北京时间 23:50


def _c21(token, q, ask, home, hrs=6.0, negate=False, asks=None, now=BJ2350):
    cost = effective_cost(ask)
    return {"token_id": token, "pm_type": "soccer_team_totals", "q_model": q, "q_ref": q - 0.05, "gap_big": False, "best_ask": ask,
            "best_bid": ask - 0.02, "cost": cost, "ev": ev_per_dollar(q, cost), "fee_rate": 0.05, "fee_exp": 1.0,
            "_asks": asks or [(ask, 5000.0)], "spec": MarketSpec("team_over", 1.5, "home", negate), "league": "BL1", "home": home,
            "away": "G", "home_label": home, "away_label": "G", "kickoff_utc": str(now + pd.Timedelta(hours=hrs)),
            "market": f"{home} 进球 {'小' if negate else '大'} 1.5", "outcome": "x"}


@pytest.mark.parametrize("basis,second", [("beijing_date", 750.0), ("rolling_24h", 0.0), ("kickoff_date", 0.0)])
def test_day_cap_basis(tmp_path, basis, second):
    """审核复现 F21-①：北京 23:50 下满 750 元，20 分钟后（次日 00:10）又能下 750 元（现状）。"""
    cfg = sim.SimConfig(day_cap_basis=basis)
    p = tmp_path / "sim.csv"
    a = sim.trade(pd.DataFrame([_c21(f"t{i}", 0.55, 0.45, f"H{i}") for i in range(10)]), BJ2350, p, cfg)
    b = sim.trade(pd.DataFrame([_c21(f"u{i}", 0.55, 0.45, f"K{i}") for i in range(10)]), BJ2350 + pd.Timedelta(minutes=20), p, cfg)
    assert abs(sum(r["stake_cny"] for r in a) - 750.0) < 0.5 and abs(sum(r["stake_cny"] for r in b) - second) < 0.5


def test_day_cap_basis_rejects_unknown(tmp_path):
    with pytest.raises(ValueError):
        sim.trade(pd.DataFrame([_c21("t", 0.55, 0.45, "H")]), BJ2350, tmp_path / "s.csv", sim.SimConfig(day_cap_basis="weekly"))


@pytest.mark.parametrize("skip,expect", [(False, 2), (True, 1)])
def test_skip_opposite_side(tmp_path, skip, expect):
    """审核复现 F21-②：先下「大 1.5」，3 小时后又满足「小 1.5」的条件，会再下一注（两注必有一输）。"""
    cfg = sim.SimConfig(skip_opposite_side=skip)
    p = tmp_path / "sim.csv"
    sim.trade(pd.DataFrame([_c21("over", 0.55, 0.45, "Z")]), BJ2350, p, cfg)
    sim.trade(pd.DataFrame([_c21("under", 0.56, 0.45, "Z", negate=True, hrs=3.0, now=BJ2350 + pd.Timedelta(hours=3))]),
              BJ2350 + pd.Timedelta(hours=3), p, cfg)
    assert len(sim.load(p)) == expect


def test_opposite_side_key_matches_under_and_negated_over():
    from blpoly.sim import _side_key

    assert _side_key("team_under", 1.5, "home", False) == (("team_over", 1.5, "home"), True)
    assert _side_key("team_over", 1.5, "home", "True") == (("team_over", 1.5, "home"), True)
    assert _side_key("team_under", 2.0, "home", False) == (("team_under", 2.0, "home"), False)   # 整数线不合并


@pytest.mark.parametrize("min_shares,placed", [(0.0, True), (5.0, False)])
def test_min_shares(tmp_path, min_shares, placed):
    """审核复现 F21-③：卖一只有 3.4 份也会「成交」3.4 份，而这些市场的 orderMinSize 是 5 份。"""
    cfg = sim.SimConfig(q_min=0.0, q_max=1.0, min_shares=min_shares)
    got = sim.trade(pd.DataFrame([_c21("thin", 0.999, 0.90, "Y", asks=[(0.90, 3.4)])]), BJ2350, tmp_path / "s.csv", cfg)
    assert (len(got) == 1) == placed


@pytest.mark.parametrize("on", [False, True])
def test_kelly_on_fill(tmp_path, on):
    """审核复现 F21-④：卖一 0.45 只有 5 份、其余在 0.50；按卖一算 1/4 凯利 4.54%，按成交均价应约 2.6%。"""
    q, asks = 0.56, [(0.45, 5.0), (0.50, 5000.0)]
    cfg = sim.SimConfig(max_single=1.0, max_match=1.0, max_day=1.0, kelly_on_fill=on)
    got = sim.trade(pd.DataFrame([_c21("k", q, 0.45, "W", asks=asks)]), BJ2350, tmp_path / "s.csv", cfg)[0]
    frac = got["stake_cny"] / 5000
    if not on:
        assert abs(frac - kelly_binary(q, effective_cost(0.45)) / 4) < 1e-3              # 现状：4.54%
    else:
        assert frac <= kelly_binary(q, got["avg_cost"]) / 4 + 1e-9 and 0.02 < frac < 0.03 and not got["partial"]


def test_f21_defaults_from_config_are_status_quo():
    from blpoly.config import load_config

    c = sim.from_cfg(load_config(None).sim)
    assert (c.day_cap_basis, c.skip_opposite_side, c.min_shares, c.kelly_on_fill) == ("beijing_date", False, 0.0, False)
