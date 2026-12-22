"""F2：比赛延期 / 取消 / 腰斩的结算（Polymarket 的 50-50 规则）、Polymarket 结算结果的核对。不联网（假 session）。"""
import json

import numpy as np
import pandas as pd
import pytest

from blpoly import paper, sim
from blpoly.betting.edge import effective_cost, ev_per_dollar
from blpoly.model.markets import MarketSpec
from blpoly.polymarket.gamma import GammaClient
from blpoly.settle import STALE_AFTER, SettleCount, find_result, pm_deadline, tokens_to_check

NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=24)
ASK = 0.40
COST = effective_cost(ASK)


def _cands(token="tok-1", hrs=24.0):
    return pd.DataFrame([{"league": "BL2", "home": "Hertha", "away": "Darmstadt", "home_label": "Hertha BSC",
                          "away_label": "SV Darmstadt 98", "kickoff_utc": NOW + pd.Timedelta(hours=hrs), "market": "Hertha BSC 进球 小 1.5",
                          "pm_type": "soccer_team_totals", "outcome": "Under", "token_id": token,
                          "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": 0.50, "q_ref": 0.45, "gap_big": False,
                          "ref_book": "pinnacle", "best_bid": 0.38, "best_ask": ASK, "cost": COST, "ev": ev_per_dollar(0.50, COST),
                          "fee_rate": 0.05, "fee_exp": 1.0, "_asks": [(ASK, 1000.0)]}])


def _res(ko, hg=1, ag=0, finished=True):
    return pd.DataFrame({"league": ["BL2"], "kickoff": [ko], "home": ["Hertha BSC"], "away": ["SV Darmstadt 98"],
                         "finished": [finished], "hg": [hg if finished else None], "ag": [ag if finished else None]})


def _books(tmp_path, hrs_sim=6.0):
    pp, sp = tmp_path / "experimental.csv", tmp_path / "sim_trades.csv"
    assert paper.record(_cands(), NOW, pp, q_band=(0.35, 0.65)) == 1
    assert len(sim.trade(_cands(hrs=hrs_sim), NOW, sp, sim.SimConfig())) == 1
    return pp, sp


@pytest.mark.parametrize("ko,expect_et", [
    ("2026-12-11 19:30", "2026-12-13 23:59"),       # 周五 → 周日 23:59 ET（和真实市场的规则文本一致）
    ("2026-12-12 14:30", "2026-12-14 23:59"),       # 周六 → 周一
    ("2026-12-13 16:30", "2026-12-15 23:59"),       # 周日 → 周二
    ("2027-03-13 20:00", "2027-03-15 23:59"),       # 跨夏令时：按当地钟点
])
def test_pm_deadline(ko, expect_et):
    d = pm_deadline(pd.Timestamp(ko, tz="UTC"))
    assert d.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M") == expect_et and str(d.tz) == "UTC"


def test_postponed_four_weeks_settles_5050_with_fallback(tmp_path):
    """审核复现 F2：延期 4 周，以前纸面和模拟账户永远 open，模拟账户的钱一直被占着。"""
    pp, sp = _books(tmp_path, hrs_sim=24.0)
    new_ko = KO + pd.Timedelta(days=28)
    late = KO + pd.Timedelta(days=3)
    res = _res(new_ko, finished=False)
    pm = {"tok-1": 0.5}
    # 开关关着（默认）：保持未结算，只记下 Polymarket 的结果
    n = paper.settle(pp, res, late, pm)
    assert n == 0 and isinstance(n, SettleCount) and len(n.pm_waiting) == 1
    r = paper.load(pp).iloc[0]
    assert r["status"] == "open" and r["pm_payout"] == 0.5
    assert "Polymarket 已按 50-50 结算" in "\n".join(paper.summary_lines(pp, now=late))
    # 打开 settle.pm_fallback：按 50-50 结算
    n = paper.settle(pp, res, late, pm, True)
    assert n == 1 and n.by_src == {"pm_5050": 1}
    r = paper.load(pp).iloc[0]
    assert (r["status"], r["settle_src"], r["win"], r["push"]) == ("settled", "pm_5050", 0.5, 0.0)
    assert np.isnan(r["hg"]) and np.isnan(r["ag"]) and abs(r["pnl"] - (0.5 / r["cost"] - 1)) < 1e-3
    text = "\n".join(paper.summary_lines(pp, now=late))
    assert "（50-50 的 1 注不计）" in text and "Polymarket 50-50 1 注" in text and "超时未结算" not in text
    # 模拟账户：兑付 = 份数 × 0.5，现金释放
    cfg = sim.SimConfig()
    n = sim.settle(sp, res, cfg, late, pm, True)
    assert n == 1
    s = sim.load(sp).iloc[0]
    assert s["settle_src"] == "pm_5050" and abs(s["payout_cny"] - s["shares"] * 0.5 * cfg.fx) < 0.01
    a = sim.account(sim.load(sp), cfg)
    assert a["n_open"] == 0 and a["at_risk"] == 0 and abs(a["cash"] - (cfg.bankroll + a["realized"])) < 1e-6
    lines = "\n".join(sim.summary_lines(sp, cfg, now=late))                # 比分为空也不报错
    assert "| 50-50 |" in lines and "50-50 的 1 注不计" in lines


def test_fallback_waits_36_hours_and_uses_pm_result(tmp_path):
    pp, _ = _books(tmp_path)
    res = _res(KO + pd.Timedelta(days=28), finished=False)
    assert paper.settle(pp, res, KO + pd.Timedelta(hours=30), {"tok-1": 1.0}, True) == 0     # 不到 36 小时：再等等 OpenLigaDB
    n = paper.settle(pp, res, KO + STALE_AFTER + pd.Timedelta(minutes=1), {"tok-1": 1.0}, True)
    r = paper.load(pp).iloc[0]
    assert n == 1 and (r["settle_src"], r["win"]) == ("pm", 1.0) and abs(r["pnl"] - (1 / r["cost"] - 1)) < 1e-3


def test_postponed_20_hours_settles_by_actual_score(tmp_path):
    """次日补赛：Polymarket 按实际赛果结算；以前 ±6 小时的窗口找不到。"""
    pp, sp = _books(tmp_path, hrs_sim=24.0)
    actual = KO + pd.Timedelta(hours=20)
    res = _res(actual, hg=2, ag=0)
    assert paper.settle(pp, res, actual + pd.Timedelta(minutes=60)) == 0       # 按实际开球时间算 105 分钟
    assert paper.settle(pp, res, actual + pd.Timedelta(hours=2)) == 1
    r = paper.load(pp).iloc[0]
    assert (r["settle_src"], r["hg"], r["ag"], r["win"]) == ("oldb", 2, 0, 0.0)         # 主队进 2 球：「小 1.5」输
    assert sim.settle(sp, res, sim.SimConfig(), actual + pd.Timedelta(hours=2)) == 1
    # 补赛在 Polymarket 截止时间之后：不算（那时 Polymarket 已按 50-50 结算）
    too_late = pm_deadline(KO) + pd.Timedelta(hours=1)
    assert find_result(_res(too_late), "BL2", "Hertha BSC", "SV Darmstadt 98", "Hertha", "Darmstadt", KO,
                       too_late + pd.Timedelta(hours=3)) is None


def test_no_pm_result_stays_open_and_is_listed(tmp_path):
    pp, sp = _books(tmp_path, hrs_sim=24.0)
    late = KO + STALE_AFTER + pd.Timedelta(hours=1)
    assert paper.settle(pp, _res(KO + pd.Timedelta(days=28), finished=False), late, None, True) == 0
    assert paper.load(pp).iloc[0]["status"] == "open"
    assert "超时未结算：1 注" in "\n".join(paper.summary_lines(pp, now=late))
    assert tokens_to_check(paper.load(pp), late) == ["tok-1"]


def test_mismatch_with_polymarket_is_reported(tmp_path):
    pp, sp = _books(tmp_path, hrs_sim=24.0)
    res = _res(KO, hg=1, ag=0)                                                   # 1 球：「小 1.5」赢
    n = paper.settle(pp, res, KO + pd.Timedelta(hours=3), {"tok-1": 0.0})
    assert n == 1 and len(n.mismatches) == 1 and n.mismatches[0]["pm_payout"] == 0.0
    r = paper.load(pp).iloc[0]
    assert (r["settle_src"], r["win"], r["pm_payout"]) == ("oldb", 1.0, 0.0)     # 照常按 OpenLigaDB 记账
    assert "和 Polymarket 的结算不一致：1 注" in "\n".join(paper.summary_lines(pp))
    ns = sim.settle(sp, res, sim.SimConfig(), KO + pd.Timedelta(hours=3), {"tok-1": 1.0})
    assert ns == 1 and ns.mismatches == []                                        # 一致：不报


def test_settled_rows_get_pm_payout_backfilled_and_checked(tmp_path):
    pp, _ = _books(tmp_path)
    paper.settle(pp, _res(KO, hg=3, ag=0), KO + pd.Timedelta(hours=3))           # 先只按 OpenLigaDB 结算（当时没查 Polymarket）
    r = paper.load(pp).iloc[0]
    assert r["win"] == 0.0 and np.isnan(r["pm_payout"])
    assert tokens_to_check(paper.load(pp), KO + pd.Timedelta(days=1)) == ["tok-1"]   # 最近 3 天、还没记 Polymarket 结果
    assert tokens_to_check(paper.load(pp), KO + pd.Timedelta(days=4)) == []
    n = paper.settle(pp, _res(KO, hg=3, ag=0), KO + pd.Timedelta(hours=8), {"tok-1": 1.0})
    assert n == 0 and len(n.mismatches) == 1 and paper.load(pp).iloc[0]["pm_payout"] == 1.0


def test_old_call_style_unchanged(tmp_path):
    """12-21 定时任务的写法：sim.settle(path, results, cfg)、sim.summary_lines(path, cfg)（不传 now，用当前时间）。"""
    real_now = pd.Timestamp.now(tz="UTC")
    sp = tmp_path / "sim_trades.csv"
    ko = real_now - pd.Timedelta(hours=3)
    c = _cands()
    c["kickoff_utc"] = ko
    assert len(sim.trade(c, ko - pd.Timedelta(hours=6), sp, sim.SimConfig())) == 1
    cfg = sim.from_cfg({"bankroll": 5000, "fx": 6.75})
    n = sim.settle(sp, _res(ko, hg=0, ag=0), cfg)
    assert n == 1 and f"{n}" == "1" and "%d" % n == "1" and n + 1 == 2
    lines = sim.summary_lines(sp, cfg)
    assert isinstance(lines, list) and all(isinstance(x, str) for x in lines) and any("| 0:0 |" in x for x in lines)
    assert sim.load(sp).iloc[0]["settle_src"] == "oldb"


class _Resp:
    def __init__(self, data, status=200):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Sess:
    def __init__(self, markets):
        self.markets, self.calls = markets, []

    def get(self, url, params=None, timeout=None, **k):
        self.calls.append((url, dict(params or {})))
        ids = set(params["clob_token_ids"])
        return _Resp([m for m in self.markets if set(json.loads(m["clobTokenIds"])) & ids])


def _m(ids, prices, closed=True):
    return {"closed": closed, "clobTokenIds": json.dumps(ids), "outcomePrices": json.dumps([str(p) for p in prices])}


def test_resolved_payouts_with_fake_session():
    s = _Sess([_m(["a", "b"], [1, 0]), _m(["c", "d"], ["0.5", "0.5"]), _m(["e", "f"], [0.9995, 0.0005]),
               _m(["g", "h"], [0, 1], closed=False)])
    got = GammaClient(session=s).resolved_payouts(["b", "a", "c", "e", "g", "zz"], chunk=4)
    assert got == {"a": 1.0, "b": 0.0, "c": 0.5}                                 # 没结算完的、没关闭的不收
    assert len(s.calls) == 2 and s.calls[0][0].endswith("/markets")
    assert s.calls[0][1]["clob_token_ids"] == ["b", "a", "c", "e"] and s.calls[0][1]["closed"] == "true"
    assert GammaClient(session=_Sess([])).resolved_payouts(["x"]) == {}
    assert GammaClient(session=_Sess([])).resolved_payouts([]) == {}


def test_end_to_end_pm_fallback(tmp_path, monkeypatch):
    """比赛日脚本：开球已过 36 小时的 open 记录，查 Polymarket、打开开关后按 50-50 结算，报告里能看到。"""
    import e2e_helpers as E

    path = tmp_path / "data/paper/experimental.csv"
    path.parent.mkdir(parents=True)
    old_ko = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3)
    c = _cands(token="old-tok")
    c["kickoff_utc"] = old_ko
    assert paper.record(c, old_ko - pd.Timedelta(hours=24), path, q_band=(0.35, 0.65)) == 1
    r = E.run(tmp_path, monkeypatch, ask=0.32, pm_payouts={"old-tok": 0.5}, extra_cfg="settle: {pm_fallback: true}\n")
    assert r.pm_calls and "old-tok" in r.pm_calls[0]
    d = paper.load(path).set_index("token_id")
    assert d.loc["old-tok", "settle_src"] == "pm_5050" and d.loc["old-tok", "win"] == 0.5
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "按 Polymarket 的结算结果结算" in rep.split("## 下注建议")[0]
