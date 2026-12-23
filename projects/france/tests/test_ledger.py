"""前向账本（ledger）：三种入场口径、幂等、收盘价归档与退回、flag 视图、挂单成交代理、calibrate 并入汇总。"""
import json
from argparse import Namespace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ligue_poly.betting.staking import Candidate
from ligue_poly.config import load_config
from ligue_poly.polymarket.history import PriceHistory, change_points
from ligue_poly.research import ledger
from ligue_poly.store import Store

KICK = datetime(2026, 12, 12, 19, 0, tzinfo=timezone.utc)
NOW = KICK + timedelta(hours=3)


def _cfg(tmp_path):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    return cfg


def _prediction(st, mk, league, home, away, kickoff=KICK, run="r0", lineup=None):
    det = {"lineup": lineup} if lineup else {}
    payload = {"markets": {"1x2": {"home": 0.5, "draw": 0.25, "away": 0.25}}, "lambda": {"market": None}, "details": det}
    st.conn.execute("INSERT INTO predictions (run_id, created_at, match_key, league, home, away, kickoff, variant, lam,"
                    " mu, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (run, (kickoff - timedelta(hours=30)).isoformat(), mk, league, home, away, kickoff.isoformat(),
                     "full", 1.4, 1.1, json.dumps(payload)))
    st.conn.commit()


def _signal(st, run, mk, minutes_before, token, accepted, ask, stake, kind="1x2", sel=None, flag=False, p_ref=0.5,
            kickoff=KICK, p=0.55):
    c = Candidate(match_key=mk, label=f"盘口·{token}", token_id=token, mask=None, p_model=p, best_bid=round(ask - 0.01, 2),
                  best_ask=ask, kind=kind, selection=sel or {"result": "home"})
    c.a_eff, c.ev, c.p_used = round(ask + 0.012, 4), 0.1, p
    c.p_ref, c.flag, c.ref_status = p_ref, flag, ("ok" if p_ref is not None else "missing")
    c.stake, c.shares, c.accepted = (stake, stake / ask, True) if accepted else (0.0, 0.0, False)
    st.save_signal(run, c)
    st.conn.execute("UPDATE signals SET created_at=? WHERE run_id=? AND token_id=?",
                    ((kickoff - timedelta(minutes=minutes_before)).isoformat(), run, token))
    st.conn.commit()


MK = "F1:2026-12-12:Lyon-Nice"


def _scans(st):
    """同一份额 A 出现在 5 次扫描（第 3 次未接受），B 只在第 1 次被接受，C 只在开球前 60 分钟那次被接受；
    还有一次开球前 2 分钟的扫描（不算入场）。"""
    _prediction(st, MK, "F1", "Lyon", "Nice")
    plan = [("r1", 3000, True), ("r2", 1500, True), ("r3", 600, False), ("r4", 240, True), ("r5", 60, True)]
    for k, (run, mins, acc) in enumerate(plan):
        _signal(st, run, MK, mins, "A", acc, 0.40 + 0.01 * k, 5.0 + k)
        _signal(st, run, MK, mins, "B", run == "r1", 0.30, 4.0, kind="total", sel={"direction": "over", "line": 2.5})
        _signal(st, run, MK, mins, "C", run == "r5", 0.35, 3.0, kind="btts", sel={"answer": "yes"})
    _signal(st, "r6", MK, 2, "A", True, 0.48, 9.0)


def _hist(hg=2, ag=1):
    return pd.DataFrame({"league": ["F1"], "date": [pd.Timestamp("2026-12-12")], "home": ["Lyon"], "away": ["Nice"],
                         "hg": [float(hg)], "ag": [float(ag)]})


def test_ledger_policies(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    _scans(st)
    cfg = _cfg(tmp_path)
    rec = ledger.record(st.conn, cfg, NOW)
    led = pd.read_sql("SELECT policy, token_id, entry_run_id, best_ask, stake, tier FROM ledger", st.conn)
    g = {(r.policy, r.token_id): r for r in led.itertuples()}
    # last：开球前 ≥ 5 分钟的最后一次扫描（r5）里被接受的 A、C；r6（开球前 2 分钟）不算
    assert {t for p, t in g if p == "last"} == {"A", "C"} and g[("last", "A")].entry_run_id == "r5"
    assert g[("last", "A")].best_ask == pytest.approx(0.44) and g[("last", "A")].stake == pytest.approx(9.0)
    # first：每个份额第一次被接受
    assert g[("first", "A")].entry_run_id == "r1" and g[("first", "B")].entry_run_id == "r1"
    assert g[("first", "C")].entry_run_id == "r5"
    # confirm2：A 在 r2（连续两次通过）；B 只通过一次、离开球很远 → 不入场；C 在开球前 90 分钟内一次通过即可
    assert g[("confirm2", "A")].entry_run_id == "r2" and ("confirm2", "B") not in g
    assert g[("confirm2", "C")].entry_run_id == "r5"
    assert rec == {"last": 2, "first": 3, "confirm2": 2}
    assert g[("first", "B")].tier == "A" and g[("first", "A")].tier == "B"  # 大 2.5 = A 层；胜平负 = B 层


def test_ledger_idempotent(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    _scans(st)
    cfg = _cfg(tmp_path)
    first = ledger.update(st.conn, cfg, _hist(), offline=True, now=NOW)
    again = ledger.update(st.conn, cfg, _hist(), offline=True, now=NOW)
    assert sum(first["recorded"].values()) == 7 and sum(again["recorded"].values()) == 0
    n = st.conn.execute("SELECT COUNT(*), COUNT(DISTINCT policy || match_key || token_id) FROM ledger").fetchone()
    assert n[0] == n[1] == 7
    Store(tmp_path / "db.sqlite")  # 再打开：建表语句幂等，数据不丢
    assert st.conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] == 7
    # 结算：A 是"主胜"，2–1 → 赢；平注盈亏 = 1/含费价 − 1；B（大 2.5）3 球 → 赢；C（双方进球）→ 赢
    r = pd.read_sql("SELECT * FROM ledger WHERE policy='last' AND token_id='A'", st.conn).iloc[0]
    assert r.won == 1 and r.pnl_flat == pytest.approx(1 / r.eff_price - 1) and r.pnl == pytest.approx(r.pnl_flat * r.stake)
    assert r.close_src == "last_scan" and r.close_mid == pytest.approx((0.47 + 0.48) / 2)  # 开球前最后一次扫描（r6）


class FakeHistory:
    def __init__(self, series, fail=()):
        self.series, self.fail, self.calls = series, set(fail), []

    def prices(self, token_id, start, end):
        self.calls.append((token_id, start, end))
        if token_id in self.fail:
            raise ConnectionError("data-api down")
        return [(t, p) for t, p in self.series.get(token_id, []) if start <= t <= end]


def test_ledger_close_price_fallback(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    _scans(st)
    cfg = _cfg(tmp_path)
    ko = int(KICK.timestamp())
    fake = FakeHistory({"A": [(ko - 7200, 0.41), (ko - 600, 0.45), (ko - 60, 0.46), (ko + 120, 0.70)]}, fail={"C"})
    out = ledger.update(st.conn, cfg, _hist(), client=fake, now=NOW)
    assert out["archive"]["ok"] >= 1 and out["archive"]["failed"] == 1  # C 的接口失败只计数
    led = pd.read_sql("SELECT * FROM ledger", st.conn).set_index(["policy", "token_id"])
    a = led.loc[("last", "A")]
    assert a.close_src == "pm_1m" and a.close_mid == pytest.approx(0.46)  # 开球前最后一个点（开球后的 0.70 不算）
    assert a.clv_mid == pytest.approx(0.46 - 0.44) and a.clv_eff == pytest.approx(0.46 - a.eff_price)
    c = led.loc[("last", "C")]
    assert c.close_src == "last_scan" and c.won == 1 and c.settled_at  # 归档失败不影响结算
    # 已入场的份额从最早入场时刻开始取价（挂单成交代理），其余份额只取开球前 window_hours
    starts = {t: s for t, s, e in fake.calls}
    assert starts["A"] <= int((KICK - timedelta(minutes=3000)).timestamp())
    again = ledger.update(st.conn, cfg, _hist(), client=fake, now=NOW)
    assert again["archive"]["requested"] == 1  # 归档过的不再请求，只重试失败的 C
    pts = st.conn.execute("SELECT COUNT(*) FROM price_archive WHERE token_id='A'").fetchone()[0]
    assert pts == 4


def test_ledger_settles_a_match_played_a_day_late(tmp_path):
    """开球当天没踢成、第二天补踢：以前按日期对不上，永远不结算。"""
    st = Store(tmp_path / "db.sqlite")
    _scans(st)
    late = _hist().assign(date=[pd.Timestamp("2026-12-13")])
    ledger.update(st.conn, _cfg(tmp_path), late, offline=True, now=NOW)
    r = pd.read_sql("SELECT * FROM ledger WHERE policy='last' AND token_id='A'", st.conn).iloc[0]
    assert r.won == 1 and (r.hg, r.ag) == (2, 1)


def test_ledger_without_result_pays_what_polymarket_paid(tmp_path):
    """比赛取消：Polymarket 按 50-50 结算，每份 0.5。没结算就继续等，太早也不去问。"""
    st = Store(tmp_path / "db.sqlite")
    _scans(st)
    cfg, asked = _cfg(tmp_path), []

    def payouts(tokens):
        asked.append(sorted(set(tokens)))
        return {"A": 0.5}

    fake = FakeHistory({})
    ledger.update(st.conn, cfg, pd.DataFrame(), client=fake, now=KICK + timedelta(hours=5), payouts=payouts)
    assert asked == []
    out = ledger.update(st.conn, cfg, pd.DataFrame(), client=fake, now=KICK + timedelta(hours=60), payouts=payouts)
    assert asked == [["A", "B", "C"]] and out["settle"]["by_polymarket"] == 3      # A 在三种口径里各一行
    led = pd.read_sql("SELECT * FROM ledger", st.conn).set_index(["policy", "token_id"])
    a = led.loc[("last", "A")]
    assert a.pnl_flat == pytest.approx(0.5 / a.eff_price - 1) and a.settled_at and pd.isna(a.hg)
    assert pd.isna(led.loc[("last", "C")].settled_at)


def test_flag_policy_overlay_views(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    rows = [("F1:2026-12-12:Lyon-Nice", "F1", "Lyon", "Nice", True), ("F2:2026-12-12:Metz-Reims", "F2", "Metz", "Reims", True),
            ("F2:2026-12-12:Pau FC-Laval", "F2", "Pau FC", "Laval", False)]
    for mk, lg, h, a, fl in rows:
        _prediction(st, mk, lg, h, a)
        _signal(st, "r1", mk, 60, f"{h}-t", True, 0.40, 10.0, flag=fl)
    _prediction(st, "F1:2026-12-12:Brest-Lens", "F1", "Brest", "Lens")
    _signal(st, "r1", "F1:2026-12-12:Brest-Lens", 60, "nr", True, 0.40, 10.0, p_ref=None)  # 没有博彩参考
    cfg = _cfg(tmp_path)
    ledger.update(st.conn, cfg, pd.DataFrame(), offline=True, now=NOW)
    rep = ledger.report(st.conn, policy="last")["policies"]["last"]
    tot = {v: rep[v]["total"] for v in ledger.VIEWS}
    assert tot["raw"]["bets"] == 4 and tot["raw"]["stake_usdc"] == pytest.approx(40.0)
    assert tot["flag_skip"]["bets"] == 2 and tot["flag_skip"]["stake_usdc"] == pytest.approx(20.0)
    # 简报口径：法甲 flagged 跳过、法乙 flagged 半注
    assert tot["flag_brief"]["bets"] == 3 and tot["flag_brief"]["stake_usdc"] == pytest.approx(25.0)
    assert tot["flag_brief"]["units"] == pytest.approx(2.5)
    assert rep["ref_missing"]["bets"] == 1 and set(rep["raw"]["by_ref_status"]) == {"missing", "ok"}
    # 代码本身从不按 flag 改信号：signals 表里四注都 accepted
    assert st.conn.execute("SELECT SUM(accepted) FROM signals").fetchone()[0] == 4


def test_maker_fill_proxy(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    _prediction(st, MK, "F1", "Lyon", "Nice")
    # p 0.55、卖一 0.44 → 挂单价 = min(0.55 − 0.03, 0.44 − 0.01) = 0.43
    _signal(st, "r1", MK, 600, "hit", True, 0.44, 5.0)
    _signal(st, "r1", MK, 600, "miss", True, 0.44, 5.0)
    _signal(st, "r1", MK, 600, "early", True, 0.44, 5.0)
    _signal(st, "r1", MK, 600, "none", True, 0.44, 5.0)
    ko, entry = int(KICK.timestamp()), int((KICK - timedelta(minutes=600)).timestamp())
    fake = FakeHistory({"hit": [(entry + 60, 0.45), (entry + 3600, 0.425), (ko - 60, 0.44)],
                        "miss": [(entry + 60, 0.45), (ko - 60, 0.44)],
                        "early": [(entry - 3600, 0.40), (entry + 60, 0.45), (ko - 60, 0.45)]}, fail={"none"})
    cfg = _cfg(tmp_path)
    ledger.update(st.conn, cfg, _hist(2, 1), client=fake, now=NOW)
    led = pd.read_sql("SELECT token_id, maker_price, maker_filled FROM ledger WHERE policy='first'", st.conn)
    f = dict(zip(led.token_id, led.maker_filled))
    assert led.maker_price.round(4).tolist() == [0.43] * 4
    assert f["hit"] == 1 and f["miss"] == 0 and f["early"] == 0 and pd.isna(f["none"])
    m = ledger.report(st.conn, policy="first")["policies"]["first"]["raw"]["maker"]
    assert m["orders"] == 3 and m["fill_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["filled_roi_flat"] == pytest.approx(1 / 0.43 - 1, abs=1e-4)  # 按挂单价、零手续费结算
    assert m["unfilled_taker_roi_flat"] > 0 and "乐观上界" in m["note"]


def test_price_history_client_and_change_points(monkeypatch):
    calls = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"timestamp": 120, "price": 0.5, "resolution_seconds": 60},
                             {"timestamp": 60, "price": 0.5, "resolution_seconds": 60}],
                    "pagination": {"has_more": False}}

    class Sess:
        headers = {}

        def get(self, url, params=None, timeout=None):
            calls.append((url, params))
            return Resp()

    t = [0.0]
    monkeypatch.setattr("ligue_poly.polymarket.history.time.monotonic", lambda: t[0])
    slept = []
    monkeypatch.setattr("ligue_poly.polymarket.history.time.sleep", lambda s: slept.append(s) or t.__setitem__(0, t[0] + s))
    ph = PriceHistory(session=Sess(), max_rps=3)
    assert ph.prices("tok", 0, 600) == [(60, 0.5), (120, 0.5)]
    ph.prices("tok", 0, 600)
    assert calls[0][0].endswith("/v2/prices-history") and calls[0][1]["token_id"] == "tok"
    assert slept and min(slept) == pytest.approx(1 / 3)  # 每秒最多 3 个请求
    pts = [(0, 0.5), (60, 0.5), (120, 0.5), (180, 0.52), (240, 0.52), (300, 0.5)]
    assert change_points(pts) == [(0, 0.5), (180, 0.52), (300, 0.5)]
    assert change_points(pts, keep_after=200) == [(0, 0.5), (180, 0.52), (240, 0.52), (300, 0.5)]


def test_calibrate_includes_ledger_summary(tmp_path, monkeypatch):
    from ligue_poly import cli
    from ligue_poly.pipeline import Engine

    cfg = _cfg(tmp_path)
    st = Store(tmp_path / "ligue_poly.sqlite")
    _scans(st)
    monkeypatch.setattr(Engine, "load_history", lambda self, download=True, history=None: _hist())
    printed = []
    monkeypatch.setattr(cli, "_print", lambda obj: printed.append(obj))
    cli.cmd_calibrate(cfg, Namespace(offline=True, min_matches=60, policy="last"))
    res = printed[-1]
    assert {"variants", "signals", "notes", "ledger"} <= set(res)  # 原有键都在，新增 ledger
    assert res["signals"]["settled"] == 2 and res["ledger"]["last"]["raw"]["bets"] == 2
    assert res["ledger"]["update"]["archive"]["skipped"].startswith("offline")


def _no_result(tmp_path, *, one_settled):
    """七行都没有赛果的账本；one_settled 时另有一行以前已经结算过（只有扫描收盘价，所以每次都会重读）。"""
    st = Store(tmp_path / "db.sqlite")
    _scans(st)
    cfg = _cfg(tmp_path)
    ledger.record(st.conn, cfg, NOW)
    if one_settled:
        st.conn.execute("UPDATE ledger SET settled_at=?, won=1, hg=2, ag=1, pnl=1, pnl_flat=1, close_src='last_scan' "
                        "WHERE policy='first' AND token_id='B'", (NOW.isoformat(),))
        st.conn.commit()
    return st, cfg


@pytest.mark.parametrize("one_settled", [False, True])
def test_polymarket_payout_next_to_rows_already_settled(tmp_path, one_settled):
    """settled_at 一列里日期和空值混在一起时，pandas 3 把空值读成 NaN；以前就再也不按 Polymarket 结算了。"""
    st, cfg = _no_result(tmp_path, one_settled=one_settled)
    late = KICK + timedelta(hours=60)
    out = ledger.settle(st.conn, cfg, pd.DataFrame(), late, lambda tokens: {t: 0.5 for t in tokens})
    assert out["by_polymarket"] == 7 - one_settled
    led = pd.read_sql("SELECT * FROM ledger", st.conn)
    assert led["settled_at"].notna().all()
    paid = led[led["hg"].isna()]
    assert set(paid["won"]) == {0.5} and np.allclose(paid["pnl_flat"], 0.5 / paid["eff_price"] - 1)


def test_scores_settle_and_are_dated_next_to_rows_already_settled(tmp_path):
    st, cfg = _no_result(tmp_path, one_settled=True)
    ledger.settle(st.conn, cfg, _hist(), NOW)
    assert pd.read_sql("SELECT settled_at FROM ledger", st.conn)["settled_at"].notna().all()


def test_a_score_that_turns_up_later_leaves_what_polymarket_paid(tmp_path):
    st, cfg = _no_result(tmp_path, one_settled=False)
    ledger.settle(st.conn, cfg, pd.DataFrame(), KICK + timedelta(hours=60), lambda tokens: {t: 0.5 for t in tokens})
    cols = "policy, token_id, won, pnl, pnl_flat, settled_at, hg"
    before = pd.read_sql(f"SELECT {cols} FROM ledger", st.conn)
    ledger.settle(st.conn, cfg, _hist(3, 0), KICK + timedelta(hours=70))
    pd.testing.assert_frame_equal(pd.read_sql(f"SELECT {cols} FROM ledger", st.conn), before)


def test_reports_count_a_cancelled_match_as_half(tmp_path):
    st, cfg = _no_result(tmp_path, one_settled=False)
    ledger.settle(st.conn, cfg, pd.DataFrame(), KICK + timedelta(hours=60), lambda tokens: {t: 0.5 for t in tokens})
    d = ledger.load(st.conn, policy="last")
    d["maker_filled"], d["maker_price"] = 1, 0.40
    ones = np.ones(len(d))
    assert ledger.maker_stats(d, ones, 50)["filled_roi_flat"] == pytest.approx(0.25)       # 0.5 / 0.4 − 1
    g = ledger.group_stats(d, ones, 50)
    assert g["hit_rate"] == 0.5 and g["wins"] == 0


def test_report_reads_rows_with_and_without_a_lineup_status(tmp_path):
    st, cfg = _no_result(tmp_path, one_settled=False)
    st.conn.execute("UPDATE ledger SET lineup_status=NULL")
    st.conn.execute("UPDATE ledger SET lineup_status='official/official' WHERE token_id='A'")
    st.conn.commit()
    d = ledger.load(st.conn)
    assert dict(zip(d["token_id"], d["lineup"])) == {"A": "both_official", "B": "unknown", "C": "unknown"}
