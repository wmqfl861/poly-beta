"""前向测试打分（calibrate）：信号按入场口径去重、CLI 路径算出博彩 CLV、各版本只在共同比赛上比较。"""
import json
import math
from argparse import Namespace
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ligue_poly.betting.staking import Candidate
from ligue_poly.config import load_config
from ligue_poly.model.market_blend import devig_power
from ligue_poly.research.calibrate import score_variants, settle_signals, summarize
from ligue_poly.store import Store

KICK = datetime(2026, 12, 12, 19, 0, tzinfo=timezone.utc)
MK = "F1:2026-12-12:Lyon-Nice"


def _prediction(st: Store) -> None:
    payload = {"markets": {"1x2": {"home": 0.55, "draw": 0.25, "away": 0.20}, "totals": {"2.5": 0.5}, "btts_yes": 0.5},
               "lambda": {"market": None}, "rho": -0.03, "details": {}}
    st.conn.execute("INSERT INTO predictions (run_id, created_at, match_key, league, home, away, kickoff, variant, lam,"
                    " mu, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    ("r1", (KICK - timedelta(hours=30)).isoformat(), MK, "F1", "Lyon", "Nice", KICK.isoformat(), "full",
                     1.5, 1.0, json.dumps(payload)))


def _signal(st: Store, run: str, minutes_before: float, token: str, accepted: bool, ask: float, stake: float) -> None:
    c = Candidate(match_key=MK, label=f"胜平负·{token}", token_id=token, mask=None, p_model=0.55,
                  best_bid=round(ask - 0.01, 2), best_ask=ask, kind="1x2", selection={"result": "home"})
    c.a_eff, c.ev, c.p_used = ask + 0.012, 0.1, 0.55
    c.stake, c.shares, c.accepted = (stake, stake / ask, True) if accepted else (0.0, 0.0, False)
    st.save_signal(run, c)
    st.conn.execute("UPDATE signals SET created_at=? WHERE run_id=? AND token_id=?",
                    ((KICK - timedelta(minutes=minutes_before)).isoformat(), run, token))
    st.conn.commit()


def _five_scans(st: Store) -> None:
    """同一信号（tok）写进 5 次扫描，第 3 次没被接受；tok2 只在第 1 次被接受（之后被取消）；
    开球前 2 分钟还有一次扫描（不算入场，只用来取收盘中间价）。"""
    _prediction(st)
    scans = [("r1", 1800, True, 0.45, 5.0), ("r2", 1200, True, 0.46, 6.0), ("r3", 600, False, 0.50, 0.0),
             ("r4", 180, True, 0.44, 8.0), ("r5", 45, True, 0.43, 9.0)]
    for run, before, acc, ask, stake in scans:
        _signal(st, run, before, "tok", acc, ask, stake)
        _signal(st, run, before, "tok2", run == "r1", 0.40, 4.0)
    _signal(st, "r6", 2, "tok", True, 0.48, 12.0)


HIST = pd.DataFrame([{"league": "F1", "season": 2026, "date": pd.Timestamp("2026-12-12"), "home": "Lyon",
                      "away": "Nice", "hg": 2.0, "ag": 1.0}])


def test_settle_dedup_last_and_first(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    _five_scans(st)
    last = settle_signals(st.conn, HIST)  # 默认 policy="last"
    assert len(last) == 1
    r = last.iloc[0]
    assert r["token_id"] == "tok" and r["run_id"] == "r5" and r["stake"] == pytest.approx(9.0)
    assert r["eff_price"] == pytest.approx(0.43 + 0.012) and r["won"]
    assert r["clv_pm"] == pytest.approx((0.47 + 0.48) / 2 - (0.43 + 0.012))  # 收盘中间价 = 开球前最后一次扫描
    first = settle_signals(st.conn, HIST, policy="first").set_index("token_id")
    assert sorted(first.index) == ["tok", "tok2"]
    assert first.loc["tok", "run_id"] == "r1" and first.loc["tok", "stake"] == pytest.approx(5.0)
    assert first.loc["tok", "eff_price"] == pytest.approx(0.45 + 0.012)
    allrows = settle_signals(st.conn, HIST, policy="all")
    assert len(allrows) == 5  # tok：第 1、2、4、5 次；tok2：第 1 次（开球前 2 分钟那次不算）
    res = summarize(st.conn, HIST, min_matches=1)
    s = res["signals"]
    assert s["settled"] == 1 and s["n_distinct"] == 1 and s["policy"] == "last"
    assert s["raw"]["settled"] == 5 and s["raw"]["n_distinct"] == 2
    assert s["pnl_usdc"] == pytest.approx(9.0 * (1 / 0.442 - 1), abs=0.01)
    assert s["by_league"]["F1"]["settled"] == 1 and s["by_kind"]["1x2"]["settled"] == 1
    assert s["flagged"]["settled"] == 0 and s["not_flagged"]["settled"] == 1
    assert s["clv_mean"] is None and any("尚无博彩收盘价" in n for n in res["notes"])
    with pytest.raises(ValueError):
        settle_signals(st.conn, HIST, policy="confirm2")


def test_calibrate_cli_computes_clv(tmp_path, monkeypatch, capsys):
    """走 cmd_calibrate 同一条路径：历史只有 standardize 产生的原始赔率列（没有手工塞 close_ph），CLV 也要算出来。"""
    from ligue_poly import cli
    from ligue_poly.data.football_data import standardize
    from ligue_poly.pipeline import Engine

    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    st = Store(tmp_path / "ligue_poly.sqlite")
    _prediction(st)
    _signal(st, "r1", 120, "tok", True, 0.45, 10.0)
    raw = pd.DataFrame([{"Div": "F1", "Date": "12/12/2026", "Time": "20:00", "HomeTeam": "Lyon", "AwayTeam": "Nice",
                         "FTHG": 2, "FTAG": 1, "BFEH": 2.0, "BFED": 3.5, "BFEA": 4.0, "BFECH": 1.9, "BFECD": 3.6,
                         "BFECA": 4.3, "BFE>2.5": 1.95, "BFE<2.5": 1.95, "BFEC>2.5": 1.9, "BFEC<2.5": 2.0}])
    hist = standardize(raw, "F1", 2026)
    assert "close_ph" not in hist and "close_h" in hist
    monkeypatch.setattr(Engine, "load_history",
                        lambda self, download=True, history=None: setattr(self, "history", hist) or hist)
    cli.cmd_calibrate(cfg, Namespace(offline=True, min_matches=1, policy="last"))
    res = json.loads(capsys.readouterr().out)
    sig = res["signals"]
    assert sig["settled"] == 1 and sig["clv_mean"] is not None and sig["clv_n"] == 1
    p_close = devig_power([1.9, 3.6, 4.3])[0]  # 收盘主胜（去水）约 51%
    assert sig["clv_mean"] == pytest.approx(p_close / 0.462 - 1, abs=0.01)
    assert any(v["variant"] == "closing_odds" for v in res["variants"])


def _pred_rows():
    res = {"m1": (2, 1), "m2": (0, 0), "m3": (1, 3)}
    rows = []

    def add(mk, v, ph, pdr, pa):
        rows.append({"match_key": mk, "variant": v, "p_home": ph, "p_draw": pdr, "p_away": pa, "o25": 0.5,
                     "btts": 0.5, "hg": res[mk][0], "ag": res[mk][1]})

    for mk in res:
        add(mk, "full", 0.5, 0.3, 0.2)
        add(mk, "stat_only", 0.4, 0.3, 0.3)
        add(mk, "market", 0.45, 0.3, 0.25)
    add("m1", "no_news", 0.6, 0.25, 0.15)  # m3 没有 no_news 版本
    add("m2", "no_news", 0.3, 0.4, 0.3)
    add("m3", "no_ai", 0.2, 0.2, 0.6)  # 只有 m3 做了 AI 研判
    return pd.DataFrame(rows)


def test_score_variants_common_set():
    sc = score_variants(_pred_rows()).set_index("variant")
    # full / stat_only / no_news 只在三者都有的 m1、m2 上比较
    assert sc.loc["full", "matches"] == sc.loc["stat_only", "matches"] == sc.loc["no_news", "matches"] == 2
    assert sc.loc["full", "logloss_1x2"] == pytest.approx((-math.log(0.5) - math.log(0.3)) / 2)
    assert sc.loc["no_news", "logloss_1x2"] == pytest.approx((-math.log(0.6) - math.log(0.4)) / 2)
    assert sc.loc["no_news", "diff_1x2"] == pytest.approx(sc.loc["no_news", "logloss_1x2"] - sc.loc["full", "logloss_1x2"])
    # no_ai、market 各自与 full 配对
    assert sc.loc["no_ai", "n_pair"] == 1 and sc.loc["no_ai", "matches"] == 1
    assert sc.loc["no_ai", "diff_1x2"] == pytest.approx(-math.log(0.6) + math.log(0.2))
    assert sc.loc["market", "n_pair"] == 3
    assert sc.loc["market", "diff_1x2"] == pytest.approx(
        ((-math.log(0.45) + math.log(0.5)) + (-math.log(0.3) + math.log(0.3)) + (-math.log(0.25) + math.log(0.2))) / 3)
