"""F13 第 1 步：开球后 105 分钟以内不结算；开球已过 36 小时还没结算的列进「超时未结算」。"""
import pandas as pd

from blpoly import paper, sim
from blpoly.betting.edge import effective_cost, ev_per_dollar
from blpoly.model.markets import MarketSpec
from blpoly.settle import MIN_ELAPSED, STALE_AFTER, can_settle, stale_open

NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=24)


def _cand(token="t1", hrs=24.0, home="A"):
    ask, q = 0.40, 0.50
    c = effective_cost(ask)
    return {"league": "BL1", "home": home, "away": "B", "home_label": home, "away_label": "B",
            "kickoff_utc": NOW + pd.Timedelta(hours=hrs), "market": f"{home} 进球 小 1.5", "pm_type": "soccer_team_totals",
            "outcome": "Under", "token_id": token, "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": q, "q_ref": 0.47,
            "gap_big": False, "ref_book": "pinnacle", "best_bid": ask - 0.02, "best_ask": ask, "cost": c, "ev": ev_per_dollar(q, c),
            "fee_rate": 0.05, "fee_exp": 1.0, "_asks": [(ask, 500.0)]}


def _res(hg, ag, ko=KO, home="A"):
    return pd.DataFrame({"league": ["BL1"], "kickoff": [ko], "home": [home], "away": ["B"], "finished": [True], "hg": [hg], "ag": [ag]})


def test_constants_and_can_settle():
    assert MIN_ELAPSED == pd.Timedelta(minutes=105) and STALE_AFTER == pd.Timedelta(hours=36)
    assert not can_settle(KO, KO + pd.Timedelta(minutes=104)) and can_settle(KO, KO + pd.Timedelta(minutes=105))
    assert can_settle("2026-12-19 12:00:00", pd.Timestamp("2026-12-19T13:45:00Z"))      # 没带时区的开球时间按 UTC


def test_paper_not_settled_five_minutes_after_kickoff(tmp_path):
    """审核复现 F13：数据源 finished=True、0:0，开球后 5 分钟就结算了，之后比分更正也不会重算。"""
    path = tmp_path / "experimental.csv"
    paper.record(pd.DataFrame([_cand()]), NOW, path, q_band=(0.35, 0.65))
    assert paper.settle(path, _res(0, 0), now=KO + pd.Timedelta(minutes=5)) == 0
    assert paper.settle(path, _res(0, 0), now=KO + pd.Timedelta(minutes=104)) == 0
    assert paper.load(path).iloc[0]["status"] == "open"
    assert paper.settle(path, _res(2, 0), now=KO + pd.Timedelta(hours=2)) == 1      # 105 分钟之后按（更正后的）比分结算
    r = paper.load(path).iloc[0]
    assert (r["hg"], r["ag"], r["win"]) == (2, 0, 0.0)                                # 主队进 2 球：「小 1.5」输


def test_sim_not_settled_five_minutes_after_kickoff(tmp_path):
    cfg = sim.SimConfig()
    path = tmp_path / "sim.csv"
    assert len(sim.trade(pd.DataFrame([_cand(hrs=6.0)]), NOW, path, cfg)) == 1
    ko = NOW + pd.Timedelta(hours=6)
    assert sim.settle(path, _res(0, 0, ko), cfg, now=ko + pd.Timedelta(minutes=5)) == 0
    assert sim.settle(path, _res(1, 0, ko), cfg, now=ko + pd.Timedelta(hours=2)) == 1
    assert sim.load(path).iloc[0]["win"] == 1.0


def test_stale_open_rows_are_listed(tmp_path):
    path = tmp_path / "experimental.csv"
    paper.record(pd.DataFrame([_cand("old", home="A"), _cand("new", home="C")]), NOW, path, q_band=(0.35, 0.65))
    late = KO + STALE_AFTER + pd.Timedelta(hours=1)
    assert paper.settle(path, _res(1, 0, home="C"), now=late) == 1                    # C 那场有赛果；A 那场没有（延期）
    d = paper.load(path)
    assert list(stale_open(d, late)["token_id"]) == ["old"] and stale_open(d, KO + pd.Timedelta(hours=35)).empty
    text = "\n".join(paper.summary_lines(path, now=late))
    assert "超时未结算：1 注开球已过 36 小时还没有赛果" in text and "A vs B" in text
    assert "超时未结算" not in "\n".join(paper.summary_lines(path, now=KO + pd.Timedelta(hours=35)))
    cfg = sim.SimConfig()
    spath = tmp_path / "sim.csv"
    sim.trade(pd.DataFrame([_cand("s", hrs=6.0)]), NOW, spath, cfg)
    stext = "\n".join(sim.summary_lines(spath, cfg, now=NOW + pd.Timedelta(hours=6) + STALE_AFTER + pd.Timedelta(minutes=1)))
    assert "超时未结算：1 注" in stext and "元" in stext
