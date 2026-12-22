"""用户 12-18：报告里另列「试验性：单场总进球」（只展示，不进纸面记录和模拟账户）。"""
import pandas as pd

from blpoly import paper, sim
from blpoly.config import load_config
from blpoly.model.markets import MarketSpec
from blpoly.pipeline import FOCUS_TYPES, totals_table, write_report


def _cands() -> pd.DataFrame:
    ko = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=20)).isoformat()
    base = dict(league="BL1", home_label="Mainz", away_label="Köln", home="Mainz", away="FC Koln", kickoff_utc=ko,
                outcome="Yes", q_used=0.5, best_bid=0.28, z=0.3, gap=0.07, gap_big=False, passed=False, why_not="优势只有 0.3 倍标准误",
                ref_book="pinnacle")
    rows = [
        # 符合：总进球、EV ≥ 8%、概率在区间内
        dict(base, token_id="t1", pm_type="totals", market="总进球 大 3.5", spec=MarketSpec("total_over", 3.5),
             q_model=0.448, q_ref=0.386, best_ask=0.39, cost=0.402, ev=0.116),
        # 不符合：概率超出区间
        dict(base, token_id="t2", pm_type="totals", market="总进球 大 2.5", spec=MarketSpec("total_over", 2.5),
             q_model=0.70, q_ref=0.62, best_ask=0.60, cost=0.612, ev=0.14),
        # 不符合：EV 不到 8%
        dict(base, token_id="t3", pm_type="totals", market="总进球 小 3.5", spec=MarketSpec("total_under", 3.5),
             q_model=0.55, q_ref=0.61, best_ask=0.53, cost=0.542, ev=0.015),
        # 双进：不属于这一节
        dict(base, token_id="t4", pm_type="both_teams_to_score", market="双方都进球", spec=MarketSpec("btts_yes"),
             q_model=0.50, q_ref=0.45, best_ask=0.40, cost=0.412, ev=0.21),
    ]
    return pd.DataFrame(rows)


def test_totals_table_filters_type_ev_and_band():
    lines = totals_table(_cands(), q_band=(0.35, 0.65))
    text = "\n".join(lines)
    assert "## 试验性：单场总进球" in text
    assert "总进球 大 3.5" in text and "德甲" in text
    assert "总进球 大 2.5" not in text      # 概率 70% 不在区间
    assert "总进球 小 3.5" not in text      # EV 1.5%
    assert "双方都进球" not in text.split("\n", 4)[-1]  # 表里没有双进那一行


def test_report_shows_totals_only_when_switched_on(tmp_path):
    c = _cands()
    off = write_report([], c, pd.DataFrame(), tmp_path / "a", "t", q_band=(0.35, 0.65)).read_text(encoding="utf-8")
    on = write_report([], c, pd.DataFrame(), tmp_path / "b", "t", q_band=(0.35, 0.65), show_totals=True).read_text(encoding="utf-8")
    assert "试验性：单场总进球" not in off
    assert "试验性：单场总进球" in on
    # 原有小节标题不变，总进球那一节排在它后面
    assert "## 试验性：双方都进球、单队进球数" in on
    assert on.index("## 试验性：双方都进球、单队进球数") < on.index("## 试验性：单场总进球")


def test_paper_and_sim_still_only_btts_and_team_totals():
    assert set(FOCUS_TYPES) == {"both_teams_to_score", "soccer_team_totals"}
    assert set(paper.FOCUS_TYPES) == set(FOCUS_TYPES)
    assert set(sim.FOCUS_TYPES) == set(FOCUS_TYPES)


def test_switch_defaults_off():
    cfg = load_config(None)
    assert cfg.experimental.show_totals is False
