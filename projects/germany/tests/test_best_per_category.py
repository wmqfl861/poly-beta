"""用户 12-19：每场比赛按胜平负 / 让球 / 进球类三类，每类只给含费 EV 最高的一个推荐。"""
import pandas as pd

from blpoly.config import load_config
from blpoly.model.markets import MarketSpec
from blpoly.pipeline import best_per_category, best_per_category_table, write_report


_BASE = pd.Timestamp.now(tz="UTC").floor("min")


def _row(match, pm_type, market, q, ev, ask=0.40, kind="total_over", line=2.5, hours=20):
    home, away = match
    ko = (_BASE + pd.Timedelta(hours=hours)).isoformat()  # 同一场比赛的开球时间必须完全相同
    if pm_type == "spreads":
        spec = MarketSpec("spread", line, team="home")
    elif pm_type == "soccer_team_totals":
        spec = MarketSpec("team_over", line, team="home")
    else:
        spec = MarketSpec(kind, line)
    return dict(league="BL1", home_label=home, away_label=away, home=home, away=away, kickoff_utc=ko, outcome="Yes",
                token_id=f"{home}-{market}", pm_type=pm_type, market=market, spec=spec,
                q_model=q, q_used=q, q_ref=q - 0.05, gap=0.05, gap_big=False, ref_book="pinnacle",
                best_bid=ask - 0.02, best_ask=ask, cost=ask + 0.012, ev=ev, z=0.5, passed=False, why_not="优势不足")


def _cands():
    a, b = ("Mainz", "Köln"), ("Elversberg", "HSV")
    rows = [
        # Mainz–Köln 进球类三个：留 EV 最高的单队进球
        _row(a, "soccer_team_totals", "Mainz 进球 大 2.5", 0.353, 0.138),
        _row(a, "totals", "总进球 大 3.5", 0.448, 0.116),
        _row(a, "both_teams_to_score", "双方都进球", 0.55, 0.09, kind="btts_yes", line=None),
        # Mainz–Köln 胜平负两个：留 EV 高的
        _row(a, "moneyline", "Mainz 胜", 0.50, 0.10, kind="home_win", line=None),
        _row(a, "moneyline", "平局", 0.36, 0.12, kind="draw", line=None),
        # Mainz–Köln 让球：EV 不到 8%，不列
        _row(a, "spreads", "Mainz -1.5", 0.40, 0.05, kind="spread", line=-1.5),
        # Elversberg–HSV：让球一个；进球类里概率超出区间的不算，留区间内的
        _row(b, "spreads", "HSV +1.5", 0.60, 0.09, kind="spread", line=1.5, hours=21),
        _row(b, "totals", "总进球 大 2.5", 0.74, 0.20, hours=21),
        _row(b, "totals", "总进球 大 3.5", 0.538, 0.245, hours=21),
    ]
    return pd.DataFrame(rows)


def test_one_pick_per_match_and_category():
    d = best_per_category(_cands(), q_band=(0.35, 0.65))
    got = {(r.home, r.category): r.market for r in d.itertuples()}
    assert got == {
        ("Mainz", "胜平负"): "平局",
        ("Mainz", "进球类"): "Mainz 进球 大 2.5",
        ("Elversberg", "让球"): "HSV +1.5",
        ("Elversberg", "进球类"): "总进球 大 3.5",
    }
    # 同一场里按 胜平负、让球、进球类 排
    mainz = d[d["home"] == "Mainz"]["category"].tolist()
    assert mainz == ["胜平负", "进球类"]


def test_started_matches_are_dropped():
    c = _cands()
    c.loc[c["home"] == "Mainz", "kickoff_utc"] = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=5)).isoformat()
    d = best_per_category(c, q_band=(0.35, 0.65))
    assert set(d["home"]) == {"Elversberg"}


def test_table_and_report_switch(tmp_path):
    c = _cands()
    text = "\n".join(best_per_category_table(c, q_band=(0.35, 0.65)))
    assert "## 推荐：每场每类只取一个" in text and "胜平负（回测亏）" in text and "让球（回测亏）" in text
    off = write_report([], c, pd.DataFrame(), tmp_path / "a", "t", q_band=(0.35, 0.65)).read_text(encoding="utf-8")
    on = write_report([], c, pd.DataFrame(), tmp_path / "b", "t", q_band=(0.35, 0.65), show_best=True).read_text(encoding="utf-8")
    assert "每场每类只取一个" not in off
    assert on.index("## 推荐：每场每类只取一个") < on.index("## 试验性：双方都进球、单队进球数")


def test_switch_defaults_off():
    assert load_config(None).experimental.best_per_category is False
