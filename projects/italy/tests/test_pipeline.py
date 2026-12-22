"""真实数据流水线测试：用合成的 football-data.co.uk 格式文件（含 BOM、混合日期格式、末尾空行）。"""
import numpy as np
import pandas as pd
import pytest

from calcio_edge.backtest.real import (
    FitParams,
    apply_draw_inflation,
    clv_simulation,
    fit_draw_inflation,
    run_backtest,
    write_report,
)
from calcio_edge.cli import main as cli_main
from calcio_edge.data.football_data_uk import parse_file_name
from calcio_edge.data.history import add_proxy_xg, season_codes
from calcio_edge.data.odds_api import parse_event as parse_odds
from calcio_edge.data.teams import TeamMapper
from calcio_edge.live.scanner import ScanConfig, group_pm_events, scan
from calcio_edge.model.adjustments import fit_shot_proxy

from conftest import SEASONS  # noqa: E402,F401  —— data_dir / history 夹具在 conftest.py


def test_file_names_and_seasons():
    assert parse_file_name("I1_2526.csv") == ("I1", "2526")
    assert parse_file_name("2425_I2.csv") == ("I2", "2425")
    assert parse_file_name("raw/2627/I1.csv") == ("I1", "2627")
    assert season_codes("1920-2223") == ["1920", "2021", "2122", "2223"]


def test_load_history_handles_real_file_quirks(history):
    assert len(history) == 2 * 3 * 132
    assert set(history.league) == {"serie_a", "serie_b"}
    assert history.date.notna().all()  # dd/mm/yy 与 dd/mm/yyyy 混用都能解析
    assert history.date.min() == pd.Timestamp("2023-08-19")
    for c in ("ps_h", "psc_h", "p_over25", "pc_over25", "hst", "as_", "hr"):
        assert pd.api.types.is_numeric_dtype(history[c])


def test_proxy_xg_uses_only_past(history):
    cut = pd.Timestamp("2024-08-01")
    out, coefs = add_proxy_xg(history, fit_until=cut, rolling=False)
    g = history[(history.league == "serie_a") & (history.date < cut)]
    a, b = fit_shot_proxy(np.r_[g.hs, g.as_], np.r_[g.hst, g.ast], np.r_[g.hg, g.ag])
    assert np.allclose(coefs["serie_a"], (a, b), atol=1e-4)
    assert out.hxg.notna().all()
    # 滚动：每个赛季只用前两个赛季拟合
    out2, coefs2 = add_proxy_xg(history)
    prev = history[(history.league == "serie_a") & history.season.isin(["2324", "2425"])]
    a2, b2 = fit_shot_proxy(np.r_[prev.hs, prev.as_], np.r_[prev.hst, prev.ast], np.r_[prev.hg, prev.ag])
    assert np.allclose(coefs2[("serie_a", "2526")], (a2, b2), atol=1e-4)
    assert (out2.xg_src == "proxy").all() and out2.hxg.notna().all()


def test_draw_inflation_is_recovered():
    rng = np.random.default_rng(0)
    base = np.tile([0.45, 0.25, 0.30], (20000, 1))
    true = apply_draw_inflation(base, 0.06)
    y = np.array([rng.choice(3, p=p) for p in true])
    hg = np.where(y == 0, 1, np.where(y == 1, 1, 0))
    ag = np.where(y == 0, 0, np.where(y == 1, 1, 1))
    pred = pd.DataFrame({"league": "x", "hg": hg, "ag": ag, "p_home": base[:, 0], "p_draw": base[:, 1], "p_away": base[:, 2]})
    assert abs(fit_draw_inflation(pred)["x"] - 0.06) < 0.015


def test_clv_math_on_one_bet():
    row = {"date": pd.Timestamp("2025-01-01"), "league": "serie_a", "home": "A", "away": "B", "hg": 2, "ag": 0,
           "p_home": 0.50, "p_draw": 0.25, "p_away": 0.25, "p_over": 0.5,
           "o_open_home": 2.5, "o_open_draw": 3.6, "o_open_away": 3.2,
           "q_open_home": 0.38, "q_open_draw": 0.28, "q_open_away": 0.34,
           "q_close_home": 0.45, "q_close_draw": 0.27, "q_close_away": 0.28,
           "o_open_over": np.nan, "o_open_under": np.nan, "q_open_over": np.nan, "q_close_over": np.nan}
    bets, summary = clv_simulation(pd.DataFrame([row]), edge_min=0.03)
    assert list(bets["选择"]) == ["home"]
    assert bets["clv"].iloc[0] == pytest.approx(2.5 * 0.45 - 1)
    assert bets["pnl"].iloc[0] == pytest.approx(1.5)


def test_backtest_and_report(history, tmp_path):
    df, _ = add_proxy_xg(history, fit_until="2024-08-01")
    res = run_backtest(df, "2024-08-01", "2025-08-01", fit=FitParams(240, 0.5, 0.3), refit_every_days=14)
    assert res["n_test"] > 200 and 0.0 <= res["pool_w"] <= 1.0
    ev = res["eval_adj"]
    assert {"RPS 模型", "RPS 开盘前", "RPS 收盘"} <= set(ev.columns)
    assert ev.loc[ev["联赛"] == "全部", "场次"].iloc[0] == res["n_test"]
    path = write_report(res, tmp_path / "rep")
    assert path.exists() and "CLV" in path.read_text(encoding="utf-8")
    assert len(pd.read_csv(tmp_path / "rep" / "predictions.csv")) == res["n_pred"]


def test_cli_backtest(data_dir, tmp_path):
    cli_main(["backtest", "--data", str(data_dir), "--start", "2024-08-01", "--calib-end", "2025-08-01",
              "--refit-days", "28", "--out", str(tmp_path / "cli")])
    assert (tmp_path / "cli" / "report.md").exists()


def test_odds_api_parsing():
    ev = {"home_team": "Inter Milan", "away_team": "Lecce", "commence_time": "2026-12-13T19:45:00Z",
          "bookmakers": [
              {"key": "unibet", "markets": [{"key": "h2h", "outcomes": [{"name": "Inter Milan", "price": 1.30}, {"name": "Lecce", "price": 11.0}, {"name": "Draw", "price": 5.6}]}]},
              {"key": "pinnacle", "markets": [
                  {"key": "h2h", "outcomes": [{"name": "Inter Milan", "price": 1.33}, {"name": "Lecce", "price": 11.5}, {"name": "Draw", "price": 5.9}]},
                  {"key": "totals", "outcomes": [{"name": "Over", "price": 1.80, "point": 2.5}, {"name": "Under", "price": 2.08, "point": 2.5}]}]}]}
    o = parse_odds(ev)
    assert o["source"] == "pinnacle" and o["h2h"] == (1.33, 5.9, 11.5) and o["over_under"] == (1.80, 2.08)
    ev["bookmakers"] = ev["bookmakers"][:1]
    o2 = parse_odds(ev)
    assert o2["source"] == "median" and o2["h2h"] == (1.30, 5.6, 11.0) and o2["over_under"] is None


def test_team_mapper_across_sources():
    m = TeamMapper(["Inter", "Milan", "Roma", "Sassuolo", "Verona", "Juve Stabia", "Juventus", "Sudtirol", "Atalanta"])
    assert m.map("Inter Milan") == "Inter" and m.map("FC Internazionale Milano") == "Inter"
    assert m.map("AC Milan") == "Milan" and m.map("AS Roma") == "Roma"
    assert m.map("US Sassuolo Calcio") == "Sassuolo" and m.map("Hellas Verona FC") == "Verona"
    assert m.map("SS Juve Stabia") == "Juve Stabia" and m.map("Juventus FC") == "Juventus"
    assert m.map("FC Südtirol") == "Sudtirol" and m.map("Atalanta BC") == "Atalanta"
    assert m.map("Real Madrid") is None and "Real Madrid" in m.misses


def _pm_market(q, mtype, outcomes, toks, line=None):
    m = {"question": q, "sportsMarketType": mtype, "outcomes": str(outcomes).replace("'", '"'), "clobTokenIds": str(toks).replace("'", '"')}
    if line is not None:
        m["line"] = line
    return m


def test_scanner_end_to_end(history):
    df, _ = add_proxy_xg(history)
    now = history.date.max() + pd.Timedelta(days=1)
    ko = (now + pd.Timedelta(days=2)).isoformat() + "Z"
    ev_a = {"title": "A00 vs. A01", "markets": [
        {**_pm_market("Will A00 win on 2026-01-15?", "moneyline", ["Yes", "No"], ["a1", "a2"]), "gameStartTime": ko},
        _pm_market("Will A00 vs. A01 end in a draw?", "moneyline", ["Yes", "No"], ["a3", "a4"]),
        _pm_market("Will A01 win on 2026-01-15?", "moneyline", ["Yes", "No"], ["a5", "a6"])]}
    ev_a_more = {"title": "A00 vs. A01 - More Markets", "markets": [
        _pm_market("A00 vs. A01: O/U 2.5", "totals", ["Over", "Under"], ["a7", "a8"], 2.5),
        _pm_market("Both Teams to Score?", "both_teams_to_score", ["Yes", "No"], ["a9", "a10"])]}
    ev_b = {"title": "B00 vs. B01", "markets": [
        {**_pm_market("Will B00 win on 2026-01-15?", "moneyline", ["Yes", "No"], ["b1", "b2"]), "gameStartTime": ko}]}

    def book(token):  # 所有份额都挂在 0.10，YES/NO 中总有便宜到离谱的一边
        return {"bids": [(0.05, 100.0)], "asks": [(0.10, 500.0)]}

    groups = group_pm_events([ev_a, ev_a_more], TeamMapper(set(df.home) | set(df.away)))
    assert len(groups) == 1 and len(groups[("A00", "A01")]["markets"]) == 5
    sig = scan(df, {"serie_a": [ev_a, ev_a_more], "serie_b": [ev_b]}, book, cfg=ScanConfig(bankroll=1000), now=now)
    a = sig[sig["联赛"] == "serie_a"]
    b = sig[sig["联赛"] == "serie_b"]
    assert len(a) == 10 and len(b) == 2
    assert (a["动作"] == "吃单").any()
    assert a.loc[a["动作"] == "吃单", "建议金额"].sum() <= 0.06 * 1000 + 1e-6  # 单场上限
    assert set(b["动作"]) <= {"挂单", "观望"}  # 意乙不吃单


def test_load_dotenv(monkeypatch, tmp_path):
    from calcio_edge.cli import load_dotenv

    env = tmp_path / ".env"
    env.write_text("# 注释\nCE_TEST_A=abc\nCE_TEST_B=  # 空值跳过\nCE_TEST_C='q' # 行尾注释\nCE_TEST_D=keep\n", encoding="utf-8")
    monkeypatch.delenv("CALCIO_EDGE_NO_DOTENV")
    for k in ("CE_TEST_A", "CE_TEST_B", "CE_TEST_C"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CE_TEST_D", "already")
    load_dotenv(str(env))
    import os

    assert os.environ["CE_TEST_A"] == "abc" and "CE_TEST_B" not in os.environ
    assert os.environ["CE_TEST_C"] == "q" and os.environ["CE_TEST_D"] == "already"  # 已有的环境变量不覆盖
    for k in ("CE_TEST_A", "CE_TEST_C"):
        monkeypatch.delenv(k)


def test_market_source_skips_illiquid_exchange_rows():
    """交易所开盘价没人挂单（倒数之和远大于 1）时改用下一个来源。"""
    import numpy as np
    import pandas as pd

    from calcio_edge.backtest.real import MARKET_SOURCES, _cols

    df = pd.DataFrame({
        "bfe_h": [2.50, 1.30], "bfe_d": [3.40, 2.20], "bfe_a": [3.10, 1.80],   # 第二行倒数之和 ≈ 1.68
        "avg_h": [2.40, 2.30], "avg_d": [3.20, 3.30], "avg_a": [2.90, 3.10],
    })
    o, src = _cols(df, MARKET_SOURCES["o_open"])
    assert list(src) == ["betfair", "average"]
    assert np.allclose(o[1], [2.30, 3.30, 3.10])


def test_cli_scan_pricing_modes(data_dir, tmp_path, monkeypatch, capsys):
    """默认 = 自己的模型（+ 校准文件）和 Polymarket 卖价比；combo 需要 pm-backtest 生成的系数；market / blend 才读博彩赔率。"""
    import json

    import pytest

    from calcio_edge.data import odds_api, polymarket
    from calcio_edge.live import scanner

    calls, seen = [], {}
    monkeypatch.setattr(polymarket, "get_sports", lambda: [])
    monkeypatch.setattr(polymarket, "series_ids_from_sports", lambda s: {"serie_a": "1", "serie_b": "2"})
    monkeypatch.setattr(polymarket, "list_events", lambda **k: [])
    monkeypatch.setattr(odds_api, "fetch_odds", lambda lg, key: (calls.append(lg), ([], {}))[1])
    real_scan = scanner.scan

    def spy(history, pm_events, book_fn=None, odds_events=None, cfg=None, fit=None, now=None, adjust=None):
        seen.update(history=history is not None, odds=odds_events, cfg=cfg, fit=fit)
        return real_scan(history, pm_events, book_fn, odds_events, cfg, fit, now, adjust)

    monkeypatch.setattr(scanner, "scan", spy)
    monkeypatch.setenv("ODDS_API_KEY", "test")
    common = ["--data", str(data_dir), "--gamma-quotes", "--log", str(tmp_path / "s.csv")]
    # 没有融合系数：combo 模式拒绝运行（不会悄悄换成别的规则）
    with pytest.raises(SystemExit):
        cli_main(["scan", "--pricing", "combo", "--combo", str(tmp_path / "none.json"), *common])
    combo = {"2": {"serie_a": {"1x2": {"c": 0.0, "a": 1.0, "b": 0.1, "b_se": 0.2, "n": 300}}}}
    (tmp_path / "combo.json").write_text(json.dumps({"combo": combo}), "utf-8")
    tilt_a = {"c00": -0.2, "cd": 0.1, "cdc": 0.3, "c1": 0.2}
    calib = {"serie_a": {"beta": 0.3, "k": 0.6, "theta": 0.02, "n": 500, "week_start": "2026-12-07", "tilt": tilt_a},
             "serie_b": {"beta": 0.2, "k": 0.4, "theta": 0.04, "n": 500, "week_start": "2026-12-07"}}
    (tmp_path / "calib.json").write_text(json.dumps({"params": calib}), "utf-8")
    # 默认：挑剔规则（模型 + 校准文件 + 比分形状修正；不做大小球；门槛 4%；模型胜率 30%–70%；开赛前 1–3 小时才下单）
    cli_main(["scan", "--calib", str(tmp_path / "calib.json"), *common])
    assert calls == [] and seen["history"] and seen["odds"] == {} and seen["cfg"].combo is None
    assert seen["cfg"].rules["serie_a"].edge_min == 0.04 and seen["cfg"].rules["serie_b"].edge_min == 0.04
    assert seen["cfg"].edge_max == 0.12 and seen["cfg"].fair_band == (0.30, 0.70)
    assert seen["cfg"].kinds == ("1x2", "btts", "spread", "team_total") and seen["cfg"].act_hours == (1.0, 3.0)
    assert seen["cfg"].tilt == {"serie_a": tilt_a}
    # 全部放开 = 以前的宽松规则
    cli_main(["scan", "--calib", str(tmp_path / "calib.json"), "--prob-band", "all", "--kinds", "all", "--act-window", "all",
              "--no-tilt", "--edge-a", "0.03", "--edge-b", "0.05", *common])
    assert seen["cfg"].fair_band == (0.08, 0.92) and seen["cfg"].kinds is None and seen["cfg"].act_hours is None
    assert seen["cfg"].tilt == {} and seen["cfg"].rules["serie_b"].edge_min == 0.05
    cli_main(["scan", "--calib", str(tmp_path / "calib.json"), "--kinds", "1x2,btts", "--prob-band", "0.35,0.65", *common])
    assert seen["cfg"].kinds == ("1x2", "btts") and seen["cfg"].fair_band == (0.35, 0.65)
    with pytest.raises(SystemExit):
        cli_main(["scan", "--kinds", "corners", *common])
    cli_main(["scan", "--pricing", "combo", "--combo", str(tmp_path / "combo.json"), "--calib", str(tmp_path / "calib.json"), *common])
    assert calls == [] and seen["history"] and seen["odds"] == {}
    assert seen["cfg"].combo == combo and seen["cfg"].w_model == 0.0 and seen["cfg"].model_only_extra_edge == 0.0
    assert seen["cfg"].rules["serie_a"].edge_min == 0.02 and seen["cfg"].rules["serie_b"].edge_min == 0.02
    assert seen["fit"].stretch == {"serie_a": 0.3, "serie_b": 0.2} and seen["fit"].level_from_goals
    assert seen["cfg"].draw_theta == {"serie_a": 0.02, "serie_b": 0.04} and seen["cfg"].total_shrink["serie_b"] == 0.4
    assert seen["fit"].half_life_days == 60.0 and seen["fit"].mkt_weight == 0.8  # 扫描默认用推荐参数
    assert "不读博彩赔率" in capsys.readouterr().out
    # 不用校准文件：旧的固定 θ / k、不拉伸
    cli_main(["scan", "--pricing", "model", "--no-calib", *common])
    assert seen["cfg"].combo is None and not seen["fit"].stretch
    assert seen["cfg"].rules["serie_b"].allow_taker and seen["cfg"].rules["serie_b"].edge_min == 0.04
    assert seen["cfg"].draw_theta == {"serie_a": 0.025, "serie_b": 0.045}
    cli_main(["scan", "--pricing", "blend", "--maker-only-b", "--no-calib", *common])
    assert calls == ["serie_a", "serie_b"] and seen["cfg"].w_model == 0.5
    assert not seen["cfg"].rules["serie_b"].allow_taker


def test_polymarket_side_of_milan_derby():
    """国米全名里含 'Milano'：让球、单队大小的球队要先按完全相同的名字认。"""
    from calcio_edge.data.polymarket import AWAY, HOME, _side_of

    assert _side_of("FC Internazionale Milano", "AC Milan", "FC Internazionale Milano") == AWAY
    assert _side_of("AC Milan", "AC Milan", "FC Internazionale Milano") == HOME
    assert _side_of("Milan", "FC Internazionale Milano", "AC Milan") == AWAY
    assert _side_of("Como", "Como 1907", "Cagliari Calcio") == HOME
