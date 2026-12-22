"""模型 vs Polymarket 历史回测：用合成赛事和价格历史跑通（不联网）。"""
import json

import pandas as pd

from calcio_edge.backtest.pm_backtest import PMBacktestConfig, mark_executable, run_pm_backtest, summarize, token_table
from calcio_edge.backtest.pm_history import price_at
from calcio_edge.backtest.real import FitParams


def _event(home, away, ko, win_home: bool):
    def m(q, sel, yes, no, won):
        return {"question": q, "sportsMarketType": "moneyline", "outcomes": '["Yes", "No"]',
                "clobTokenIds": json.dumps([yes, no]), "outcomePrices": json.dumps(["1", "0"] if won else ["0", "1"]),
                "marketMetadata": json.dumps({"opticOddsSelectionLine": sel}), "gameStartTime": ko,
                "conditionId": "c" + yes, "feeSchedule": json.dumps({"rate": 0.05})}
    return {"title": f"{home} vs. {away}", "slug": f"sea-x-y-{ko[:10]}", "markets": [
        m(f"Will {home} win on {ko[:10]}?", "home", "h1", "h0", win_home),
        m(f"Will {home} vs. {away} end in a draw?", "draw", "d1", "d0", False),
        m(f"Will {away} win on {ko[:10]}?", "away", "a1", "a0", not win_home)]}


def test_price_at_takes_latest_not_too_old():
    pts = [(100, 0.4), (3700, 0.5), (7300, 0.6)]
    assert price_at(pts, 7300) == 0.6 and price_at(pts, 7299) == 0.5
    assert price_at(pts, 7300 + 4 * 3600) is None  # 超过 3 小时没有新价格
    assert price_at(pts, 50) is None and price_at(None, 50) is None


def test_pm_backtest_end_to_end(history):
    teams = history[history["league"] == "serie_a"]
    home, away = teams["home"].iloc[-1], teams["away"].iloc[-1]
    ko = (teams["date"].max() + pd.Timedelta(days=10)).strftime("%Y-%m-%dT18:00:00Z")
    ev = _event(home, away, ko, win_home=False)
    tok = token_table({"serie_a": [ev]})
    assert tok["h0"]["is_no"] and tok["a1"]["yes_result"] == 1.0 and tok["a1"]["kind"] == "1x2"
    t_ko = int(pd.Timestamp(ko).timestamp())
    pts = lambda p: [(t_ko - 30 * 3600 + k * 3600, p) for k in range(30)]  # noqa: E731
    # 合成数据里模型给客胜约 0.62：把客胜价格压到比它低 8 个百分点，一定会买（优势 > 3%、< 12% 的上限）
    fair_away = 0.62
    gap = 0.08
    hist = {"h1": pts(0.95 - fair_away), "d1": pts(0.30), "a1": pts(round(fair_away - gap, 2))}
    b = run_pm_backtest(history, {"serie_a": [ev]}, hist, FitParams(60, 0.7, 1.2, None, 0.0),
                        PMBacktestConfig(hours_before=24, shrink=(1.0, 1.0)), log=None)
    ab = b[(b["盘口"] == f"{away} 胜") & (b["方向"] == "YES")]
    assert len(ab) == 1
    r = ab.iloc[0]
    mid = round(fair_away - gap, 2)
    assert abs(r["含费成本"] - (mid + 0.005 + 0.05 * (mid + 0.005) * (1 - mid - 0.005))) < 0.01  # 中间价 + 半个价差 + 手续费
    assert r["结算"] == 1.0 and abs(r["盈亏"] - (r["份数"] - r["金额"])) < 1e-9
    assert summarize(b)["注数"].iloc[0] == len(b)
    # 决策之前 3 小时内有一笔不高于买入成本的成交 → 买得到；没有成交 → 买不到
    dec = t_ko - 24 * 3600
    m = mark_executable(b, {"ca1": [(dec - 600, "a1", mid, 50.0)]}, 24)
    assert bool(m.loc[ab.index[0], "有真实成交"])
    assert not mark_executable(b, {}, 24)["有真实成交"].any()
    # 决策之后的成交默认不算（和结果相关）；after_hours 打开才算
    late = {"ca1": [(dec + 600, "a1", mid, 50.0)]}
    assert not bool(mark_executable(b, late, 24).loc[ab.index[0], "有真实成交"])
    assert bool(mark_executable(b, late, 24, after_hours=3.0).loc[ab.index[0], "有真实成交"])
    # 优势超过上限（价格比模型低 25 个点）：不买
    far = {**hist, "a1": pts(round(fair_away - 0.25, 2))}
    b2 = run_pm_backtest(history, {"serie_a": [ev]}, far, FitParams(60, 0.7, 1.2, None, 0.0),
                         PMBacktestConfig(hours_before=24, shrink=(1.0, 1.0)), log=None)
    assert b2.empty or not ((b2["盘口"] == f"{away} 胜") & (b2["方向"] == "YES")).any()


def test_pm_backtest_market_only_prices_from_bookmaker_odds():
    """不用自己的模型、只用博彩赔率（例如 football-data 里的 Pinnacle）反推比分矩阵定价（examples/pinnacle_vs_pm 用）。"""
    from calcio_edge.backtest.pm_backtest import scan_days, settle

    ko = "2026-03-01T18:00:00Z"
    ev = _event("Milan", "Inter", ko, win_home=False)
    t_ko = int(pd.Timestamp(ko).timestamp())
    pts = lambda p: [(t_ko - 30 * 3600 + k * 3600, p) for k in range(30)]  # noqa: E731
    hist = {"h1": pts(0.27), "d1": pts(0.27), "a1": pts(0.38)}
    odds_ev = {"home_team": "Milan", "away_team": "Inter", "bookmakers": [{"key": "pinnacle", "markets": [
        {"key": "h2h", "outcomes": [{"name": "Milan", "price": 3.6}, {"name": "Draw", "price": 3.6},
                                    {"name": "Inter", "price": 2.05}]}]}]}
    cfg = PMBacktestConfig(hours_before=24, edge_a=0.04, edge_b=0.04)
    day = pd.Timestamp("2026-02-28")
    sig = scan_days(None, {"serie_a": [ev]}, hist, FitParams(), cfg, log=None, odds_by_day={day: {"serie_a": [odds_ev]}},
                    market_only=True)
    b = settle(sig, token_table({"serie_a": [ev]}), hist, cfg)
    away = b[(b["盘口"] == "Inter 胜") & (b["方向"] == "YES")]
    assert len(away) == 1 and abs(away["公允价"].iloc[0] - 0.467) < 0.01  # 去水后的 Pinnacle 客胜概率
    assert sig["定价来源"].str.contains("pinnacle").all() and away["结算"].iloc[0] == 1.0
    # 没有赔率的比赛：只用赔率定价时跳过
    assert scan_days(None, {"serie_a": [ev]}, hist, FitParams(), cfg, log=None, odds_by_day={}, market_only=True).empty
