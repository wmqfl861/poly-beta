"""端到端演示（模拟数据，无需联网）：

1. 模拟 3 个赛季的联赛 → 2. 滚动回测（纯进球 vs 进球+xG 混合）→ 3. 单场五类盘口定价
4. 从带水的博彩赔率反推 λ、μ 并与模型融合 → 5. 伤停与红牌调整 → 6. 与 Polymarket 报价比价 + 组合 Kelly

运行：python examples/demo_synthetic.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calcio_edge.backtest.metrics import outcome_index, rps  # noqa: E402
from calcio_edge.backtest.walkforward import summarize, walk_forward  # noqa: E402
from calcio_edge.model.adjustments import PlayerAvail, availability_dlog, red_card_probability  # noqa: E402
from calcio_edge.model.dixon_coles import fit_dixon_coles  # noqa: E402
from calcio_edge.model.market_implied import implied_rates_from_odds  # noqa: E402
from calcio_edge.model.markets import HOME, Market, fair_value  # noqa: E402
from calcio_edge.model.simulate import simulate_league  # noqa: E402
from calcio_edge.pricing import MatchInputs, price_match, recommend  # noqa: E402

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
rng = np.random.default_rng(11)

print("=" * 70)
print("1. 模拟联赛：20 队 × 3 赛季，真实参数已知")
df = simulate_league(n_teams=20, n_seasons=3, seed=7)
print(f"   比赛数 {len(df)}，场均进球 {(df.hg + df.ag).mean():.2f}，平局率 {(df.hg == df.ag).mean():.1%}")

print("=" * 70)
print("2. 滚动回测（第 3 赛季下半程，每周重拟合）")
start = df[df.season == 2].date.sort_values().iloc[190]
test = df[df.date >= start]
oracle = rps(test[["true_ph", "true_pd", "true_pa"]].to_numpy(), outcome_index(test.hg, test.ag)).mean()
for label, kw in [("纯进球", {"xg_weight": 0.0}), ("进球+xG 各半", {"xg_weight": 0.5})]:
    s = summarize(walk_forward(df, start, 7, {"half_life_days": 240, **kw}))
    print(f"   {label:<10} RPS={s['rps_1x2']:.4f}  对数损失={s['logloss_1x2']:.4f}  大2.5 Brier={s['brier_over25']:.4f}")
print(f"   真实概率(理论下限) RPS={oracle:.4f}")

print("=" * 70)
print("3. 单场定价：用最新数据拟合，给下一场比赛出五类盘口公允价")
last_date = df.date.max()
model = fit_dixon_coles(df, ref_date=last_date + pd.Timedelta(days=1), half_life_days=240, xg_weight=0.5)
fx = df[df.date == last_date].iloc[0]
home, away = fx.home, fx.away
lam_m, mu_m = model.rates(home, away)
print(f"   {home} vs {away}：模型 λ={lam_m:.2f} μ={mu_m:.2f}，ρ={model.league_rho():.3f}，主场优势 γ={model.home_adv[0]:.3f}")

print("=" * 70)
print("4. 市场先验：从带 4% 抽水的“Pinnacle 赔率”反推 λ、μ，再与模型融合")
true_P_board = price_match(MatchInputs(home, away, (fx.true_lam, fx.true_mu), rho=-0.08))[1]
ph, pdr, pa = (true_P_board.loc[k, "YES公允价"] for k in (0, 1, 2))
p_over = fair_value(price_match(MatchInputs(home, away, (fx.true_lam, fx.true_mu), rho=-0.08))[0], Market("total", 2.5))
odds_1x2 = tuple(1 / (np.array([ph, pdr, pa]) * 1.04))
odds_ou = tuple(1 / (np.array([p_over, 1 - p_over]) * 1.04))
imp = implied_rates_from_odds(odds_1x2, odds_ou, rho=-0.08)
print(f"   博彩赔率 1X2={np.round(odds_1x2, 2)}  大小2.5={np.round(odds_ou, 2)}")
print(f"   反推 λ={imp['lam']:.3f} μ={imp['mu']:.3f}（真实 λ={fx.true_lam:.3f} μ={fx.true_mu:.3f}）")

print("=" * 70)
print("5. 新闻与红牌：主队头号前锋赛前 2 小时确认缺阵（市场快照之后的新消息）；客队红牌倾向高")
squad = [
    PlayerAvail("前锋A", "FW", 0.55, 0.05, p_start=0.0),  # LLM 读新闻 + 官方首发：缺阵
    PlayerAvail("前锋B", "FW", 0.30, 0.05, p_start=1.0),
    PlayerAvail("中场C", "MF", 0.20, 0.25, p_start=1.0),
    PlayerAvail("后卫D", "DF", 0.05, 0.45, p_start=1.0),
    PlayerAvail("门将E", "GK", 0.00, 0.60, p_start=1.0),
]
ref_att = sum(p.att_value for p in squad) * 0.97  # 评分窗口里的“平均可用”阵容
ref_def = sum(p.def_value for p in squad) * 0.97
d_home_att, d_away_att = availability_dlog(squad, ref_att, ref_def)
p_red_home = red_card_probability(3, 30, 8, 40, league_rate_per_team=0.11)
p_red_away = red_card_probability(9, 30, 8, 40, league_rate_per_team=0.11)
print(f"   主队进球率调整 Δlog={d_home_att:+.3f}，客队 Δlog={d_away_att:+.3f}；红牌概率 主 {p_red_home:.1%} 客 {p_red_away:.1%}")
x = MatchInputs(
    home, away, (lam_m, mu_m), market_rates=(imp["lam"], imp["mu"]), w_model=0.3,
    news_dlog=(d_home_att, d_away_att), rho=-0.08, p_red_home=p_red_home, p_red_away=p_red_away,
)
P, board, rates = price_match(x)
print(f"   最终 λ={rates['lam']:.3f} μ={rates['mu']:.3f}")
show = board[board["盘口"].str.contains("胜|平局|让球 .* -1.5|大2.5|大1.5|双方")]
print(show[["盘口", "YES公允价", "NO公允价", "YES公允赔率"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("=" * 70)
print("6. 与 Polymarket 卖一价比较（模拟报价：市场还没消化缺阵消息）+ 组合 Kelly，资金 1000 USDC")
P_stale = price_match(MatchInputs(home, away, (imp["lam"], imp["mu"]), rho=-0.08))[0]
quotes = []
for m in [Market("home_win"), Market("draw"), Market("away_win"), Market("total", 2.5), Market("btts"),
          Market("spread", -1.5, HOME), Market("team_total", 1.5, HOME)]:
    stale = fair_value(P_stale, m)
    for side, f in (("yes", stale), ("no", 1 - stale)):
        ask = float(np.clip(round(f + 0.01 + rng.normal(0, 0.006), 2), 0.01, 0.99))
        quotes.append({"market": m, "side": side, "ask": ask, "ask_size": 2000.0})
table, res = recommend(P, quotes, bankroll=1000, home=home, away=away, min_edge=0.02)
print(table.sort_values("优势", ascending=False).head(8).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
if res:
    print(f"   组合期望收益 {res['expected_return']:+.4f}（占资金），亏损概率 {res['prob_loss']:.1%}，最坏情况 {res['worst_case']:+.3f}")
