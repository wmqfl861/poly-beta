"""离线演示（不需要网络和任何 key）：

1. 模拟一个 20 队联赛两个半赛季（含 xG、红黄牌、裁判）；
2. 拟合 Dixon–Coles 与红牌模型；
3. 构造一场比赛的 Polymarket 事件（胜平负、让球、大小球、单队大小球、双进）和订单簿；
4. 加入一条伤病（主力前锋缺阵）和一条新闻事件（预计轮换）；
5. 输出五类盘口的模型概率、边际和联合凯利仓位。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from engpoly.ai.aggregator import TeamNews
from engpoly.betting.planner import evaluate_game, plan_orders
from engpoly.config import load_settings
from engpoly.data.polymarket import assign_selections, group_games, parse_book
from engpoly.model.availability import PlayerAvail
from engpoly.model.discipline import fit_card_model
from engpoly.model.dixon_coles import fit_dixon_coles, simulate_league
from engpoly.model.markets import prob
from engpoly.model.pipeline import MatchInputs, forecast_match
from engpoly.model.score_matrix import dc_matrix
from engpoly.utils.teams import TeamResolver

TEAMS = ["Northbridge", "Eastvale", "Southport Rovers", "Westfield", "Kingsmoor", "Ashford Town", "Brookhaven",
         "Castleton", "Dunmore", "Elmstead", "Fairhaven", "Glenwood", "Harrowgate", "Ironbridge", "Juniper Park",
         "Kestrel City", "Larkspur", "Millbrook", "Northam", "Oakridge"]


def _fake_event(home: str, away: str, kickoff: str, fair: dict[str, float]) -> tuple[list[dict], dict[str, dict]]:
    """生成 Gamma 风格的两个事件（主事件 + more-markets）和对应订单簿。fair 是“市场”的公允价。"""
    rng = np.random.default_rng(11)
    books: dict[str, dict] = {}
    tok = iter(range(10_000, 99_999))

    def mk(question, git, smt, outcomes, ps, line=None, neg=False):
        ids = [str(next(tok)) for _ in outcomes]
        for tid, p in zip(ids, ps):
            mid = float(np.clip(p + rng.normal(0, 0.02), 0.02, 0.98))  # Polymarket 价格带一点噪声
            bid, ask = round(mid - 0.01, 2), round(mid + 0.01, 2)
            books[tid] = {"asset_id": tid, "bids": [{"price": str(bid), "size": "400"}, {"price": str(round(bid - 0.01, 2)), "size": "800"}],
                          "asks": [{"price": str(ask), "size": "300"}, {"price": str(round(ask + 0.01, 2)), "size": "900"}],
                          "tick_size": "0.01", "min_order_size": "5", "neg_risk": neg}
        return {"id": ids[0], "question": question, "groupItemTitle": git, "sportsMarketType": smt, "line": line,
                "outcomes": json.dumps(outcomes), "clobTokenIds": json.dumps(ids), "negRisk": neg,
                "gameStartTime": kickoff, "acceptingOrders": True, "conditionId": f"0x{ids[0]}", "version": "v1"}

    date = kickoff[:10]
    slug = f"epl-nor-eas-{date}"
    main = {"id": "1", "slug": slug, "title": f"{home} vs. {away}", "negRisk": True,
            "teams": [{"name": home, "ordering": "home"}, {"name": away, "ordering": "away"}],
            "markets": [
                mk(f"Will {home} win on {date}?", home, "moneyline", ["Yes", "No"], [fair["home"], 1 - fair["home"]], neg=True),
                mk(f"Will {home} vs. {away} end in a draw?", f"Draw ({home} vs. {away})", "moneyline", ["Yes", "No"],
                   [fair["draw"], 1 - fair["draw"]], neg=True),
                mk(f"Will {away} win on {date}?", away, "moneyline", ["Yes", "No"], [fair["away"], 1 - fair["away"]], neg=True),
            ]}
    more_markets = []
    for L in (1.5, 2.5):
        more_markets.append(mk(f"Spread: {home} (-{L})", f"{home} (-{L})", "spreads", [home, away],
                               [fair[f"home_-{L}"], 1 - fair[f"home_-{L}"]], line=-L))
        more_markets.append(mk(f"Spread: {away} (-{L})", f"{away} (-{L})", "spreads", [away, home],
                               [fair[f"away_-{L}"], 1 - fair[f"away_-{L}"]], line=-L))
    for L in (0.5, 1.5, 2.5, 3.5, 4.5):
        more_markets.append(mk(f"{home} vs. {away}: O/U {L}", f"O/U {L}", "totals", ["Over", "Under"],
                               [fair[f"over_{L}"], 1 - fair[f"over_{L}"]], line=L))
    for L in (0.5, 1.5, 2.5):
        more_markets.append(mk(f"{home} Totals: O/U {L}", f"{home} O/U {L}", "team_totals", ["Over", "Under"],
                               [fair[f"home_over_{L}"], 1 - fair[f"home_over_{L}"]], line=L))
    more_markets.append(mk(f"{home} vs. {away}: Both Teams to Score", "Both Teams to Score", "both_teams_to_score",
                           ["Yes", "No"], [fair["btts"], 1 - fair["btts"]]))
    more = {"id": "2", "slug": f"{slug}-more-markets", "title": f"{home} vs. {away} - More Markets", "markets": more_markets}
    return [main, more], books


def run_demo() -> None:
    cfg = load_settings()
    resolver = TeamResolver(extra_aliases={t: t for t in TEAMS})
    print("1) 模拟联赛并拟合模型 …")
    df, truth = simulate_league(TEAMS, seasons=3, seed=5, start="2024-08-10")
    rng = np.random.default_rng(3)
    refs = [f"Referee {k}" for k in range(16)]
    df["referee"] = rng.choice(refs, len(df))
    df["hy"], df["ay"] = rng.poisson(1.7, len(df)), rng.poisson(1.9, len(df))
    df["hr"], df["ar"] = rng.poisson(0.055, len(df)), rng.poisson(0.065, len(df))
    ref = df["date"].max() + pd.Timedelta(days=1)
    dc = fit_dixon_coles(df, ref, "DEMO", half_life_days=240, goals_weight=0.4, ridge=3.0)
    cards = fit_card_model(df, ref, "DEMO")
    print(f"   μ={dc.mu:.3f}  主场优势={dc.home_adv:.3f}  ρ={dc.rho:.3f}  红牌率={cards.red_rate:.3f}/队/场")

    home, away = "Northbridge", "Eastvale"
    kickoff = (ref + pd.Timedelta(days=2)).strftime("%Y-%m-%d") + " 15:00:00+00"
    lh, la = dc.lambdas(home, away)
    # “市场”公允价：用真实参数（模拟里我们知道真相）生成，代表一个比模型更了解情况的市场
    m_fair = dc_matrix(lh * 0.97, la * 1.04, dc.rho, 15)
    from engpoly.model.markets import summary
    fair = summary(m_fair)
    events, raw_books = _fake_event(home, away, kickoff, fair)
    games = group_games(events, "epl", resolver)
    game = games[0]
    assign_selections(game, resolver)
    books = {k: parse_book(v) for k, v in raw_books.items()}
    print(f"2) 解析 Polymarket 事件：{game.title}，{len(game.markets)} 个市场")

    players = [PlayerAvail(name="A. Striker", team=home, position="FWD", xgi90=0.65, minutes_share=0.88,
                           recent_share=0.95, play_prob=0.0, source="demo", note="腿筋伤，缺阵")]
    news = TeamNews(team=away, att_log=float(np.log1p(-0.04)), opp_att_log=float(np.log1p(0.03)),
                    notes=["rotation_expected: 三天后有杯赛半决赛，预计轮换"])
    inp = MatchInputs("EPL", home, away, game.kickoff_utc, referee=refs[0], home_players=players,
                      home_team_xgi=2.3, away_news=news,
                      market={"snapshot_utc": "2026-01-01T00:00:00Z", "p_home": fair["home"], "p_draw": fair["draw"],
                              "p_away": fair["away"], "p_over": fair["over_2.5"], "over_line": 2.5})
    fc = forecast_match(inp, dc, cards, cfg)
    print(f"3) λ：基础 {fc.lam_base[0]:.2f}/{fc.lam_base[1]:.2f} → 调整后 {fc.lam_model[0]:.2f}/{fc.lam_model[1]:.2f}"
          f" → 与庄家融合后 {fc.lam_final[0]:.2f}/{fc.lam_final[1]:.2f}；红牌概率 {fc.p_red[0]:.1%}/{fc.p_red[1]:.1%}")
    for it in fc.items:
        print(f"   调整：{it.team} {it.player} {'本队进攻' if it.target == 'own' else '对手进攻'} {np.expm1(it.delta_log):+.1%}（{it.detail}）")
    for n in fc.notes:
        print(f"   新闻：{n}")

    bet_cfg = dict(cfg.get("betting", {}))
    cands = evaluate_game(game, fc, books, bet_cfg, None, bankroll=1000)
    plans = plan_orders(game, fc, cands, bet_cfg, None, equity=1000)
    print("4) 每个代币的定价（模型 vs 庄家隐含 vs Polymarket）：")
    rows = []
    for c in cands:
        rows.append({"盘口": c.family, "选项": c.outcome.selection.label, "模型": round(c.p, 3),
                     "庄家": None if c.p_book is None else round(c.p_book, 3),
                     "买一": c.q.best_bid, "卖一": c.q.best_ask, "方式": c.order_kind,
                     "边际": None if c.edge is None else round(c.edge, 3)})
    with pd.option_context("display.max_rows", 200, "display.width", 160):
        print(pd.DataFrame(rows).to_string(index=False))
    print("5) 同场联合凯利后的订单计划（资金 1000，已乘 0.25 分数凯利）：")
    if not plans:
        print("   没有满足门槛的盘口")
    for p in plans:
        print(f"   {p.label:<28} {'挂单' if p.post_only else '吃单'} 价格 {p.price:.2f} × {p.size:.2f} 股 = {p.stake_usd:.2f} USDC"
              f"（模型 {p.p_model:.3f}，边际 {p.edge:+.3f}）")
    print("\n演示结束。真实使用：engpoly update → engpoly fit → engpoly odds → engpoly news → engpoly scan")
    _ = prob  # noqa
