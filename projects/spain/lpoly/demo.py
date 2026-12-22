"""离线演示（不联网、不需要任何 key）：模拟数据跑通全流程。

模型拟合 → AI 新闻抽取（用模拟大模型，含一条会被证据校验拦下的“幻觉”）→ 聚合缺阵概率 → 调整 λ
→ 比分矩阵 → 生成仿 Polymarket 盘口 → 映射 → 价值判断 → 同场联合 Kelly → 报告。
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .betting.decide import apply_day_cap, evaluate, size_match
from .model.adjustments import TeamContext, adjust_lambdas, red_card_rates
from .model.dixon_coles import fit_dc
from .model.markets import market_table
from .model.score_matrix import score_matrix
from .model import player_impact as PI
from .news.aggregate import player_availability, team_event_effect
from .news.extract import Extractor
from .news.sources import Article
from .poly.mapping import map_market
from .report import write_report
from .storage import Store
from .teams import TeamRegistry

UTC = timezone.utc
TEAMS = ["Real Madrid", "Barcelona", "Atletico Madrid", "Athletic Club", "Real Sociedad", "Real Betis", "Villarreal",
         "Sevilla", "Valencia", "Celta Vigo", "Osasuna", "Getafe", "Rayo Vallecano", "Espanyol", "Alaves", "Elche",
         "Levante", "Racing Santander", "Deportivo La Coruna", "Malaga"]


class MockLLM:
    """按固定剧本返回 JSON 的假大模型。真实使用时换成 LLMClient。"""

    def available(self) -> bool:
        return True

    def chat_json(self, system: str, user: str, cache: bool = True):
        ids = [ln.split("article_id: ")[1].split(" |")[0] for ln in user.splitlines() if ln.startswith("### article_id:")]
        facts, events = [], []
        if "Isco" in user:
            facts.append({"article_id": ids[0], "team": "Real Betis", "player": "Isco", "status": "out",
                          "reason": "injury", "role": "key", "expected_return": None, "applies_to_next_match": True,
                          "confidence": 0.9, "evidence": "no podrá contar con Isco, que sufre una lesión muscular"})
            # 原文里没有的“证据”——应被校验拦下
            facts.append({"article_id": ids[0], "team": "Real Betis", "player": "Fornals", "status": "out",
                          "reason": "illness", "role": "starter", "applies_to_next_match": True,
                          "confidence": 0.8, "evidence": "Fornals también es baja por gripe"})
        if "continuidad" in user:
            events.append({"article_id": ids[-1], "team": "Sevilla", "type": "coach_under_pressure",
                           "direction": "negative", "magnitude": "medium", "confidence": 0.8,
                           "evidence": "la continuidad del entrenador está en el aire"})
        return {"facts": facts, "team_events": events}, "mock:demo"


def simulate(rng: np.random.Generator, seasons=(2023, 2024, 2025), partial: int = 15):
    att = dict(zip(TEAMS, np.sort(rng.normal(0, 0.28, len(TEAMS)))[::-1]))
    de = dict(zip(TEAMS, np.sort(rng.normal(0, 0.22, len(TEAMS)))[::-1]))
    rows = []
    for s in list(seasons) + [2026]:
        start = pd.Timestamp(f"{s}-08-15")
        pairs = [(h, a) for h in TEAMS for a in TEAMS if h != a]
        rng.shuffle(pairs)
        if s == 2026:
            pairs = pairs[: partial * 10]
        for k, (h, a) in enumerate(pairs):
            lh = math.exp(0.12 + 0.25 + att[h] - de[a])
            la = math.exp(0.12 + att[a] - de[h])
            M = score_matrix(lh, la, -0.08)
            x, y = divmod(int(rng.choice(M.size, p=M.ravel())), M.shape[1])
            date = start + pd.Timedelta(days=int(k * 280 / len(pairs)))
            rows.append({"div": "SP1", "season": s, "date": date, "home": h, "away": a, "hg": x, "ag": y,
                         "h_red": float(rng.random() < 0.08), "a_red": float(rng.random() < 0.10)})
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df, att, de


def fake_markets(home: str, away: str, M: np.ndarray, rng: np.random.Generator, tok: list[int]) -> tuple[list[dict], dict]:
    """生成仿 Polymarket 的盘口和订单簿：价格 = 模型概率 + 噪声（部分故意错价）。"""
    t = market_table(M)
    markets, books = [], {}

    def mk(question, mtype, outcomes, probs, line=None, git=""):
        ids = []
        for p in probs:
            tok[0] += 1
            tid = f"demo{tok[0]}"
            ids.append(tid)
            fair = min(max(p + rng.normal(0, 0.035), 0.03), 0.97)
            ask = round(min(fair + 0.01, 0.99), 2)
            books[tid] = {"asks": [(ask, 400.0), (round(ask + 0.02, 2), 800.0)],
                          "bids": [(round(ask - 0.02, 2), 500.0)], "tick": 0.01, "min_size": 5}
        markets.append({"question": question, "groupItemTitle": git, "sportsMarketType": mtype, "line": line,
                        "outcomes": json.dumps(outcomes), "clobTokenIds": json.dumps(ids), "active": True,
                        "closed": False, "acceptingOrders": True, "feesEnabled": True,
                        "feeSchedule": {"rate": 0.05, "exponent": 1}, "orderPriceMinTickSize": 0.01,
                        "orderMinSize": 5})

    mk(f"Will {home} win?", "moneyline", ["Yes", "No"], [t["home"], 1 - t["home"]])
    mk(f"Will {home} vs. {away} end in a draw?", "moneyline", ["Yes", "No"], [t["draw"], 1 - t["draw"]])
    mk(f"Will {away} win?", "moneyline", ["Yes", "No"], [t["away"], 1 - t["away"]])
    mk(f"{home} vs. {away}: O/U 2.5", "totals", ["Over", "Under"], [t["over_2.5"], 1 - t["over_2.5"]], 2.5)
    mk(f"Spread: {home} (-1.5)", "spreads", [home, away], [t["home_spread_-1.5"], 1 - t["home_spread_-1.5"]], -1.5)
    mk(f"{home} Team Total: O/U 1.5", "soccer_home_team_totals", ["Over", "Under"],
       [t["home_over_1.5"], 1 - t["home_over_1.5"]], 1.5)
    mk("Both Teams to Score?", "both_teams_to_score", ["Yes", "No"], [t["btts"], 1 - t["btts"]])
    return markets, books


def run_demo(cfg: dict, out_dir: str = "reports") -> Path:
    rng = np.random.default_rng(2026)
    reg = TeamRegistry()
    data_dir = Path(cfg["paths"]["data_dir"])
    db = data_dir / "demo.sqlite"
    if db.exists():
        db.unlink()
    store = Store(db)
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)

    # 1) 模拟历史并拟合
    results, _, _ = simulate(rng)
    mc = cfg["model"]
    model = fit_dc(results, pd.Timestamp(now.date()), "SP1", half_life_days=mc["half_life_days"],
                   ridge=mc["ridge"], fit_rho=True, window_days=mc["window_days"])
    print(f"[1] 模型拟合完成：{model.meta['n_matches']} 场，主场优势 {model.home_adv:.3f}，ρ={model.rho:.3f}")

    fixtures = [("Real Betis", "Sevilla"), ("Real Madrid", "Getafe"), ("Barcelona", "Atletico Madrid"),
                ("Racing Santander", "Valencia"), ("Malaga", "Osasuna")]

    # 2) AI 新闻抽取（模拟大模型）
    arts = {
        "Real Betis": [Article(url="https://www.marca.com/futbol/betis/demo-isco.html",
                               title="Isco, baja para el derbi ante el Sevilla",
                               summary="El Betis no podrá contar con Isco, que sufre una lesión muscular y es baja para el domingo.",
                               published=now - timedelta(hours=5), domain="marca.com", teams=["Real Betis"])],
        "Sevilla": [Article(url="https://as.com/futbol/sevilla/demo-entrenador.html",
                            title="El Sevilla llega al derbi con dudas en el banquillo",
                            summary="Tras tres derrotas seguidas, la continuidad del entrenador está en el aire.",
                            published=now - timedelta(hours=8), domain="as.com", teams=["Sevilla"])],
    }
    tier = lambda d: 0.8 if d in ("marca.com", "as.com") else 0.5
    ex = Extractor(MockLLM(), store, reg, tier)
    for team, opp in (("Real Betis", "Sevilla"), ("Sevilla", "Real Betis")):
        st = ex.run_team(team, opp, "Real Betis vs Sevilla (LaLiga)", arts[team])
        print(f"[2] 新闻抽取 {team}：{st}")
    rows = store.query("SELECT player, status, verified, evidence FROM facts")
    for r in rows:
        print(f"    事实：{r['player']} {r['status']} 证据核对={'通过' if r['verified'] else '未通过（丢弃）'}")

    # 3) 调整层：球员重要度（演示用的简表）+ 缺阵概率 + 红牌率 + 新闻事件
    betis_table = PI._shares(pd.DataFrame({
        "player": ["Isco", "Fornals", "Lo Celso", "Bakambu", "Rui Silva", "Natan", "Bellerín", "Johnny", "Ezzalzouli",
                   "Abde", "Ricardo Rodríguez"],
        "pos": ["M", "M", "M", "F", "GK", "D", "D", "M", "F", "F", "D"],
        "minutes_share": [0.85, 0.8, 0.6, 0.55, 0.95, 0.85, 0.7, 0.75, 0.6, 0.5, 0.8]}),
        cfg["adjustments"]["position_att_weight"], cfg["adjustments"]["position_def_weight"],
        pd.Series([2.0, 1.1, 1.3, 1.6, 0.1, 0.3, 0.6, 0.6, 1.2, 1.1, 0.4]))
    reds, qbar = red_card_rates(results, now, cfg["adjustments"]["red_card"]["shrink_matches"])
    adj_cfg = {**cfg["adjustments"], "red_card": {**cfg["adjustments"]["red_card"], "league_rate": qbar}}
    preds = []
    for i, (h, a) in enumerate(fixtures):
        kickoff = now + timedelta(days=1 + i % 3, hours=3)
        ctx = {}
        for team in (h, a):
            missing = []
            for av in player_availability(store, team, now, cfg["adjustments"]["status_p_out"]):
                hit = PI.lookup(betis_table if team == "Real Betis" else None, av["player"])
                share = cfg["adjustments"]["role_share"].get(av["role"], 0.06)
                missing.append({**av, "att_imp": hit["att_imp"] if hit else share,
                                "def_imp": hit["def_imp"] if hit else share * 0.7})
            eff, evs = team_event_effect(store, team, now, cfg["adjustments"]["team_event_effects"])
            ctx[team] = TeamContext(team, missing=missing, red_q=reds.get(team, qbar), rest_days=4.0 + (i % 2),
                                    event_effect=eff, events=evs)
        lh0, la0 = model.lambdas(h, a)
        lh, la, parts = adjust_lambdas(lh0, la0, ctx[h], ctx[a], adj_cfg)
        M = score_matrix(lh, la, model.rho, model.draw_infl)
        preds.append({"match_key": f"{kickoff:%Y-%m-%d}|{h}|{a}", "div": "SP1", "kickoff": kickoff.isoformat(),
                      "home": h, "away": a, "lh_base": lh0, "la_base": la0, "lh": lh, "la": la, "parts": parts,
                      "table": market_table(M), "M": M, "home_missing": ctx[h].missing,
                      "away_missing": ctx[a].missing, "lineup_confirmed": False})
        if h == "Real Betis":
            print(f"[3] {h} vs {a}：λ 主 {lh0:.2f}→{lh:.2f}，λ 客 {la0:.2f}→{la:.2f}；"
                  f"分项 {json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in parts.items()}, ensure_ascii=False)}")

    # 4) 仿 Polymarket 盘口 → 映射 → 价值判断 → 仓位
    tok = [0]
    bet_cfg = cfg["betting"]
    cands_all, skipped, rejected = [], [], []
    for p in preds:
        markets, books = fake_markets(p["home"], p["away"], p["M"], rng, tok)
        outs = []
        for m in markets:
            o, why = map_market(m, p["home"], p["away"], reg, bet_cfg["fee_rate_default"])
            if why:
                skipped.append({"match": p["match_key"], "question": m["question"], "reason": why})
            outs += o
        c, rej = evaluate(p, p["M"], outs, books, bet_cfg, minutes_to_kickoff=60.0)
        rejected += rej
        cands_all += size_match(p["M"], c, bet_cfg["bankroll"], bet_cfg)
    cands_all = apply_day_cap(cands_all, bet_cfg["bankroll"], bet_cfg)
    print(f"[4] 盘口映射成功 {tok[0] - len(skipped) * 2} 个代币，跳过 {len(skipped)} 个盘口；"
          f"达到门槛的下注 {len(cands_all)} 笔，共 {sum(c.stake for c in cands_all):.2f} USDC")
    for c in cands_all:
        print(f"    {c.home} vs {c.away} | {c.label} | {'挂单' if c.maker else '吃单'} @ {c.price:.3f} "
              f"| 模型 {c.q:.3f} | EV {c.ev:+.1%} | {c.stake:.2f} USDC")
    scan = {"candidates": cands_all, "rejected": rejected, "skipped": skipped, "unmatched": [], "placed": [],
            "bankroll": bet_cfg["bankroll"], "n_games": len(preds)}
    path = write_report(preds, scan, out_dir, cfg.get("display_tz", "Asia/Shanghai"), title="离线演示（模拟数据）")
    print(f"[5] 报告：{path}")
    return path
