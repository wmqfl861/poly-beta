"""离线演示：不联网、不需要任何 key，用合成数据把全流程跑一遍并生成报告。

    python scripts/demo_offline.py

合成内容：一个 18 队联赛 3 个赛季的比赛（含 xG、射门、黄红牌）；下一轮 3 场比赛；
一名主力前锋因伤缺阵（新闻 + 大模型抽取，其中一条「幻觉」事件会被证据校验拒掉）；
一名球员第 5 张黄牌停赛；模拟的 Pinnacle 赔率和 Polymarket 订单簿。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from blpoly.config import load_config  # noqa: E402
from blpoly.features.availability import Absence, Player  # noqa: E402
from blpoly.features.discipline import CardEvent, compute_suspensions  # noqa: E402
from blpoly.model.dixon_coles import fit_dixon_coles  # noqa: E402
from blpoly.model.markets import MarketSpec, one_x_two, price  # noqa: E402
from blpoly.model.score_matrix import score_matrix  # noqa: E402
from blpoly.model.simulate import simulate_league  # noqa: E402
from blpoly.news.extractor import events_to_signals, validate_events  # noqa: E402
from blpoly.news.sources import Article  # noqa: E402
from blpoly.pipeline import (MatchInput, evaluate_tokens, finalize_day, price_match, size_match,  # noqa: E402
                             write_report)
from blpoly.polymarket.clob import Book  # noqa: E402
from blpoly.polymarket.gamma import build_game  # noqa: E402

RNG = np.random.default_rng(2026)


def true_matrix(truth: dict, h: str, a: str) -> np.ndarray:
    i, j = truth["teams"].index(h), truth["teams"].index(a)
    lh = np.exp(truth["mu"] + truth["home_adv"] + truth["attack"][i] - truth["defence"][j])
    la = np.exp(truth["mu"] + truth["attack"][j] - truth["defence"][i])
    return score_matrix(lh, la, truth["rho"])


def fake_pinnacle(m: np.ndarray, margin: float = 0.025) -> dict:
    ph, pdr, pa = one_x_two(m)
    po = price(m, MarketSpec("total_over", 2.5))["p_win"]
    k = 1 + margin
    return {"h": 1 / (ph * k), "d": 1 / (pdr * k), "a": 1 / (pa * k), "total_line": 2.5, "over": 1 / (po * k), "under": 1 / ((1 - po) * k)}


def market_json(mid: str, q: str, smt: str, outcomes: list[str], line: float | None = None, git: str = "") -> dict:
    return {"id": mid, "question": q, "sportsMarketType": smt, "line": line, "groupItemTitle": git,
            "outcomes": json.dumps(outcomes), "clobTokenIds": json.dumps([f"{mid}-0", f"{mid}-1"]),
            "orderPriceMinTickSize": 0.01, "orderMinSize": 5, "feeSchedule": {"rate": 0.05, "exponent": 1}}


def fake_polymarket(h: str, a: str, date: str, m_true: np.ndarray, bias: dict[str, float]) -> tuple[dict, dict, dict[str, Book]]:
    """构造与 Gamma API 同结构的主事件 + more-markets 伴随事件，以及每个代币的订单簿。"""
    slug = f"bun-{h[-2:]}-{a[-2:]}-{date}"
    main = {"slug": slug, "title": f"{h} vs. {a}", "teams": [{"name": h, "ordering": "home"}, {"name": a, "ordering": "away"}],
            "markets": [market_json(f"{slug}-mlh", f"Will {h} win on {date}?", "moneyline", ["Yes", "No"], git=h),
                        market_json(f"{slug}-mld", f"Will {h} vs. {a} end in a draw?", "moneyline", ["Yes", "No"], git="Draw"),
                        market_json(f"{slug}-mla", f"Will {a} win on {date}?", "moneyline", ["Yes", "No"], git=a)]}
    more = {"slug": slug + "-more-markets", "markets": [
        market_json(f"{slug}-sp", f"Spread: {h} (-1.5)", "spreads", [h, a], -1.5),
        market_json(f"{slug}-tot", f"{h} vs. {a}: O/U 2.5", "totals", ["Over", "Under"], 2.5),
        market_json(f"{slug}-btts", f"{h} vs. {a}: Both Teams to Score", "both_teams_to_score", ["Yes", "No"]),
        market_json(f"{slug}-tt", f"{h} vs. {a}: {h} O/U 1.5", "soccer_team_totals", ["Over", "Under"], 1.5)]}
    game = build_game("BL1", main, [more])
    books: dict[str, Book] = {}
    for t in game.tokens:
        if not t.is_first_outcome:
            continue
        fair = price(m_true, t.spec)["p_win"]
        mid = float(np.clip(fair + RNG.normal(0, 0.015) + bias.get(t.spec.kind, 0.0), 0.03, 0.97))
        bid, ask = round(mid - 0.01, 2), round(mid + 0.01, 2)
        depth = [(ask, 300.0), (round(ask + 0.01, 2), 600.0), (round(ask + 0.03, 2), 1500.0)]
        books[t.token_id] = Book(t.token_id, bids=[(bid, 400.0)], asks=depth)
        other = t.token_id[:-1] + "1"
        books[other] = Book(other, bids=[(round(1 - ask, 2), 300.0)], asks=[(round(1 - bid, 2), 400.0), (round(1 - bid + 0.02, 2), 800.0)])
    return main, more, books


def main() -> None:
    cfg = load_config(None)
    hist, truth = simulate_league(n_teams=18, seasons=3, seed=11, league="BL1")
    ref = hist["date"].max() + pd.Timedelta(days=7)
    kickoff = pd.Timestamp(ref.date(), tz="UTC") + pd.Timedelta(hours=14, minutes=30)
    date = kickoff.strftime("%Y-%m-%d")
    model = fit_dixon_coles(hist, ref_date=ref, half_life_days=cfg.model.half_life_days, kappa=cfg.model.kappa,
                            xg_weight=cfg.model.xg_weight, league="BL1")
    print(f"模型拟合完成：{model.n_matches} 场，主场优势 {model.home_adv:.3f}，ρ={model.rho:.3f}")

    # --- 名单与伤停：Team00 主力前锋 ---
    squad00 = [Player("Tom Torwart", "Team00", "GK", 1.4, None, 0.95)]
    squad00 += [Player(f"Verteidiger {k}", "Team00", "DEF", 1.2 - 0.1 * k, None, 0.9 if k < 4 else 0.2) for k in range(6)]
    squad00 += [Player(f"Mittelfeld {k}", "Team00", "MID", 1.3 - 0.1 * k, 0.08, 0.9 if k < 4 else 0.2) for k in range(6)]
    squad00 += [Player("Max Muster", "Team00", "FWD", 1.5, 0.30, 0.95), Player("Jonas Ersatz", "Team00", "FWD", 0.8, 0.05, 0.2),
                Player("Leon Flügel", "Team00", "FWD", 1.2, 0.15, 0.85)]

    # --- 新闻 + 「大模型」抽取（这里用固定回复代替真实调用）---
    arts = [Article("kicker", "https://example.com/a1", "Team00 muss im Topspiel auf Max Muster verzichten",
                    "Der Torjäger Max Muster hat sich im Abschlusstraining am Oberschenkel verletzt und fällt am Samstag aus, bestätigte der Trainer.",
                    kickoff - pd.Timedelta(hours=30)),
            Article("google_news", "https://example.com/a2", "Team00 vor englischer Woche: Trainer kündigt Rotation an",
                    "Mit Blick auf das Pokalspiel am Dienstag will der Coach einigen Stammkräften eine Pause gönnen.",
                    kickoff - pd.Timedelta(hours=20))]
    fake_llm_reply = {"events": [
        {"article_id": arts[0].id, "player": "Max Muster", "event_type": "injury", "status": "out", "certainty": 0.9,
         "evidence": "Max Muster hat sich im Abschlusstraining am Oberschenkel verletzt"},
        {"article_id": arts[0].id, "player": "Jonas Ersatz", "event_type": "illness", "status": "out", "certainty": 0.7,
         "evidence": "Jonas Ersatz liegt mit Grippe im Bett"},          # 原文没有这句：应被拒
        {"article_id": arts[1].id, "player": None, "event_type": "rotation", "certainty": 0.6,
         "evidence": "will der Coach einigen Stammkräften eine Pause gönnen"}]}
    good, rejected = validate_events(fake_llm_reply["events"], arts, [p.name for p in squad00])
    print(f"新闻事件：通过 {len(good)} 条，拒绝 {len(rejected)} 条 → {[r['why'] for r in rejected]}")
    news00 = events_to_signals(good, arts, "Team00", "home")

    # --- 黄牌累计：Team05 的 Karl Karte 上一轮拿到第 5 张黄牌 ---
    t5_dates = sorted(pd.concat([hist.loc[hist.home == "Team05", "date"], hist.loc[hist.away == "Team05", "date"]]).tolist()) + [kickoff.tz_localize(None)]
    season_dates = [d for d in t5_dates if d >= pd.Timestamp(int(hist["season"].max()), 7, 1)]
    cards = [CardEvent(d, "Team05", "Karl Karte", "Y") for d in season_dates[-6:-1]]
    susp, at_risk = compute_suspensions(cards, {"Team05": t5_dates}, kickoff.tz_localize(None))
    print("停赛推算：", [(s.player, s.reason, s.matches_left) for s in susp])
    abs05 = [Absence(s.player, s.team, 1.0, s.reason, "cards", position="MID") for s in susp]

    fixtures = [("Team00", "Team05"), ("Team03", "Team11"), ("Team07", "Team02")]
    biases = {("Team00", "Team05"): {"btts_yes": -0.07, "team_over": 0.06}, ("Team03", "Team11"): {"total_over": 0.07},
              ("Team07", "Team02"): {}}
    pricings, all_cands, recs = [], [], []
    for h, a in fixtures:
        mt = true_matrix(truth, h, a)
        inp = MatchInput("BL1", h, a, kickoff, odds=fake_pinnacle(mt),
                         absences={"Team05": abs05} if a == "Team05" else {},
                         squads={"Team00": squad00} if h == "Team00" else {},
                         news={"Team00": news00} if h == "Team00" else {},
                         rest_days={h: 6.0, a: 3.0 if a == "Team11" else 7.0})
        p = price_match(inp, model, cfg, hist)
        main_ev, more_ev, books = fake_polymarket(h, a, date, mt, biases[(h, a)])
        game = build_game("BL1", main_ev, [more_ev])
        cands = evaluate_tokens(p, game.tokens, books, cfg)
        sized = size_match(p, cands, cfg, cfg.bankroll_usd)
        pricings.append(p)
        all_cands.append(cands)
        if not sized.empty:
            recs.append(sized)
    cands = pd.concat(all_cands, ignore_index=True)
    recs_df = finalize_day(pd.concat(recs, ignore_index=True), cfg, cfg.bankroll_usd) if recs else pd.DataFrame()
    path = write_report(pricings, cands, recs_df, Path(__file__).resolve().parents[1] / "reports", "demo")
    print(f"共评估 {len(cands)} 个 Polymarket 结果，通过 {int(cands['passed'].sum())} 个，最终建议 {len(recs_df)} 注")
    if not recs_df.empty:
        print(recs_df[["home", "away", "market", "q_model", "q_used", "best_ask", "ev", "stake_usd", "limit_price"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"报告：{path}")


if __name__ == "__main__":
    main()
