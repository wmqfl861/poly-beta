"""离线演示（合成数据，不需要网络和任何 key）：跑通 拟合 → 伤停/新闻修正 → 市场融合 → 红牌混合 →
给五类 Polymarket 盘口定价 → 组合凯利 → HTML 报告，并做一次小回测。

注意：这里的球队、比分、赔率、订单簿全部是随机生成的，只用于检查安装和流程。
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import evaluate, walk_forward
from .betting.staking import apply_daily_cap
from .config import load_config
from .timeutil import display_now
from .model.lineup import STATUS_TO_PI, compute_player_values
from .model.market_blend import market_probs_from_odds
from .model.markets import MarketPricer
from .news_ai.extract import Fact
from .pipeline import Engine, MatchInfo, new_run_id, price_outcomes, risk_from_cfg
from .polymarket.gamma import PMMatch, PMOutcome
from .report import render_report
from .synthetic import synthetic_league, synthetic_squad

log = logging.getLogger(__name__)


def _book(p_true: float, rng, spread=0.02, noise=0.07, tick=0.01):
    mid = float(np.clip(p_true + rng.normal(0, noise), 0.03, 0.97))
    bid = round(max(tick, mid - spread / 2), 2)
    ask = round(min(1 - tick, mid + spread / 2), 2)
    asks = [(round(ask + k * tick, 2), float(rng.integers(40, 400))) for k in range(4) if ask + k * tick < 1]
    bids = [(round(bid - k * tick, 2), float(rng.integers(40, 400))) for k in range(4) if bid - k * tick > 0]
    return {"best_bid": bid, "best_ask": ask, "asks": asks, "bids": bids, "tick_size": tick, "min_order_size": 5.0}


def _outcomes(key: str):
    o = []
    mk = lambda kind, sel, label, tid: PMOutcome(key, tid, label, kind, sel, label, label, tid)
    for r, zh in (("home", "主胜"), ("draw", "平局"), ("away", "客胜")):
        o.append(mk("1x2", {"result": r}, f"胜平负·{zh}·是", f"tok-{r}-yes"))
        o.append(mk("1x2", {"result": r, "negate": True}, f"胜平负·{zh}·否", f"tok-{r}-no"))
    for side, zh in (("home", "主队"), ("away", "客队")):
        o.append(mk("spread", {"side": side, "line": -1.5}, f"让球·{zh} -1.5", f"tok-sp-{side}"))
        o.append(mk("spread", {"side": side, "line": -1.5, "negate": True}, f"让球·{zh}对手 +1.5", f"tok-sp-{side}-n"))
        for line in (0.5, 1.5):
            for d in ("over", "under"):
                o.append(mk("team_total", {"side": side, "direction": d, "line": line},
                            f"单队·{zh} {'大' if d == 'over' else '小'} {line}", f"tok-tt-{side}-{line}-{d}"))
    for line in (1.5, 2.5, 3.5):
        for d in ("over", "under"):
            o.append(mk("total", {"direction": d, "line": line}, f"总进球·{'大' if d == 'over' else '小'} {line}",
                        f"tok-t-{line}-{d}"))
    o.append(mk("btts", {"answer": "yes"}, "双方进球·是", "tok-btts-yes"))
    o.append(mk("btts", {"answer": "no"}, "双方进球·否", "tok-btts-no"))
    return o


def run_demo(data_dir: str = "./data_demo", seed: int = 11) -> dict:
    cfg = load_config(None)
    cfg["data_dir"] = data_dir
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    cfg["leagues"] = ["F1"]
    rng = np.random.default_rng(seed)
    hist, truth = synthetic_league("F1", seasons=(2022, 2023, 2024, 2025), seed=seed)
    engine = Engine(cfg)
    engine.load_history(history=hist)
    ref = hist["date"].max() + pd.Timedelta(days=4)
    engine.fit(ref_date=ref)

    home, away = truth["teams"][3], truth["teams"][8]
    kickoff = datetime.now(timezone.utc) + timedelta(hours=20)
    hs = compute_player_values(synthetic_squad(home, matches_played=30))
    as_ = compute_player_values(synthetic_squad(away, matches_played=30))
    star = hs.sort_values("v_att", ascending=False).iloc[0]
    keeper = as_[as_["pos"] == "G"].sort_values("presence", ascending=False).iloc[0]
    now = datetime.now(timezone.utc)
    facts = [
        Fact(team=away, player=str(keeper["name"]), player_id=int(keeper["player_id"]), fact_type="injury",
             status="doubtful", rotation_level="none", direction="negative", expected_return=None,
             affects_next_match=True, is_official=True, is_rumor=False, confidence=0.8,
             evidence=f"{keeper['name']} incertain", summary_zh="客队主力门将赛前存疑（演示数据）",
             url="https://example.org/demo-1", source="demo", published=now - timedelta(hours=2), reliability=1.0),
        Fact(team=away, player=None, player_id=None, fact_type="rotation", status="unknown", rotation_level="light",
             direction="negative", expected_return=None, affects_next_match=True, is_official=True, is_rumor=False,
             confidence=0.7, evidence="turnover attendu", summary_zh="客队主帅暗示轻度轮换（演示数据）",
             url="https://example.org/demo-2", source="demo", published=now - timedelta(hours=1), reliability=1.0),
    ]
    info = MatchInfo("F1", home, away, kickoff, hs, as_,
                     api_availability={home: {int(star["player_id"]): {"pi": STATUS_TO_PI["suspended"],
                                                                        "status": "suspended", "reason": "Suspended"}}},
                     facts=facts)
    # 合成"博彩共识"：真实参数下的概率加一点噪声，快照在 6 小时前
    lam_t = float(np.exp(truth["intercept"] + truth["home_adv"] + truth["attack"][3] - truth["defence"][8]))
    mu_t = float(np.exp(truth["intercept"] + truth["attack"][8] - truth["defence"][3]))
    from .model.markets import score_matrix
    pt = MarketPricer(score_matrix(lam_t, mu_t, truth["rho"]))
    odds = [1 / (pt.home_win * 1.04), 1 / (pt.draw * 1.04), 1 / (pt.away_win * 1.04)]
    ou = [1 / (pt.total_over(2.5) * 1.04), 1 / ((1 - pt.total_over(2.5)) * 1.04)]
    mk = market_probs_from_odds(odds, ou)
    mk.update({"source": "synthetic", "snapshot": (now - timedelta(hours=6)).isoformat()})
    info.market = mk

    pred = engine.predict(info)
    pred_stat = engine.predict(info, use_info=False)
    pm = PMMatch("F1", "demo", f"{home} vs. {away}", home, away, home, away, kickoff, _outcomes(pred.match_key))
    tp = MarketPricer(score_matrix(lam_t, mu_t, truth["rho"]))
    from .betting.staking import win_mask
    books = {}
    for o in pm.outcomes:
        p_true = float(tp.P[win_mask(11, o.kind, **o.selection)].sum())
        books[o.token_id] = _book(p_true, rng)
    risk = risk_from_cfg(cfg)
    cands = price_outcomes(pred, pm, books, risk)
    apply_daily_cap(cands, risk)
    run_id = new_run_id()
    out_dir = Path(data_dir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    html = render_report([pred], {pred.match_key: cands}, {"generated": display_now(cfg.get("timezone_display")).strftime("%Y-%m-%d %H:%M"),
                                                          "bankroll": risk.bankroll, "live": False, "run_id": run_id})
    rep = out_dir / "demo_report.html"
    rep.write_text(html, encoding="utf-8")

    bt = walk_forward(hist, "F1", start="2025-08-01")
    metrics = evaluate(bt)
    return {
        "match": pred.match_key,
        "lambda_chain": pred.summary()["lambda"],
        "stat_only_1x2": pred_stat.pricer.summary()["1x2"],
        "final_1x2": pred.pricer.summary()["1x2"],
        "signals": [c.as_dict() for c in cands if c.accepted and c.stake > 0],
        "report": str(rep),
        "backtest": {k: metrics[k] for k in ("n_matches", "1x2_model", "1x2_compare", "ou25_model", "draw_rate",
                                             "betting_1x2_open") if k in metrics},
    }
