"""把基础模型、四个调整层、市场融合、红牌混合拼成一场比赛的预测。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from engpoly.ai.aggregator import TeamNews
from engpoly.model.availability import AdjustmentItem, PlayerAvail, team_lineup_adjustment
from engpoly.model.calibration import IsotonicCalibrator
from engpoly.model.discipline import CardModel
from engpoly.model.dixon_coles import DCParams
from engpoly.model.form import rest_adjustment
from engpoly.model.market_implied import blend_lambdas, implied_lambdas
from engpoly.model.markets import Selection, prob
from engpoly.model.score_matrix import RedCardParams, red_card_mixture


@dataclass
class MatchInputs:
    league: str
    home: str
    away: str
    kickoff_utc: pd.Timestamp
    referee: str | None = None
    home_players: list[PlayerAvail] = field(default_factory=list)
    away_players: list[PlayerAvail] = field(default_factory=list)
    home_team_xgi: float | None = None
    away_team_xgi: float | None = None
    home_news: TeamNews | None = None
    away_news: TeamNews | None = None
    rest_home_days: float | None = None
    rest_away_days: float | None = None
    market: dict | None = None            # latest_market_probs() 的结果


@dataclass
class MatchForecast:
    inputs: MatchInputs
    lam_base: tuple[float, float]
    lam_model: tuple[float, float]
    lam_market: tuple[float, float] | None
    lam_final: tuple[float, float]
    rho: float
    p_red: tuple[float, float]
    matrix: np.ndarray
    uncertain: bool
    notes: list[str]
    items: list[AdjustmentItem]
    pricing: str = "market"   # 最终概率来自：model（只用自己的模型）/ market（庄家价）/ blend

    @property
    def has_market(self) -> bool:
        return self.lam_market is not None

    def prob(self, sel: Selection, calibrator: IsotonicCalibrator | None = None) -> float:
        return calibrated_prob(self.matrix, sel, calibrator)


_COMPLEMENT = {"not_home_win": "home_win", "not_draw": "draw", "not_away_win": "away_win",
               "total_under": "total_over", "team_under": "team_over", "btts_no": "btts_yes"}


def calibrated_prob(m: np.ndarray, sel: Selection, calibrator: IsotonicCalibrator | None) -> float:
    if calibrator is None or not calibrator.maps:
        return prob(m, sel)
    fam = sel.family
    if sel.kind in _COMPLEMENT:
        pos = Selection(_COMPLEMENT[sel.kind], sel.side, sel.line)
        return 1.0 - calibrator.transform(fam, prob(m, pos))
    if sel.kind == "spread" and sel.side == "away":
        pos = Selection("spread", "home", -float(sel.line))
        return 1.0 - calibrator.transform(fam, prob(m, pos))
    return calibrator.transform(fam, prob(m, sel))


def forecast_match(inp: MatchInputs, dc: DCParams, cards: CardModel | None, cfg, *,
                   snapshot_utc: pd.Timestamp | None = None) -> MatchForecast:
    """cfg 是 Settings；snapshot_utc 是庄家赔率快照时间（判断新闻是否“新鲜”）。"""
    notes: list[str] = []
    lh0, la0 = dc.lambdas(inp.home, inp.away)
    for t in (inp.home, inp.away):
        if not dc.known(t):
            notes.append(f"{t} 在评分窗口里没有比赛，使用先验")

    av_cfg = cfg.get("availability", {})
    adj_h = team_lineup_adjustment(inp.home, inp.home_players, inp.home_team_xgi, av_cfg, snapshot_utc)
    adj_a = team_lineup_adjustment(inp.away, inp.away_players, inp.away_team_xgi, av_cfg, snapshot_utc)
    log_h = adj_h.own_attack_log + adj_a.opp_attack_log
    log_a = adj_a.own_attack_log + adj_h.opp_attack_log
    fresh_h = adj_h.fresh_own_log + adj_a.fresh_opp_log
    fresh_a = adj_a.fresh_own_log + adj_h.fresh_opp_log

    uncertain = False
    for news, side in ((inp.home_news, "home"), (inp.away_news, "away")):
        if news is None:
            continue
        if side == "home":
            log_h += news.att_log
            log_a += news.opp_att_log
            fresh_h += news.fresh_att_log
            fresh_a += news.fresh_opp_att_log
        else:
            log_a += news.att_log
            log_h += news.opp_att_log
            fresh_a += news.fresh_att_log
            fresh_h += news.fresh_opp_att_log
        uncertain = uncertain or news.uncertain
        notes += [f"[{news.team}] {n}" for n in news.notes]

    rh, ra, rnotes = rest_adjustment(inp.rest_home_days, inp.rest_away_days, cfg.get("form", {}))
    log_h += rh
    log_a += ra
    notes += rnotes

    lam_model = (lh0 * math.exp(log_h), la0 * math.exp(log_a))

    lam_market = None
    if inp.market:
        mk = inp.market
        lam_market = implied_lambdas(mk["p_home"], mk["p_draw"], mk["p_away"], mk.get("p_over"),
                                     mk.get("over_line") or 2.5, rho=dc.rho)
    w = float((cfg.get("market.blend_weight_model", {}) or {}).get(inp.league, 0.35))
    lam_final = blend_lambdas(lam_model, lam_market, w, (fresh_h, fresh_a))

    p_red = (0.0, 0.0)
    rc = RedCardParams()
    c_cfg = cfg.get("cards", {})
    if cards is not None:
        p_red = (cards.p_red(inp.home, inp.referee), cards.p_red(inp.away, inp.referee))
        rc = RedCardParams(p_home=p_red[0], p_away=p_red[1],
                           delta_sanctioned=float(c_cfg.get("delta_sanctioned", 0.35)),
                           delta_opponent=float(c_cfg.get("delta_opponent", 0.45)),
                           time_bin_weights=tuple(c_cfg.get("time_bin_weights", (0.06, 0.10, 0.14, 0.18, 0.24, 0.28))),
                           baseline_p=cards.baseline_p)
    m = red_card_mixture(lam_final[0], lam_final[1], dc.rho, rc, int(cfg.get("model.max_goals", 15)))
    pricing = "model" if (lam_market is None or w >= 0.999) else ("market" if w <= 0.001 else "blend")
    return MatchForecast(inp, (lh0, la0), lam_model, lam_market, lam_final, dc.rho, p_red, m, uncertain,
                         notes, adj_h.items + adj_a.items, pricing)
