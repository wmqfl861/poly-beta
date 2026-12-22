"""候选方案的并行记录（A11）：B 部分的候选现在就开始攒前向数据。只报告，不进 Holm，不进 D 段的任何判定。

- 写新表 shadow_candidates，**不写 shadow_records**（shadow.recorded() 只按时点和比赛判断记过没有，
  候选先写进去的话，冻结方案就不记了）。
- 在纸面时段里、冻结的 session_tick 之后调用；离下一个收盘时刻不足 2 分钟时跳过这一轮（收盘记录优先）。
- 只在冻结方案已经有首发后记录的比赛上记一次（kind = post_lineup），盘口直接用冻结记录里同一代币的买一卖一，
  不另取订单簿；比赛信息也从冻结记录和赛程缓存里读，不另调 Polymarket / football-data.org。
- 开关：config 的 ops.shadow_candidates（默认值和理由见 docs/开发计划.md 第 12 节）。

候选：
- adj_centered：冻结调整层的首发项（本队进攻、对手进攻）各减去联赛平均再套上限（B1）。联赛平均取 adjust_items 里
  此前首发后球队-场次的平均（满 30 个之前用英超离线常数：本队 −0.105、对手 +0.046，log 尺度；英冠也先用它起步）。
- adj_no_rest_events：去掉休息天数和球队事件（B3、B4 整层关掉的写法）。
- epl_static_fplxg：A 段选出的英超静态候选（FPL xG 0.6、半衰期 500 天、κ = 15、进球水平半衰期 90 天），
  只有基础模型、不加调整；在最近一个决策时点（英国时间周二 / 周五 16:00）拟合，按决策时点缓存在
  data/research/shadow_candidates/。
"""
from __future__ import annotations

import json
import logging
import math
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TABLE_SQL = """CREATE TABLE IF NOT EXISTS shadow_candidates (
    record_id TEXT PRIMARY KEY, created_utc TEXT, candidate TEXT, kind TEXT, league TEXT, match_key TEXT,
    home TEXT, away TEXT, kickoff_utc TEXT, token_id TEXT, family TEXT, sel_kind TEXT, sel_side TEXT, sel_line REAL,
    p_model REAL, p_frozen REAL, lam_h REAL, lam_a REAL, frozen_lam_h REAL, frozen_lam_a REAL, bid REAL, ask REAL,
    frozen_record_utc TEXT, extra TEXT)"""
CANDIDATES = ("adj_centered", "adj_no_rest_events", "epl_static_fplxg")
CLOSE_SKIP_SEC = 120.0                      # 离下一个收盘时刻不足 2 分钟：这一轮不记候选
EPL_START_BASELINE = (-0.105, 0.046)        # 英超离线常数（本队进攻、对手进攻，log 尺度）
MIN_BASELINE_TEAM_MATCHES = 30


def enabled(ctx) -> bool:
    cfg = getattr(ctx, "cfg", None)
    return bool(((cfg.get("ops", {}) if cfg is not None else {}) or {}).get("shadow_candidates", False))


def _iso(t: pd.Timestamp) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _selection(r):
    from engpoly.model.markets import Selection
    line = None if pd.isna(r["sel_line"]) else float(r["sel_line"])
    side = None if (r["sel_side"] is None or (isinstance(r["sel_side"], float) and math.isnan(r["sel_side"]))) else r["sel_side"]
    return Selection(r["sel_kind"], side, line)


def _referee(ctx, league: str, home: str, away: str, kickoff: pd.Timestamp) -> str | None:
    """赛程缓存（A6 写的 data/cache/fixtures_<联赛>.json）里的裁判；不调接口。"""
    from engpoly import runner
    try:
        fx = runner._load_fixtures_cache(ctx, league, 3)
    except Exception:
        return None
    if fx is None or fx.empty:
        return None
    hit = fx[(fx["home"] == home) & (fx["away"] == away) & ((fx["kickoff_utc"] - kickoff).abs() < pd.Timedelta(days=2))]
    if hit.empty or "referee" not in hit:
        return None
    ref = hit["referee"].iloc[0]
    return ref if isinstance(ref, str) and ref else None


def lineup_baseline(ctx, league: str, before: pd.Timestamp) -> tuple[float, float, int]:
    """此前本联赛首发后球队-场次的平均调整（本队进攻、对手进攻；log 尺度，按 adjust_items 里的原始项加总、不套上限）。"""
    try:
        df = ctx.db.query("SELECT match_key, team, target, delta_log, kickoff_utc FROM adjust_items "
                          "WHERE league=? AND has_lineup=1 AND kind!='note' AND kickoff_utc < ?",
                          (league, _iso(before)))
    except Exception:
        df = pd.DataFrame()
    if df.empty:
        return EPL_START_BASELINE[0], EPL_START_BASELINE[1], 0
    g = df.groupby(["match_key", "team", "target"])["delta_log"].sum().unstack("target").fillna(0.0)
    n = int(len(g))
    if n < MIN_BASELINE_TEAM_MATCHES:
        return EPL_START_BASELINE[0], EPL_START_BASELINE[1], n
    return float(g.get("own", pd.Series(0.0)).mean()), float(g.get("opp", pd.Series(0.0)).mean()), n


def _caps(cfg) -> tuple[tuple[float, float], tuple[float, float]]:
    av = cfg.get("availability", {}) or {}
    own_cap, opp_cap = av.get("own_attack_cap", [-0.25, 0.15]), av.get("opp_attack_cap", [-0.10, 0.25])
    return ((math.log(1 + own_cap[0]), math.log(1 + own_cap[1])), (math.log(1 + opp_cap[0]), math.log(1 + opp_cap[1])))


def _matrix(lam_h, lam_a, rho, inp, cards, cfg) -> np.ndarray:
    """和冻结的 forecast_match 同样的红牌混合（参数照抄），只换 λ。"""
    from engpoly.model.score_matrix import RedCardParams, red_card_mixture

    rc = RedCardParams()
    c_cfg = cfg.get("cards", {}) or {}
    if cards is not None:
        p_red = (cards.p_red(inp.home, inp.referee), cards.p_red(inp.away, inp.referee))
        rc = RedCardParams(p_home=p_red[0], p_away=p_red[1],
                           delta_sanctioned=float(c_cfg.get("delta_sanctioned", 0.35)),
                           delta_opponent=float(c_cfg.get("delta_opponent", 0.45)),
                           time_bin_weights=tuple(c_cfg.get("time_bin_weights", (0.06, 0.10, 0.14, 0.18, 0.24, 0.28))),
                           baseline_p=cards.baseline_p)
    return red_card_mixture(lam_h, lam_a, rho, rc, int(cfg.get("model.max_goals", 15)))


def adjustment_candidates(ctx, league: str, fc, dc, cards, kickoff: pd.Timestamp) -> dict[str, dict]:
    """从冻结预测的输入重算两种调整层候选的 λ 和比分矩阵（只调用冻结函数，不改它们）。"""
    from engpoly.model.availability import team_lineup_adjustment
    from engpoly.model.form import rest_adjustment

    inp, cfg = fc.inputs, ctx.cfg
    av = cfg.get("availability", {})
    snap = pd.Timestamp(inp.market["snapshot_utc"]) if inp.market else None
    lh0, la0 = fc.lam_base
    adj = {"h": team_lineup_adjustment(inp.home, inp.home_players, inp.home_team_xgi, av, snap),
           "a": team_lineup_adjustment(inp.away, inp.away_players, inp.away_team_xgi, av, snap)}
    news_h = (inp.home_news.att_log if inp.home_news else 0.0) + (inp.away_news.opp_att_log if inp.away_news else 0.0)
    news_a = (inp.away_news.att_log if inp.away_news else 0.0) + (inp.home_news.opp_att_log if inp.home_news else 0.0)
    rh, ra, _ = rest_adjustment(inp.rest_home_days, inp.rest_away_days, cfg.get("form", {}))
    out = {}
    # 去掉休息天数和球队事件：只留球员项（冻结写法，已套上限）
    lam = (lh0 * math.exp(adj["h"].own_attack_log + adj["a"].opp_attack_log),
           la0 * math.exp(adj["a"].own_attack_log + adj["h"].opp_attack_log))
    out["adj_no_rest_events"] = {"lam": lam, "matrix": _matrix(*lam, fc.rho, inp, cards, cfg), "extra": {}}
    # 首发项减联赛平均再套上限
    b_own, b_opp, n_base = lineup_baseline(ctx, league, kickoff)
    (lo_own, hi_own), (lo_opp, hi_opp) = _caps(cfg)

    def centered(a):
        own = sum(it.delta_log for it in a.items if it.target == "own")
        opp = sum(it.delta_log for it in a.items if it.target == "opp")
        return float(np.clip(own - b_own, lo_own, hi_own)), float(np.clip(opp - b_opp, lo_opp, hi_opp))

    ch, ca = centered(adj["h"]), centered(adj["a"])
    lam = (lh0 * math.exp(ch[0] + ca[1] + news_h + rh), la0 * math.exp(ca[0] + ch[1] + news_a + ra))
    out["adj_centered"] = {"lam": lam, "matrix": _matrix(*lam, fc.rho, inp, cards, cfg),
                           "extra": {"baseline_own": b_own, "baseline_opp": b_opp, "baseline_team_matches": n_base}}
    return out


def _last_decision_ref(now: pd.Timestamp) -> pd.Timestamp:
    from engpoly.reports.status import last_decision_time
    return last_decision_time(now)


def epl_static_fit(ctx, now: pd.Timestamp):
    """英超静态候选：在最近一个决策时点拟合；按决策时点缓存（JSON），一个决策周期只拟合一次。"""
    from engpoly.model.dixon_coles import promotion_priors
    from engpoly.research import fpl_xg
    from engpoly.research import model_lab as ml

    ref_utc = _last_decision_ref(now)
    ref = ref_utc.tz_convert("Europe/London").tz_localize(None)
    d = ctx.cfg.data_dir / "research" / "shadow_candidates"
    p = d / f"epl_static_fplxg_{ref.strftime('%Y%m%dT%H%M')}.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        return ml.Fit(**j["fit"]), j["ref"]
    v = ml.Variant(name="epl_static_fplxg", half_life_days=500.0, ridge=15.0, xg_weight=0.6, level_half_life=90.0)
    m = ml.lab_matches(ctx, "EPL")
    other = ml.lab_matches(ctx, "ELC")
    data = ml.add_fpl_xg(m, fpl_xg.load_team_xg(ctx.cfg.data_dir, ctx.resolver))
    season = str(ctx.cfg.get("current_season"))
    prev = f"{(int(season[:2]) - 1) % 100:02d}{int(season[:2]):02d}"
    teams = lambda df, s: sorted(set(df.loc[df["season"].astype(str) == s, "home"]) | set(df.loc[df["season"].astype(str) == s, "away"]))
    cur = teams(data, season)
    priors = promotion_priors("EPL", cur, teams(data, prev), teams(other, prev), ctx.cfg.get("model.priors.EPL", {}) or {})
    f = ml.fit(data[data["date"] < ref], ref, v, priors, cur)
    d.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"ref": str(ref), "variant": v.label(), "fit": f.__dict__}, ensure_ascii=False, default=float),
                 encoding="utf-8")
    return f, str(ref)


def candidates_tick(ctx, leagues=None, now: pd.Timestamp | None = None, next_close: float | None = None) -> dict:
    """冻结的 session_tick 之后调用：冻结方案已有首发后记录、还没记候选的比赛，每场记一次。"""
    from engpoly import runner
    from engpoly.model.markets import prob
    from engpoly.model.score_matrix import dc_matrix

    t_start = time.monotonic()
    now = now or pd.Timestamp.now(tz="UTC")
    out = {"rows": 0, "matches": 0, "skipped_close": 0, "seconds": 0.0}
    if next_close is not None and next_close - now.timestamp() < CLOSE_SKIP_SEC:
        out["skipped_close"] = 1
        return out
    ctx.db.execute(TABLE_SQL)
    for lg in ctx.leagues(leagues):
        recs = ctx.db.query("SELECT * FROM shadow_records WHERE kind='post_lineup' AND scheme='base+adj' AND league=? "
                            "AND kickoff_utc > ? AND created_utc <= ?", (lg, _iso(now), _iso(now)))
        if recs.empty:
            continue
        done = set(ctx.db.query("SELECT DISTINCT match_key FROM shadow_candidates WHERE league=? AND kind='post_lineup'",
                                (lg,))["match_key"])
        todo = [mk for mk in recs["match_key"].unique() if mk not in done]
        if not todo:
            continue
        lc = ctx.league_cfg(lg)
        dc, cards = runner.load_models(ctx, lg)
        players, team_games, injuries = runner._league_players(ctx, lg, lc)
        rest = runner.last_match_dates(ctx) if ctx.cfg.env("FOOTBALL_DATA_ORG_TOKEN") else {}
        static = None
        if lg == "EPL":
            try:
                static = epl_static_fit(ctx, now)
            except Exception as exc:
                log.warning("英超静态候选拟合失败：%s", exc)
        rows = []
        for mk in todo:
            r0 = recs[recs["match_key"] == mk]
            ko = pd.Timestamp(r0["kickoff_utc"].iloc[0])
            ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko.tz_convert("UTC")
            home, away = r0["home"].iloc[0], r0["away"].iloc[0]
            g = SimpleNamespace(home=home, away=away, kickoff_utc=ko, match_key=mk,
                                referee=_referee(ctx, lg, home, away, ko))
            try:
                fc, mk_, lu = runner.game_forecast(ctx, lg, lc, g, dc, cards, players, team_games, injuries, rest)
                cands = adjustment_candidates(ctx, lg, fc, dc, cards, ko)
                if static is not None:
                    f, ref = static
                    lam = f.lambdas(home, away)
                    cands["epl_static_fplxg"] = {"lam": lam, "matrix": dc_matrix(lam[0], lam[1], f.rho,
                                                                                 int(ctx.cfg.get("model.max_goals", 15))),
                                                 "extra": {"fit_ref": ref}}
            except Exception as exc:
                log.warning("候选记录失败 %s：%s", mk, exc)
                continue
            for name, c in cands.items():
                for _, r in r0.iterrows():
                    rows.append({"record_id": uuid.uuid4().hex, "created_utc": _iso(now), "candidate": name,
                                 "kind": "post_lineup", "league": lg, "match_key": mk, "home": home, "away": away,
                                 "kickoff_utc": _iso(ko), "token_id": r["token_id"], "family": r["family"],
                                 "sel_kind": r["sel_kind"], "sel_side": r["sel_side"], "sel_line": r["sel_line"],
                                 "p_model": float(prob(c["matrix"], _selection(r))), "p_frozen": r["p_model"],
                                 "lam_h": float(c["lam"][0]), "lam_a": float(c["lam"][1]),
                                 "frozen_lam_h": r["lam_h"], "frozen_lam_a": r["lam_a"], "bid": r["bid"], "ask": r["ask"],
                                 "frozen_record_utc": r["created_utc"],
                                 # recomputed_frozen_lam：这一刻按冻结代码重算的 λ（和冻结记录对得上，说明输入一致）
                                 "extra": json.dumps({**c["extra"], "referee": g.referee,
                                                      "recomputed_frozen_lam": [float(x) for x in fc.lam_final]},
                                                     ensure_ascii=False, default=str)})
            out["matches"] += 1
        if rows:
            ctx.db.insert_rows("shadow_candidates", rows)
            out["rows"] += len(rows)
    out["seconds"] = round(time.monotonic() - t_start, 3)
    return out
