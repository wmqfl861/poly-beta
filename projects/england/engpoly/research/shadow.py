"""影子记录（D 段前向检验）。见 docs/模型改进计划.md 2.4、2.6 和 docs/D段登记.md。

只追加：不更新、不删除；某个时点没跑成，就不补（这些比赛在评估时排除）。

记录时点：
- decision：英国时间周五 / 周二 16:00，记录这一批比赛（决策时点 = e1.decision_time(开球)）；
- post_lineup：两队首发都公布后（开球前约 1 小时），每场一次；
- close：开球前 5 分钟，每场一次，只记盘口；
- pre_close：开球前 30 分钟内，时段里每次扫描都记一次盘口（收盘时价差过宽时，改用其中最后一个价差合格的中间价）。
方案：
- base：现有基础模型（Dixon–Coles，不加任何调整），只作对照；
- base+adj：冻结的基础模型 + 调整层（伤病、新闻、首发、红牌、休息天数）；
- market：只记盘口（收盘）。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import uuid
from pathlib import Path

import pandas as pd

from engpoly import __version__
from engpoly.model.markets import prob
from engpoly.model.score_matrix import dc_matrix

log = logging.getLogger(__name__)

BASE, ADJ, MARKET = "base", "base+adj", "market"
BASE_V1 = "base_v1"      # 联赛有专用参数（模型已替换）时，原模型照旧记一份，作回滚检验的对照
ADJ_SECTIONS = ("availability", "news", "cards", "form", "market")
# D 段吃单 CLV 规则用到的交易参数：并入 base、base+adj 的配置哈希，中途改了能查出来（数值另写在 docs/D段登记.md）
D_BETTING_KEYS = ("min_edge", "min_ev", "taker_fee_rate", "price_range", "uncertainty_extra_edge",
                  "no_market_extra_edge", "require_bookmaker")
CLOSE_MIN = 5.0          # 收盘记录：开球前 5 分钟
CLOSE_TOL_MIN = 2.0      # 允许的误差：开球前 3–7 分钟之间都算
DECISION_TOL_H = 3.0     # 决策时点批次：开球的决策时点与现在相差不超过 3 小时


def config_hash(ctx, scheme: str) -> str:
    keys = {BASE: ["model"], ADJ: ["model", *ADJ_SECTIONS], MARKET: [], BASE_V1: ["model"]}[scheme]
    payload = {k: ctx.cfg.get(k) for k in keys}
    if scheme == BASE_V1:                                   # 原模型：不含联赛专用参数；只作对照，不做吃单检验
        payload["model"] = {k: v for k, v in (payload["model"] or {}).items() if k != "league_overrides"}
    if scheme in (BASE, ADJ):
        bet = ctx.cfg.get("betting", {}) or {}
        payload["betting"] = {k: bet.get(k) for k in D_BETTING_KEYS}
    if scheme == ADJ:
        llm = ctx.cfg.get("llm", {}) or {}
        # 实际会用的服务商和模型：没设 LLM_MODEL 时按服务商的默认值算，不能记成“没有模型”
        eff = ctx.cfg.llm_settings()
        payload["llm_provider"], payload["llm_model"] = eff["provider"], llm.get("model") or eff["model"]
    return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:12]


def code_version() -> str:
    """模型、调整层、数据读取和影子记录本身的代码指纹：改了这些代码，就算新方案（D 段纪律）。
    覆盖 engpoly/model、engpoly/ai、engpoly/data 下的全部文件、research/shadow.py，以及 runner 里与预测有关的函数。"""
    from engpoly import runner

    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha1()
    files = sorted(list((root / "model").glob("*.py")) + list((root / "ai").glob("*.py"))
                   + list((root / "data").glob("*.py")) + [root / "research" / "shadow.py"])
    for p in files:
        h.update(p.read_bytes())
    for fn in (runner.game_forecast, runner.epl_players, runner.elc_players, runner.news_only_players,
               runner._apply_lineup, runner.team_news_from_db, runner.lineup_for, runner.fit_models,
               runner.model_params, runner.load_matches_live, runner.load_matches, runner._league_players,
               runner._current_teams):
        h.update(inspect.getsource(fn).encode())
    return f"{__version__}+{h.hexdigest()[:10]}"


def book_fields(book) -> dict:
    if book is None:
        return {"bid": None, "ask": None, "bid_size": None, "ask_size": None, "bid_depth5": None, "ask_depth5": None}
    bb, ba = book.best_bid, book.best_ask
    return {"bid": bb, "ask": ba,
            "bid_size": book.bids[0][1] if book.bids else None, "ask_size": book.asks[0][1] if book.asks else None,
            "bid_depth5": float(sum(s for p, s in book.bids if bb is not None and p >= bb - 0.05 - 1e-9)) if book.bids else 0.0,
            "ask_depth5": float(sum(s for p, s in book.asks if ba is not None and p <= ba + 0.05 + 1e-9)) if book.asks else 0.0}


def _iso(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ") if pd.Timestamp(t).tzinfo \
        else pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tokens(g):
    for m in g.markets:
        for o in m.outcomes:
            if o.selection is not None:
                yield m, o


def recorded(ctx, kind: str, match_key: str) -> bool:
    df = ctx.db.query("SELECT 1 AS x FROM shadow_records WHERE kind=? AND match_key=? LIMIT 1", (kind, match_key))
    return not df.empty


def _base_rows(ctx, kind, scheme, lg, g, now, dc, lam, rho, p_of, books, p_book_of, extra) -> list[dict]:
    batch = uuid.uuid4().hex[:16]
    rows = []
    for m, o in _tokens(g):
        s = o.selection
        rows.append({
            "record_id": uuid.uuid4().hex, "batch_id": batch, "created_utc": _iso(now), "kind": kind, "scheme": scheme,
            "config_hash": config_hash(ctx, scheme), "code_version": code_version(),
            "train_cutoff": getattr(dc, "train_cutoff", None) if dc is not None else None,
            "fit_ref": getattr(dc, "ref_date", None) if dc is not None else None,
            "league": lg, "match_key": g.match_key, "home": g.home, "away": g.away,
            "kickoff_utc": _iso(g.kickoff_utc), "kickoff_source": getattr(g, "kickoff_source", None),
            "lam_h": None if lam is None else float(lam[0]), "lam_a": None if lam is None else float(lam[1]),
            "rho": None if rho is None else float(rho),
            "token_id": o.token_id, "family": s.family, "sel_kind": s.kind, "sel_side": getattr(s, "side", None),
            "sel_line": getattr(s, "line", None), "label": s.label or o.label,
            "p_model": None if p_of is None else float(p_of(s)),
            "p_book": None if p_book_of is None else float(p_book_of(s)),
            **book_fields(books.get(o.token_id)), "extra": extra or {},
        })
    return rows


def record_forecasts(ctx, kind: str, lg: str, lc: dict, g, dc, cards, players, team_games, injuries, rest,
                     books: dict, now: pd.Timestamp) -> int:
    """一场比赛：base 和 base+adj 两个方案的预测，加上同一时刻的盘口。"""
    from engpoly.runner import game_forecast

    fc, mk, lu = game_forecast(ctx, lg, lc, g, dc, cards, players, team_games, injuries, rest)
    max_goals = int(ctx.cfg.get("model.max_goals", 15))
    lb = dc.lambdas(g.home, g.away)
    m_base = dc_matrix(lb[0], lb[1], dc.rho, max_goals)
    m_book = dc_matrix(fc.lam_market[0], fc.lam_market[1], fc.rho, max_goals) if fc.lam_market is not None else None
    p_book_of = (lambda s: prob(m_book, s)) if m_book is not None else None
    extra = {"lineups": sorted(lu) if lu else [], "n_adjust_items": len(fc.items), "pricing": fc.pricing,
             "book_snapshot": (mk or {}).get("snapshot_utc")}
    if getattr(dc, "data_warning", None):
        extra["data_warning"] = dc.data_warning
    rows = _base_rows(ctx, kind, BASE, lg, g, now, dc, lb, dc.rho, lambda s: prob(m_base, s), books, p_book_of, extra)
    rows += _base_rows(ctx, kind, ADJ, lg, g, now, dc, fc.lam_final, fc.rho, fc.prob, books, p_book_of, extra)
    ctx.db.insert_rows("shadow_records", rows)
    return len(rows)


def record_v1(ctx, kind: str, lg: str, g, dc_v1, books: dict, now: pd.Timestamp) -> int:
    """原模型（不用联赛专用参数）的预测，只在决策时点记，供新模型上线后的回滚检验配对用。"""
    max_goals = int(ctx.cfg.get("model.max_goals", 15))
    lam = dc_v1.lambdas(g.home, g.away)
    mat = dc_matrix(lam[0], lam[1], dc_v1.rho, max_goals)
    rows = _base_rows(ctx, kind, BASE_V1, lg, g, now, dc_v1, lam, dc_v1.rho, lambda s: prob(mat, s), books, None, {})
    ctx.db.insert_rows("shadow_records", rows)
    return len(rows)


def has_quotes(g, books: dict) -> bool:
    """这场比赛至少有一个代币拿到了买价或卖价。"""
    return any((bk := books.get(o.token_id)) is not None and (bk.bids or bk.asks) for _, o in _tokens(g))


def record_close(ctx, lg: str, g, books: dict, now: pd.Timestamp, kind: str = "close") -> int:
    if not has_quotes(g, books):      # 一个报价都没拿到就不记：记了会被当成“已完成”，这场比赛再也没有收盘价
        log.warning("没有拿到盘口，%s 暂不记录，下次再试：%s", kind, g.match_key)
        return 0
    rows = _base_rows(ctx, kind, MARKET, lg, g, now, None, None, None, None, books, None, {})
    ctx.db.insert_rows("shadow_records", rows)
    return len(rows)


def _decision_time(ko: pd.Timestamp) -> pd.Timestamp:
    from engpoly.research.e1 import decision_time
    return decision_time(ko)


def decision_batch(ctx, leagues=None, now: pd.Timestamp | None = None, refit: bool = True) -> dict:
    """决策时点（英国时间周五 / 周二 16:00）：重新拟合基础模型（只用已踢完的比赛），
    记录这一批比赛两个方案的预测和盘口。"""
    from engpoly import runner
    from engpoly.data import polymarket as pm_api

    now = now or pd.Timestamp.now(tz="UTC")
    out = {}
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        games = [g for g in runner.discover(ctx, lg, 24 * 7) if g.home and g.away and g.kickoff_utc is not None
                 and g.kickoff_utc > now + pd.Timedelta(hours=1)
                 and abs((_decision_time(g.kickoff_utc) - now).total_seconds()) <= DECISION_TOL_H * 3600]
        games = [g for g in games if not recorded(ctx, "decision", g.match_key)]
        if not games:
            out[lg] = 0
            continue
        ref_local = now.tz_convert("Europe/London").tz_localize(None)
        if refit:
            dc, cards = runner.fit_models(ctx, lg, ref_date=ref_local)
        else:
            dc, cards = runner.load_models(ctx, lg)
        dc_v1 = None
        if (ctx.cfg.get("model.league_overrides", {}) or {}).get(lg):
            try:
                dc_v1, _ = runner.fit_models(ctx, lg, ref_date=ref_local, save=False, use_overrides=False)
            except Exception as exc:
                log.warning("原模型拟合失败 %s：%s", lg, exc)
        players, team_games, injuries = runner._league_players(ctx, lg, lc)
        rest = runner.last_match_dates(ctx) if ctx.cfg.env("FOOTBALL_DATA_ORG_TOKEN") else {}
        books = pm_api.fetch_books([o.token_id for g in games for _, o in _tokens(g)])
        n = 0
        for g in games:
            if not has_quotes(g, books):       # 没有盘口的决策记录算不出和市场的差，也会挡住重跑
                log.error("没有拿到盘口，决策记录跳过（重跑这条命令会补）：%s", g.match_key)
                continue
            try:
                n += record_forecasts(ctx, "decision", lg, lc, g, dc, cards, players, team_games, injuries, rest, books, now)
                if dc_v1 is not None:
                    n += record_v1(ctx, "decision", lg, g, dc_v1, books, now)
            except Exception as exc:
                log.exception("影子记录失败 %s：%s", g.match_key, exc)
        out[lg] = n
        log.info("影子记录（决策时点）%s：%d 场比赛，%d 行", lg, len(games), n)
    return out


def session_tick(ctx, leagues=None, now: pd.Timestamp | None = None) -> dict:
    """纸面交易时段里每次扫描后调用：首发都公布了的比赛记一次 post_lineup；开球前 5 分钟左右的比赛记一次 close。"""
    from engpoly import runner
    from engpoly.data import polymarket as pm_api

    now = now or pd.Timestamp.now(tz="UTC")
    out = {"post_lineup": 0, "close": 0, "pre_close": 0}
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        games = [g for g in runner.discover(ctx, lg, 3) if g.home and g.away and g.kickoff_utc is not None]
        to_close, to_lineup, to_pre = [], [], []
        for g in games:
            mins = (g.kickoff_utc - now).total_seconds() / 60
            if CLOSE_MIN - CLOSE_TOL_MIN <= mins <= CLOSE_MIN + CLOSE_TOL_MIN and not recorded(ctx, "close", g.match_key):
                to_close.append(g)
            elif CLOSE_MIN + CLOSE_TOL_MIN < mins <= 30:
                to_pre.append(g)
            if mins > CLOSE_MIN and not recorded(ctx, "post_lineup", g.match_key):
                lu = runner.lineup_for(ctx, g.home, g.away, g.kickoff_utc)
                if lu and lu.get(g.home) and lu.get(g.away):
                    to_lineup.append(g)
        if not to_close and not to_lineup and not to_pre:
            continue
        books = pm_api.fetch_books([o.token_id for g in to_close + to_lineup + to_pre for _, o in _tokens(g)])
        for g in to_close:
            out["close"] += record_close(ctx, lg, g, books, now)
        for g in to_pre:
            out["pre_close"] += record_close(ctx, lg, g, books, now, kind="pre_close")
        if to_lineup:
            dc, cards = runner.load_models(ctx, lg)
            players, team_games, injuries = runner._league_players(ctx, lg, lc)
            rest = runner.last_match_dates(ctx) if ctx.cfg.env("FOOTBALL_DATA_ORG_TOKEN") else {}
            for g in to_lineup:
                if not has_quotes(g, books):
                    log.warning("没有拿到盘口，post_lineup 暂不记录，下次再试：%s", g.match_key)
                    continue
                try:
                    out["post_lineup"] += record_forecasts(ctx, "post_lineup", lg, lc, g, dc, cards, players,
                                                           team_games, injuries, rest, books, now)
                except Exception as exc:
                    log.exception("影子记录失败 %s：%s", g.match_key, exc)
    return out


def next_close_time(ctx, leagues=None, now: pd.Timestamp | None = None, horizon_h: float = 3.0) -> pd.Timestamp | None:
    """接下来最早一场还没记收盘的比赛的“开球前 5 分钟”时刻。"""
    from engpoly import runner

    now = now or pd.Timestamp.now(tz="UTC")
    best = None
    for lg in ctx.leagues(leagues):
        for g in runner.discover(ctx, lg, horizon_h):
            if g.kickoff_utc is None:
                continue
            t = g.kickoff_utc - pd.Timedelta(minutes=CLOSE_MIN)
            if t > now - pd.Timedelta(minutes=CLOSE_TOL_MIN) and not recorded(ctx, "close", g.match_key):
                best = t if best is None or t < best else best
    return best


def backfill_results(ctx, now: pd.Timestamp | None = None) -> int:
    """给已开球 2.5 小时以上、还没有赛果的记录补赛果（只插入，不改已有的）。"""
    from engpoly import runner

    now = now or pd.Timestamp.now(tz="UTC")
    recs = ctx.db.query("SELECT DISTINCT league, match_key, home, away, kickoff_utc FROM shadow_records "
                        "WHERE match_key NOT IN (SELECT match_key FROM shadow_results)")
    if recs.empty:
        return 0
    recs = recs[pd.to_datetime(recs["kickoff_utc"], utc=True) < now - pd.Timedelta(hours=2.5)]
    rows = []
    for lg, g in recs.groupby("league"):
        m = runner.load_matches_live(ctx, lg, now=now).dropna(subset=["hg", "ag"])
        m["day"] = pd.to_datetime(m["date"]).dt.normalize()
        for _, r in g.iterrows():
            day = pd.Timestamp(r["kickoff_utc"]).tz_convert("Europe/London").tz_localize(None).normalize()
            hit = m[(m["home"] == r["home"]) & (m["away"] == r["away"]) & ((m["day"] - day).abs() <= pd.Timedelta(days=1))]
            if hit.empty:
                continue
            h = hit.iloc[0]
            rows.append({"match_key": r["match_key"], "league": lg, "home": r["home"], "away": r["away"],
                         "kickoff_utc": r["kickoff_utc"], "hg": int(h["hg"]), "ag": int(h["ag"]),
                         "source": str(h.get("source", "football-data")), "added_utc": _iso(now)})
    ctx.db.insert_rows("shadow_results", rows)
    return len(rows)


def status(ctx) -> pd.DataFrame:
    """各联赛、时点、方案的记录场数（只看条数，不看结果）。"""
    df = ctx.db.query("SELECT league, kind, scheme, COUNT(DISTINCT match_key) AS matches, COUNT(*) AS rows, "
                      "MIN(created_utc) AS first, MAX(created_utc) AS last FROM shadow_records "
                      "GROUP BY league, kind, scheme ORDER BY league, kind, scheme")
    res = ctx.db.query("SELECT league, COUNT(*) AS with_result FROM shadow_results GROUP BY league")
    return df.merge(res, on="league", how="left") if len(df) else df
