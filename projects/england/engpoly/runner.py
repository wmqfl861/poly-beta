"""把各模块串起来：更新数据、拟合、抓赔率、读新闻、读首发、扫描下单、结算。CLI 调用这里的函数。"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from engpoly.ai.aggregator import SourcedExtraction, TeamNews, aggregate_team_news
from engpoly.ai.schemas import Extraction
from engpoly.betting import ledger
from engpoly.betting.executor import Executor
from engpoly.betting.planner import evaluate_game, plan_orders, review_open_orders
from engpoly.betting.risk import RiskManager
from engpoly.config import Settings, load_settings
from engpoly.data import fpl as fpl_api
from engpoly.data import polymarket as pm_api
from engpoly.data.api_football import ApiFootball, QuotaExceeded
from engpoly.data.football_data_org import FootballDataOrg
from engpoly.data.football_data_uk import load_league, season_teams
from engpoly.data.odds_api import OddsApi, latest_market_probs
from engpoly.model.availability import PlayerAvail, combine_probabilities, fpl_play_prob
from engpoly.model.calibration import IsotonicCalibrator
from engpoly.model.discipline import CardModel, fit_card_model
from engpoly.model.dixon_coles import DCParams, fit_dixon_coles, promotion_priors
from engpoly.model.pipeline import MatchInputs, forecast_match
from engpoly.reports.report import match_header, rows_for_game, write_report
from engpoly.storage import DB, utcnow_iso
from engpoly.utils.locks import FileLock
from engpoly.utils.teams import resolver_from_settings

log = logging.getLogger(__name__)


def prev_season(code: str) -> str:
    a, b = int(code[:2]), int(code[2:])
    return f"{(a - 1) % 100:02d}{(b - 1) % 100:02d}"


@dataclass
class Context:
    cfg: Settings
    db: DB

    @classmethod
    def create(cls, config_path: str | None = None) -> "Context":
        cfg = load_settings(config_path)
        return cls(cfg=cfg, db=DB(cfg.path("db_path", "data/engpoly.db")))

    @property
    def resolver(self):
        if not hasattr(self, "_resolver"):
            self._resolver = resolver_from_settings(self.cfg)
        return self._resolver

    @property
    def models_dir(self) -> Path:
        d = self.cfg.data_dir / "models"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def cache_dir(self) -> Path:
        d = self.cfg.data_dir / "cache"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def league_cfg(self, league: str) -> dict:
        return self.cfg.leagues[league]

    def leagues(self, only: list[str] | None = None) -> list[str]:
        ls = list(self.cfg.leagues)
        return [l for l in ls if not only or l in only]


# ====================================================================== 数据
def load_matches(ctx: Context, league: str, offline: bool = True) -> pd.DataFrame:
    lc = ctx.league_cfg(league)
    return load_league(lc["fd_code"], ctx.cfg.get("seasons", []), ctx.cfg.data_dir,
                       current_season=ctx.cfg.get("current_season"), resolver=ctx.resolver, offline=offline)


def load_matches_live(ctx: Context, league: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """实时拟合用：football-data 的比赛，加上 ESPN 里已完赛、还没进 football-data 的比赛（比分、射门）。
    football-data 一般要隔几天才更新；回测不需要补（历史数据是全的），所以只在实时拟合时用。
    补进来的行 source = "espn"，没有红黄牌、xG 等列。"""
    m = load_matches(ctx, league)
    m = m.assign(source=m["source"] if "source" in m else "football-data")
    lc = ctx.league_cfg(league)
    if not lc.get("espn_league") or not bool(ctx.cfg.get("data.espn_results_supplement", True)):
        return m
    from engpoly.data import espn
    now = now or pd.Timestamp.now(tz="UTC")
    done = m.dropna(subset=["hg", "ag"])
    last = pd.to_datetime(done["date"]).max() if len(done) else now.tz_localize(None) - pd.Timedelta(days=14)
    since = min(pd.Timestamp(last) - pd.Timedelta(days=3), now.tz_localize(None) - pd.Timedelta(days=14))
    try:
        r = espn.recent_results(lc["espn_league"], since, now.tz_localize(None), ctx.resolver, ctx.cache_dir)
    except Exception as exc:
        log.error("ESPN 最近赛果读取失败（%s），这次拟合缺最近几天的比赛：%s", league, exc)
        m.attrs["data_warning"] = f"ESPN 最近赛果读取失败，最近的比赛可能没有计入：{type(exc).__name__}"
        return m
    if r.empty:
        return m
    have = {(h, a, pd.Timestamp(d).normalize()) for h, a, d in zip(done["home"], done["away"], pd.to_datetime(done["date"]))}
    def _known(x) -> bool:
        d0 = pd.Timestamp(x["date"]).normalize()
        return any((x["home"], x["away"], d0 + pd.Timedelta(days=k)) in have for k in (-1, 0, 1))
    # 逐行算成普通的 bool 列表：筛完一行不剩时，pandas 3 的 map 会退回字符串类型，& 直接抛 TypeError
    keep = [not _known(x) and ctx.resolver.is_canonical(x["home"]) and ctx.resolver.is_canonical(x["away"])
            for _, x in r.iterrows()]
    new = r[pd.Series(keep, index=r.index, dtype=bool)]
    if new.empty:
        return m
    new = new.drop(columns=["event_id", "kickoff_utc"]).assign(season=ctx.cfg.get("current_season"), source="espn")
    log.info("%s：用 ESPN 补上 %d 场还没进 football-data 的比赛（最晚 %s）", league, len(new), new["date"].max())
    return pd.concat([m, new], ignore_index=True).sort_values("date").reset_index(drop=True)


def update_data(ctx: Context, leagues: list[str] | None = None) -> dict[str, int]:
    out = {}
    for lg in ctx.leagues(leagues):
        df = load_matches(ctx, lg, offline=False)
        out[lg] = len(df)
        cur = ctx.cfg.get("current_season")
        n_cur = int((df["season"] == cur).sum())
        n_xg = int(df["hxg"].notna().sum())
        log.info("%s：共 %d 场（本赛季 %d 场，含 xG %d 场）", lg, len(df), n_cur, n_xg)
    try:
        fpl_api.fetch_bootstrap(ctx.cache_dir)
        fpl_api.fetch_fixtures(ctx.cache_dir)
        log.info("FPL 数据已更新")
    except Exception as exc:
        log.warning("FPL 更新失败：%s", exc)
    return out


# ====================================================================== 模型
def _current_teams(ctx: Context, league: str, matches: pd.DataFrame) -> list[str]:
    cur = ctx.cfg.get("current_season")
    teams = season_teams(matches, cur)
    if len(teams) >= 18:
        return teams
    # 赛季刚开始：用赛程补全
    extra: set[str] = set(teams)
    if ctx.league_cfg(league).get("has_fpl"):
        try:
            boot = fpl_api.fetch_bootstrap(ctx.cache_dir)
            extra |= {t for t in fpl_api.team_map(boot, ctx.resolver).values() if t}
        except Exception:
            pass
    token = ctx.cfg.env("FOOTBALL_DATA_ORG_TOKEN")
    if token and len(extra) < 18:
        try:
            fx = FootballDataOrg(token, ctx.resolver).upcoming(ctx.league_cfg(league)["fdorg_code"], days=30)
            extra |= set(fx["home"]) | set(fx["away"])
        except Exception as exc:
            log.warning("football-data.org 赛程失败：%s", exc)
    return sorted(t for t in extra if t)


def model_params(ctx: Context, league: str, use_overrides: bool = True) -> dict:
    """基础模型参数：model 段的通用设置，加上（可选）该联赛通过模型改进判定的专用参数 model.league_overrides。"""
    mc = dict(ctx.cfg.get("model", {}) or {})
    ov = (mc.pop("league_overrides", None) or {}).get(league, {}) if use_overrides else {}
    mc.pop("league_overrides", None)
    return {**mc, **(ov or {})}


def fit_models(ctx: Context, league: str, ref_date: pd.Timestamp | None = None,
               matches: pd.DataFrame | None = None, save: bool = True,
               use_overrides: bool = True) -> tuple[DCParams, CardModel]:
    m = matches if matches is not None else load_matches_live(ctx, league)
    data_warning = m.attrs.get("data_warning")
    ref = ref_date or pd.Timestamp.now(tz="Europe/London").tz_localize(None)
    # 只用拟合时已经踢完的比赛：开球时间早于拟合时点 2 小时以上（计划 2.2）
    m = m[pd.to_datetime(m["date"]) <= ref - pd.Timedelta(hours=2)]
    cur = ctx.cfg.get("current_season")
    prev = prev_season(cur)
    cur_teams = _current_teams(ctx, league, m)
    prev_same = season_teams(m, prev)
    prev_upper: list[str] = []
    if league == "ELC" and "EPL" in ctx.cfg.leagues:
        try:
            prev_upper = season_teams(load_matches(ctx, "EPL"), prev)
        except Exception:
            prev_upper = []
    prev_lower: list[str] = []
    if league == "EPL" and "ELC" in ctx.cfg.leagues:
        try:
            prev_lower = season_teams(load_matches(ctx, "ELC"), prev)
        except Exception:
            prev_lower = []
    priors = promotion_priors(league, cur_teams, prev_same, prev_upper, ctx.cfg.get(f"model.priors.{league}", {}))
    mc = model_params(ctx, league, use_overrides)
    dc = fit_dixon_coles(m, ref, league, half_life_days=float(mc.get("half_life_days", 240)),
                         goals_weight=float(mc.get("goals_weight", 0.4)), ridge=float(mc.get("ridge", 3.0)),
                         lookback_days=float(mc.get("lookback_days", 1100)), priors=priors, extra_teams=cur_teams,
                         rho_bounds=tuple(mc.get("rho_bounds", (-0.25, 0.25))),
                         shots_weight=float(mc.get("shots_weight", 0.0)), off_ratio=float(mc.get("off_ratio", 0.0)),
                         total_shrink=float(mc.get("total_shrink", 1.0)))
    # 升班马（英超）在上赛季英冠数据里、降级队（英冠）在上赛季英超数据里出现过，才算核实过
    dc.verified_new_teams = sorted(t for t in priors if t in set(prev_lower) | set(prev_upper))
    done = m.dropna(subset=["hg", "ag"])
    dc.train_cutoff = str(pd.to_datetime(done["date"]).max()) if len(done) else None
    dc.data_warning = data_warning          # 随预测一起写进影子记录，评估时可以把这些比赛分出来
    cc = ctx.cfg.get("cards", {})
    m_cards = m[m["source"] != "espn"] if "source" in m else m   # ESPN 补的比赛没有红黄牌
    cards = fit_card_model(m_cards, ref, league, team_prior_matches=float(cc.get("team_prior_matches", 30)),
                           ref_prior_matches=float(cc.get("ref_prior_matches", 20)),
                           gamma_team=float(cc.get("gamma_team", 1.0)), gamma_ref=float(cc.get("gamma_ref", 0.8)))
    if save:
        dc.to_json(ctx.models_dir / f"{league}_dc.json")
        cards.to_json(ctx.models_dir / f"{league}_cards.json")
    if priors:
        log.info("%s 升降级先验：%s", league, priors)
    return dc, cards


def load_models(ctx: Context, league: str, max_age_days: float = 7.0) -> tuple[DCParams, CardModel]:
    p_dc, p_cards = ctx.models_dir / f"{league}_dc.json", ctx.models_dir / f"{league}_cards.json"
    if p_dc.exists() and p_cards.exists():
        dc = DCParams.from_json(p_dc)
        age = (pd.Timestamp.now() - pd.Timestamp(dc.ref_date)).days
        mc = model_params(ctx, league)
        same = (abs(dc.half_life_days - float(mc.get("half_life_days", 240))) < 1e-9
                and abs(dc.ridge - float(mc.get("ridge", 3.0))) < 1e-9
                and abs(dc.shots_weight - float(mc.get("shots_weight", 0.0))) < 1e-9
                and abs(dc.total_shrink - float(mc.get("total_shrink", 1.0))) < 1e-9)
        if age <= max_age_days and dc.team_matches and same:   # 旧版保存的、参数和配置不一致的都重新拟合
            return dc, CardModel.from_json(p_cards)
    return fit_models(ctx, league)


# ====================================================================== 赔率
def _ops(ctx: Context, key: str, default):
    """运维参数（config 的顶层 ops 段，不进任何配置哈希）。"""
    cfg = getattr(ctx, "cfg", None)
    if cfg is None:
        return default
    v = (cfg.get("ops", {}) or {}).get(key)
    return default if v is None else v


def _num_or_none(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _odds_quota_path(ctx: Context) -> Path:
    return ctx.cfg.data_dir / "odds_quota.json"


def _read_odds_quota(ctx: Context) -> dict:
    p = _odds_quota_path(ctx)
    try:
        d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        d = {}
    return d if isinstance(d, dict) else {}


def _write_odds_quota(ctx: Context, remaining, league: str | None = None, source: str = "odds") -> None:
    d = _read_odds_quota(ctx)
    now = utcnow_iso()
    if _num_or_none(remaining) is not None:
        d.update(remaining=int(_num_or_none(remaining)), time=now, source=source)
    if league:
        d.setdefault("leagues", {})[league] = now
    p = _odds_quota_path(ctx)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def _odds_remaining_free(key: str) -> float | None:
    """The Odds API 的 /sports 不消耗额度：只用来刷新剩余额度（额度用完后的新周期能自动恢复取赔率）。"""
    from engpoly.utils.http import request
    _, hdr = request("GET", "https://api.the-odds-api.com/v4/sports", params={"apiKey": key})
    return _num_or_none(hdr.get("x-requests-remaining"))


def _latest_odds_time(ctx: Context, league: str, quota: dict) -> pd.Timestamp | None:
    df = ctx.db.query("SELECT MAX(snapshot_utc) AS t FROM odds_snapshots WHERE league=?", (league,))
    times = [pd.Timestamp(t) for t in (df["t"].iloc[0] if len(df) else None,
                                       (quota.get("leagues") or {}).get(league)) if t]
    times = [t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC") for t in times]
    return max(times) if times else None


def snapshot_odds(ctx: Context, leagues: list[str] | None = None, min_age_min: float | None = None) -> int:
    """Pinnacle 赔率快照（The Odds API，每个联赛每次 2 个额度）。护栏（A5，`ops` 段）：
    - 上次记录的剩余额度 ≤ ops.odds_reserve（默认 10）→ 整次跳过；记录超过 ops.odds_quota_recheck_h（默认 24）
      小时时，先用不耗额度的 /sports 刷新剩余额度再判断；
    - 某联赛最新快照距今不到 min_age_min（默认 ops.odds_min_age_min = 30 分钟）→ 跳过这个联赛。
    每次调用后把剩余额度写到 data/odds_quota.json。"""
    key = ctx.cfg.env("ODDS_API_KEY")
    if not key:
        log.warning("没有 ODDS_API_KEY，跳过庄家赔率（会按“无市场数据”提高门槛）")
        return 0
    reserve = float(_ops(ctx, "odds_reserve", 10))
    min_age = float(_ops(ctx, "odds_min_age_min", 30) if min_age_min is None else min_age_min)
    quota = _read_odds_quota(ctx)
    rem = _num_or_none(quota.get("remaining"))
    if rem is not None and rem <= reserve:
        age_h = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(quota.get("time"))).total_seconds() / 3600 \
            if quota.get("time") else 1e9
        if age_h >= float(_ops(ctx, "odds_quota_recheck_h", 24)):
            try:
                fresh = _odds_remaining_free(key)
            except Exception as exc:
                log.warning("刷新 The Odds API 剩余额度失败：%s", exc)
                fresh = None
            if fresh is not None:
                _write_odds_quota(ctx, fresh, source="sports")
                rem = fresh
        if rem <= reserve:
            log.warning("The Odds API 剩余额度 %g ≤ 保留 %g（记录于 %s），本次不取赔率", rem, reserve, quota.get("time"))
            return 0
    api = OddsApi(key, ctx.resolver)
    n = 0
    now = pd.Timestamp.now(tz="UTC")
    for lg in ctx.leagues(leagues):
        last = _latest_odds_time(ctx, lg, quota)
        if last is not None and min_age > 0 and now - last < pd.Timedelta(minutes=min_age):
            log.info("%s 最新赔率快照在 %.0f 分钟前（< %g 分钟），这次不取", lg, (now - last).total_seconds() / 60, min_age)
            continue
        df = api.snapshot(ctx.db, lg, ctx.league_cfg(lg)["odds_api_sport"], ctx.cfg.get("market.odds_regions", "eu"),
                          ctx.cfg.get("market.odds_markets", "h2h,totals"), ctx.cfg.get("market.bookmakers", "pinnacle"))
        n += len(df)
        _write_odds_quota(ctx, api.remaining, lg)
        left = _num_or_none(api.remaining)
        if left is not None and left <= reserve:
            log.warning("The Odds API 剩余额度 %g ≤ 保留 %g，后面的联赛这次不取", left, reserve)
            break
    log.info("赔率快照 %d 行，剩余 credits：%s", n, api.remaining)
    return n


# ====================================================================== 比赛发现
def discover(ctx: Context, league: str, hours: float) -> list[pm_api.PolyGame]:
    lc = ctx.league_cfg(league)
    games = pm_api.discover_games(int(lc["polymarket_tag_id"]), lc["polymarket_sport"], ctx.resolver, hours)
    # 用赛程数据校正开球时间、补裁判
    fx = upcoming_fixtures(ctx, league, hours + 48)
    for g in games:
        if not g.home or not g.away or fx.empty:
            g.fixture_status = "missing"
            continue

        def near(df: pd.DataFrame) -> pd.DataFrame:
            if g.kickoff_utc is None or df.empty:
                return df
            return df[(df["kickoff_utc"] - g.kickoff_utc).abs() < pd.Timedelta(days=2)]

        cand = near(fx[(fx["home"] == g.home) & (fx["away"] == g.away)])
        if len(cand):
            g.kickoff_utc = cand["kickoff_utc"].iloc[0]
            g.kickoff_source, g.fixture_status = "fixtures", "matched"
            ref = cand["referee"].iloc[0] if "referee" in cand.columns else None
            g.referee = ref if isinstance(ref, str) and ref else None
        elif len(near(fx[(fx["home"] == g.away) & (fx["away"] == g.home)])):
            g.fixture_status = "reversed"
        else:
            g.fixture_status = "missing"
    return games


FIXTURES_CACHE_MAX_AGE_H = 24.0


def _fixtures_cache_path(ctx: Context, league: str) -> Path:
    return ctx.cache_dir / f"fixtures_{league}.json"


def _save_fixtures_cache(ctx: Context, league: str, df: pd.DataFrame, days: int) -> None:
    """football-data.org 赛程成功时存一份（A6）：接口短时故障时用它，开球时间仍算“赛程核实”。"""
    try:
        today = datetime.now(timezone.utc).date()
        rows = df.astype(object).where(df.notna(), None).to_dict("records")
        for r in rows:
            if r.get("kickoff_utc") is not None:
                r["kickoff_utc"] = pd.Timestamp(r["kickoff_utc"]).isoformat()
        payload = {"saved_utc": utcnow_iso(), "date_from": today.isoformat(),
                   "date_to": (today + timedelta(days=days)).isoformat(), "columns": list(df.columns), "rows": rows}
        p = _fixtures_cache_path(ctx, league)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(p)
    except Exception as exc:     # 缓存只是兜底，写不了不影响本次结果
        log.debug("赛程缓存写入失败 %s：%s", league, exc)


def _load_fixtures_cache(ctx: Context, league: str, days: int) -> pd.DataFrame | None:
    p = _fixtures_cache_path(ctx, league)
    try:
        d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError):
        return None
    if not d:
        return None
    age_h = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(d.get("saved_utc"))).total_seconds() / 3600
    if age_h > FIXTURES_CACHE_MAX_AGE_H:
        return None
    df = pd.DataFrame(d.get("rows") or [], columns=d.get("columns") or ["home", "away", "kickoff_utc", "referee"])
    if df.empty:
        return df
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True, errors="coerce")
    today = datetime.now(timezone.utc).date()
    day = df["kickoff_utc"].dt.date
    keep = (day >= today) & (day <= today + timedelta(days=days))     # 和接口 dateFrom / dateTo 一样的范围
    return df[keep].reset_index(drop=True)


def upcoming_fixtures(ctx: Context, league: str, hours: float) -> pd.DataFrame:
    token = ctx.cfg.env("FOOTBALL_DATA_ORG_TOKEN")
    lc = ctx.league_cfg(league)
    if token:
        days = max(1, math.ceil(hours / 24))
        try:
            fx = FootballDataOrg(token, ctx.resolver).upcoming(lc["fdorg_code"], days=days)
            _save_fixtures_cache(ctx, league, fx, days)
            return fx
        except Exception as exc:
            cached = _load_fixtures_cache(ctx, league, days)
            if cached is not None:
                log.warning("football-data.org 失败：%s；改用 %g 小时内的赛程缓存（%d 场）", exc,
                            FIXTURES_CACHE_MAX_AGE_H, len(cached))
                return cached
            log.warning("football-data.org 失败：%s", exc)
    if lc.get("has_fpl"):
        try:
            boot = fpl_api.fetch_bootstrap(ctx.cache_dir)
            fx = fpl_api.fixtures_df(fpl_api.fetch_fixtures(ctx.cache_dir), boot, ctx.resolver)
            now = pd.Timestamp.now(tz="UTC")
            fx = fx[(fx["kickoff_utc"] >= now - pd.Timedelta(hours=2)) & (fx["kickoff_utc"] <= now + pd.Timedelta(hours=hours))]
            return fx.assign(referee=None)
        except Exception as exc:
            log.warning("FPL 赛程失败：%s", exc)
    return pd.DataFrame(columns=["home", "away", "kickoff_utc", "referee"])


LAST_MATCH_CACHE_SEC = 30 * 60


def last_match_dates(ctx: Context) -> dict[str, pd.Timestamp]:
    """各队最近一场比赛时间（football-data.org 免费档：英超、英冠、欧冠）。用来算休息天数。
    结果在 ctx 上缓存 30 分钟（每轮扫描本来要调 3 次接口、限速 6.5 秒一次）；有赛事取不到时记 WARNING，
    这次的结果不缓存，下次重试。"""
    token = ctx.cfg.env("FOOTBALL_DATA_ORG_TOKEN")
    if not token:
        return {}
    hit = getattr(ctx, "_last_match_cache", None)
    if hit is not None and time.monotonic() - hit[0] < LAST_MATCH_CACHE_SEC:
        return dict(hit[1])
    api = FootballDataOrg(token, ctx.resolver)
    today = datetime.now(timezone.utc).date()
    out: dict[str, pd.Timestamp] = {}
    complete = True
    for comp in ("PL", "ELC", "CL"):
        try:
            df = api.matches(comp, today - timedelta(days=10), today, status="FINISHED")
        except Exception as exc:
            log.warning("最近赛果读取失败（%s）：%s；这些球队这次没有休息天数", comp, exc)
            complete = False
            continue
        for _, r in df.iterrows():
            for t in (r["home"], r["away"]):
                if t and (t not in out or r["kickoff_utc"] > out[t]):
                    out[t] = r["kickoff_utc"]
    if complete:
        try:
            ctx._last_match_cache = (time.monotonic(), dict(out))
        except AttributeError:      # 测试里的简化 ctx 可能不能加属性
            pass
    return out


# ====================================================================== 新闻
def trade_lock(ctx: Context, wait_seconds: float = 0.0) -> FileLock:
    """交易锁：scan --bet、cancel、settle、live-check 共用。macOS / Linux 用系统文件锁（flock）：持锁进程退出
    （包括崩溃）时自动释放，活着的进程不会因为时间长被接管；betting.trade_lock_stale_min（默认 10 分钟）
    只用于没有 flock 的 Windows 退回实现。"""
    stale = float(ctx.cfg.get("betting.trade_lock_stale_min", 10)) * 60
    return FileLock(ctx.cfg.data_dir / "trade.lock", stale_seconds=stale, wait_seconds=wait_seconds)


def run_news(ctx: Context, hours: float = 72, leagues: list[str] | None = None) -> dict[str, int]:
    """同一时间只跑一个：思考等级 max 时第一次可能要几个小时，定时任务会重叠。"""
    lock = FileLock(ctx.cfg.data_dir / "news.lock", stale_seconds=6 * 3600)
    if not lock.acquire():
        log.warning("上一次 engpoly news 还没跑完，这次跳过（锁文件 %s）", lock.path)
        return {"articles": 0, "players": 0, "events": 0, "skipped": 1}
    try:
        return _run_news(ctx, hours, leagues)
    finally:
        lock.release()


def _run_news(ctx: Context, hours: float, leagues: list[str] | None) -> dict[str, int]:
    from concurrent.futures import ThreadPoolExecutor

    from engpoly.ai.extractor import ArticleIn, NewsExtractor
    from engpoly.ai.llm import LLMClient
    from engpoly.data.news import collect_match_news, collect_team_news, store_articles

    settings = ctx.cfg.llm_settings()
    llm = LLMClient.from_settings(settings)
    ncfg = ctx.cfg.get("news", {})
    ext = NewsExtractor(llm, ctx.db, float(ncfg.get("evidence_min_ratio", 0.85)))
    gkey = ctx.cfg.env("GUARDIAN_API_KEY")
    feed_cache: dict = {}
    jobs: list[tuple[ArticleIn, list, bool]] = []
    match_leagues = set(ncfg.get("match_search_leagues", ["ELC"]) or [])
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        players, strict = pd.DataFrame(), True
        if lc.get("has_fpl"):
            try:
                players = fpl_api.players_df(fpl_api.fetch_bootstrap(ctx.cache_dir), ctx.resolver)
                players = players[players["status"] != "u"]
            except Exception as exc:
                log.warning("FPL 读取失败：%s", exc)
        elif lc.get("espn_league"):
            from engpoly.data import espn
            try:  # 英冠：ESPN 名单只用来统一球员写法，名单可能缺新援，所以不严格
                players, _ = espn.league_player_stats(lc["espn_league"], ctx.resolver, ctx.cache_dir)
                strict = False
            except Exception as exc:
                log.warning("ESPN 名单读取失败：%s", exc)
        for g in discover(ctx, lg, hours):
            if not g.home or not g.away:
                continue
            ko = g.kickoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ") if g.kickoff_utc is not None else ""
            if lg in match_leagues:  # 按场搜（英冠没有结构化伤病数据）
                kick = g.kickoff_utc.to_pydatetime() if g.kickoff_utc is not None else None
                by_team = collect_match_news(g.home, g.away, ctx.resolver, ncfg, kick)
            else:
                by_team = {t: collect_team_news(t, ctx.resolver, ncfg, gkey, feed_cache) for t in (g.home, g.away)}
            for team, opp in ((g.home, g.away), (g.away, g.home)):
                arts = by_team.get(team, [])
                store_articles(ctx.db, team, lg, arts)
                roster = []
                if not players.empty:
                    sub = players[players["team"] == team]
                    roster = list(zip(sub["full_name"], sub["position"]))
                for a in arts:
                    jobs.append((ArticleIn(a.key(team), team, opp, ko, a.source,
                                           a.published_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), a.title,
                                           a.body or a.summary), roster, strict))
    stats = {"articles": len(jobs), "players": 0, "events": 0}
    workers = max(1, int(settings.get("concurrency", 2)))
    log.info("新闻抽取：%d 篇，%s，并发 %d", len(jobs), llm.model, workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(lambda j: ext.extract(j[0], j[1], strict_roster=j[2]), jobs):
            stats["players"] += len(res.player_updates)
            stats["events"] += len(res.team_events)
    log.info("新闻：%s", stats)
    return stats


def team_news_from_db(ctx: Context, team: str, kickoff: pd.Timestamp, snapshot_utc: pd.Timestamp | None) -> TeamNews:
    days = int(ctx.cfg.get("news.lookback_days", 7))
    since = (kickoff - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    until = kickoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    df = ctx.db.query(
        "SELECT e.payload, n.published_utc, n.source FROM extractions e JOIN news_items n ON n.id = e.news_id "
        "WHERE e.team=? AND n.published_utc >= ? AND n.published_utc <= ?", (team, since, until))
    items = []
    for _, r in df.iterrows():
        try:
            ex = Extraction.model_validate(json.loads(r["payload"]))
        except Exception:
            continue
        if ex.relevant or ex.player_updates or ex.team_events:
            items.append(SourcedExtraction(ex, pd.Timestamp(r["published_utc"]), r["source"]))
    return aggregate_team_news(team, items, ctx.cfg.get("news", {}), kickoff, snapshot_utc)


# ====================================================================== 首发
def fixture_key(home: str, away: str, kickoff: pd.Timestamp) -> str:
    return f"{home}|{away}|{kickoff.strftime('%Y-%m-%d')}"


def run_lineups(ctx: Context, minutes_ahead: float = 65, leagues: list[str] | None = None) -> int:
    """读取开球前 minutes_ahead 分钟内比赛的首发（ESPN 公开接口，免费、无需 key）。"""
    from engpoly.data import espn

    now = pd.Timestamp.now(tz="UTC")
    days = sorted({now.strftime("%Y%m%d"), (now + pd.Timedelta(minutes=minutes_ahead)).strftime("%Y%m%d")})
    n = 0
    for lg in ctx.leagues(leagues):
        code = ctx.league_cfg(lg).get("espn_league")
        if not code:
            continue
        for day in days:
            try:
                fx = espn.fixtures(code, day, ctx.resolver)
            except Exception as exc:
                log.warning("ESPN 赛程读取失败（%s %s）：%s", lg, day, exc)
                continue
            for _, f in fx.iterrows():
                if pd.isna(f["kickoff_utc"]) or not f["home"] or not f["away"]:
                    continue
                mins = (f["kickoff_utc"] - now).total_seconds() / 60
                if not (-5 <= mins <= minutes_ahead):
                    continue
                fk = fixture_key(f["home"], f["away"], f["kickoff_utc"])
                if not ctx.db.query("SELECT 1 FROM lineups WHERE fixture_key=? LIMIT 1", (fk,)).empty:
                    continue
                try:
                    lu = espn.lineups(code, f["event_id"], ctx.resolver)
                except Exception as exc:
                    log.warning("ESPN 首发读取失败 %s vs %s：%s", f["home"], f["away"], exc)
                    continue
                if lu.empty:
                    continue  # 首发还没公布
                ctx.db.insert_rows("lineups", [{"fixture_key": fk, "team": r["team"], "player": r["player"],
                                                "is_starter": int(r["is_starter"]), "fetched_utc": utcnow_iso()}
                                               for _, r in lu.iterrows()])
                n += 1
    log.info("新读取首发 %d 场", n)
    return n


LINEUP_AUDIT_SQL = ("CREATE TABLE IF NOT EXISTS lineups_audit (fixture_key TEXT, team TEXT, player TEXT, "
                    "is_starter INTEGER, fetched_utc TEXT, kickoff_utc TEXT)")
LINEUP_WINDOW_SQL = ("CREATE TABLE IF NOT EXISTS lineup_window (created_utc TEXT, league TEXT, match_key TEXT, "
                     "kickoff_utc TEXT, token_id TEXT, family TEXT, sel_kind TEXT, sel_line REAL, bid REAL, ask REAL, "
                     "bid_size REAL, ask_size REAL)")


def _cached_games(ctx: Context, leagues: list[str] | None, cache: dict, now: pd.Timestamp, hours: float = 2.0,
                  max_age_s: float = 300.0) -> dict[str, list]:
    """A7 的分钟级记录用：Polymarket 比赛列表 5 分钟刷新一次（只有盘口每分钟取）。"""
    hit = cache.get("games")
    if hit is not None and (now - hit[0]).total_seconds() < max_age_s:
        return hit[1]
    games = {lg: [g for g in discover(ctx, lg, hours) if g.home and g.away and g.kickoff_utc is not None]
             for lg in ctx.leagues(leagues)}
    cache["games"] = (now, games)
    return games


def record_lineup_window(ctx: Context, leagues: list[str] | None, now: pd.Timestamp, cache: dict,
                         lo_min: float = 45.0, hi_min: float = 85.0) -> int:
    """A7（开关打开时才调用）：开球前 85 到 45 分钟的比赛，每分钟记一次胜平负和大 2.5 的买一卖一，
    回答“首发公布后 PM 多快调价、调多少”。写新表 lineup_window，不碰影子记录。"""
    games = _cached_games(ctx, leagues, cache, now)
    picks = []
    for lg, gs in games.items():
        for g in gs:
            mins = (g.kickoff_utc - now).total_seconds() / 60
            if not (lo_min <= mins <= hi_min):
                continue
            for m in g.markets:
                for o in m.outcomes:
                    s = o.selection
                    if s is None:
                        continue
                    if (s.family == "moneyline" and s.kind in ("home_win", "draw", "away_win")) or \
                            (s.family == "totals" and s.kind == "total_over" and abs((s.line or 0) - 2.5) < 1e-9):
                        picks.append((lg, g, o.token_id, s))
    if not picks:
        return 0
    books = pm_api.fetch_books([t for _, _, t, _ in picks])
    rows = []
    for lg, g, tok, s in picks:
        b = books.get(tok)
        rows.append({"created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "league": lg, "match_key": g.match_key,
                     "kickoff_utc": g.kickoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "token_id": tok, "family": s.family,
                     "sel_kind": s.kind, "sel_line": s.line,
                     "bid": b.best_bid if b else None, "ask": b.best_ask if b else None,
                     "bid_size": (b.bids[0][1] if b and b.bids else None), "ask_size": (b.asks[0][1] if b and b.asks else None)})
    ctx.db.execute(LINEUP_WINDOW_SQL)
    return ctx.db.insert_rows("lineup_window", rows)


def audit_lineups(ctx: Context, leagues: list[str] | None, now: pd.Timestamp, cache: dict,
                  minutes_before: float = 10.0, tol_min: float = 2.0) -> int:
    """A7（开关打开时才调用）：开球前约 10 分钟再读一次首发，存到 lineups_audit，用来统计临场换人的比例。
    不往 lineups 表里插（冻结的 lineup_for 会把两次结果并在一起）。"""
    from engpoly.data import espn

    games = _cached_games(ctx, leagues, cache, now)
    due = {lg for lg, gs in games.items()
           if any(abs((g.kickoff_utc - now).total_seconds() / 60 - minutes_before) <= tol_min for g in gs)}
    if not due:
        return 0
    ctx.db.execute(LINEUP_AUDIT_SQL)
    n = 0
    for lg in due:
        code = ctx.league_cfg(lg).get("espn_league")
        if not code:
            continue
        fx = espn.fixtures(code, now.strftime("%Y%m%d"), ctx.resolver)
        for _, f in fx.iterrows():
            if pd.isna(f["kickoff_utc"]) or not f["home"] or not f["away"]:
                continue
            if abs((f["kickoff_utc"] - now).total_seconds() / 60 - minutes_before) > tol_min:
                continue
            fk = fixture_key(f["home"], f["away"], f["kickoff_utc"])
            if not ctx.db.query("SELECT 1 FROM lineups_audit WHERE fixture_key=? LIMIT 1", (fk,)).empty:
                continue
            lu = espn.lineups(code, f["event_id"], ctx.resolver)
            if lu.empty:
                continue
            ctx.db.insert_rows("lineups_audit", [{"fixture_key": fk, "team": r["team"], "player": r["player"],
                                                  "is_starter": int(r["is_starter"]), "fetched_utc": utcnow_iso(),
                                                  "kickoff_utc": f["kickoff_utc"].strftime("%Y-%m-%dT%H:%M:%SZ")}
                                                 for _, r in lu.iterrows()])
            n += 1
    return n


def lineup_for(ctx: Context, home: str, away: str, kickoff: pd.Timestamp) -> dict[str, dict]:
    df = ctx.db.query("SELECT * FROM lineups WHERE fixture_key=?", (fixture_key(home, away, kickoff),))
    out: dict[str, dict] = {}
    for team, g in df.groupby("team"):
        out[str(team)] = {"starters": list(g[g["is_starter"] == 1]["player"]),
                          "bench": list(g[g["is_starter"] == 0]["player"]),
                          "fetched": pd.Timestamp(g["fetched_utc"].iloc[0])}
    return out


# ====================================================================== 球员可用性
def _apply_lineup(p: PlayerAvail, lu: dict | None, names: list[str]) -> PlayerAvail:
    if not lu:
        return p
    from engpoly.ai.extractor import match_player
    starters, bench = lu.get("starters", []), lu.get("bench", [])
    if any(match_player(n, starters) for n in names):
        p.play_prob, p.note = 1.0, "首发"
    elif any(match_player(n, bench) for n in names):
        p.play_prob, p.note = 0.3, "替补"
    else:
        p.play_prob, p.note = 0.0, "不在名单"
    p.info_utc = lu.get("fetched")
    return p


def epl_players(ctx: Context, team: str, players: pd.DataFrame, team_games: dict[str, int],
                news: TeamNews | None, lineup: dict | None) -> tuple[list[PlayerAvail], float | None]:
    from engpoly.ai.extractor import match_player
    sub = players[players["team"] == team]
    games = max(int(team_games.get(team, 0)), 1)
    status_map = ctx.cfg.get("availability.fpl_status_prob", {})
    shrink_games = 3.0
    pos_avg: dict[str, float] = {}
    if len(players):
        agg = (players.assign(x=players["xg"].fillna(0) + players["xa"].fillna(0), m90=players["minutes"] / 90.0)
               .groupby("position").agg(x=("x", "sum"), m90=("m90", "sum")))
        pos_avg = (agg["x"] / agg["m90"].clip(lower=1.0)).to_dict()
    team_xgi = float((sub["xg"].fillna(0) + sub["xa"].fillna(0)).sum()) / games if len(sub) else None
    news_names = list(news.players) if news else []
    out: list[PlayerAvail] = []
    now = pd.Timestamp.now(tz="UTC")
    for _, r in sub.iterrows():
        mins = float(r["minutes"] or 0)
        flagged = (r["status"] != "a") or (not pd.isna(r["chance_next"]) and r["chance_next"] < 100)
        news_hit = None
        if news_names:
            news_hit = match_player(r["full_name"], news_names) or match_player(r["name"], news_names)
        if mins <= 0 and not (news_hit and news.players[news_hit].returning):
            continue  # 本赛季没上过场：不在评分里，缺阵不影响；只有新闻说回归时才考虑
        if mins < 90 and not flagged and not news_hit and not lineup:
            continue
        x = float((r["xg"] if not pd.isna(r["xg"]) else 0) + (r["xa"] if not pd.isna(r["xa"]) else 0))
        xgi90 = (x + shrink_games * float(pos_avg.get(r["position"], 0.1))) / (mins / 90 + shrink_games)
        prob = fpl_play_prob(r["status"], None if pd.isna(r["chance_next"]) else float(r["chance_next"]), status_map)
        na = r.get("news_added")
        info = pd.Timestamp(na) if isinstance(na, str) and na else None
        if news_hit:
            pn = news.players[news_hit]
            age_fpl = (now - info).total_seconds() / 3600 if info is not None else 96.0
            age_news = (now - pn.latest_utc).total_seconds() / 3600
            prob = combine_probabilities([(prob, 1.0, age_fpl), (pn.prob, 0.8, age_news)])
            if info is None or pn.latest_utc > info:
                info = pn.latest_utc
        p = PlayerAvail(name=r["name"], team=team, position=r["position"], xgi90=xgi90,
                        minutes_share=min(1.0, mins / (90.0 * games)), play_prob=prob,
                        returning=bool(news_hit and news.players[news_hit].returning),
                        importance=news.players[news_hit].importance if news_hit else None,
                        source="fpl+news" if news_hit else "fpl", info_utc=info)
        out.append(_apply_lineup(p, (lineup or {}).get(team), [r["full_name"], r["name"]]))
    return out, team_xgi


def elc_players(ctx: Context, team: str, players: pd.DataFrame, team_games: dict[str, int],
                news: TeamNews | None, lineup: dict | None) -> tuple[list[PlayerAvail], float | None]:
    """英冠：没有 FPL。出场概率来自按场新闻（和首发），球员分量用 ESPN 本赛季数据
    （估算出场分钟、进球+助攻，向同位置平均收缩）。新闻里对不上 ESPN 名单的人按 AI 角色等级估算。"""
    from engpoly.ai.extractor import match_player
    sub = players[players["team"] == team] if len(players) else players
    if sub is None or sub.empty:
        return news_only_players(team, news, lineup), None
    games = max(int(team_games.get(team, 0)), 1)
    shrink = float(ctx.cfg.get("availability.espn_shrink_games", 5))
    agg = (players.assign(x=players["goals"] + players["assists"], m90=players["minutes"] / 90.0)
           .groupby("position").agg(x=("x", "sum"), m90=("m90", "sum")))
    pos_avg = (agg["x"] / agg["m90"].clip(lower=1.0)).to_dict()
    team_x = float((sub["goals"] + sub["assists"]).sum()) / games
    if team_x <= 0:
        return news_only_players(team, news, lineup), None
    names = list(sub["name"])

    def make(r, prob: float, **kw) -> PlayerAvail:
        m90 = float(r["minutes"]) / 90.0
        x = float(r["goals"] + r["assists"])
        return PlayerAvail(name=r["name"], team=team, position=r["position"],
                           xgi90=(x + shrink * float(pos_avg.get(r["position"], 0.1))) / (m90 + shrink),
                           minutes_share=min(1.0, float(r["minutes"]) / (90.0 * games)), play_prob=prob, **kw)

    out: list[PlayerAvail] = []
    used: set[str] = set()
    for n, pn in (news.players.items() if news else []):
        hit = match_player(n, names)
        if hit is None or hit in used:
            out.append(PlayerAvail(name=n, team=team, position=pn.position, play_prob=pn.prob,
                                   importance=pn.importance, out_duration=pn.out_duration, returning=pn.returning,
                                   source="news", info_utc=pn.latest_utc, note=pn.evidence))
            continue
        used.add(hit)
        out.append(make(sub[sub["name"] == hit].iloc[0], pn.prob, returning=pn.returning, importance=pn.importance,
                        out_duration=pn.out_duration, source="espn+news", info_utc=pn.latest_utc, note=pn.evidence))
    if lineup and lineup.get(team):
        for _, r in sub.iterrows():
            if r["name"] not in used and float(r["minutes"]) > 0:
                out.append(make(r, 1.0, source="espn"))
        out = [_apply_lineup(p, lineup.get(team), [p.name]) for p in out]
    return out, team_x


def news_only_players(team: str, news: TeamNews | None, lineup: dict | None,
                      injuries: pd.DataFrame | None = None, kickoff: pd.Timestamp | None = None,
                      window_hours: float = 36.0) -> list[PlayerAvail]:
    """英冠：没有 FPL，球员来自新闻抽取（和可选的 API-Football 伤病表），按角色等级估算影响。

    API-Football 的伤病表是整个赛季逐场的记录，只取这场比赛（开球前后 window_hours 内）的。
    """
    out: dict[str, PlayerAvail] = {}
    if news:
        for n, pn in news.players.items():
            out[n] = PlayerAvail(name=n, team=team, position=pn.position, play_prob=pn.prob,
                                 importance=pn.importance, out_duration=pn.out_duration, returning=pn.returning,
                                 source="news", info_utc=pn.latest_utc, note=pn.evidence)
    if injuries is not None and not injuries.empty and kickoff is not None and "date" in injuries.columns:
        dates = pd.to_datetime(injuries["date"], utc=True, errors="coerce")
        this = injuries[(injuries["team"] == team) & ((dates - kickoff).abs() <= pd.Timedelta(hours=window_hours))]
        for _, r in this.iterrows():
            name = str(r["player"])
            prob = 0.0 if str(r.get("type", "")).lower().startswith("missing") else 0.5
            if name not in out:
                out[name] = PlayerAvail(name=name, team=team, play_prob=prob, importance="unknown",
                                        source="api_football")
    if lineup and lineup.get(team):
        # 有首发时：只保留新闻里提到的人并按首发修正
        for p in out.values():
            _apply_lineup(p, lineup.get(team), [p.name])
    return list(out.values())


# ====================================================================== 伤停一览
def injury_report(ctx: Context, hours: float = 72, leagues: list[str] | None = None) -> pd.DataFrame:
    """未来比赛的伤停与调整：每行一名球员（来源、出场概率、出场份额、每 90 分钟进球+助攻、对 λ 的调整）。
    只读数据库里已抽取的新闻，不调用大模型。"""
    from engpoly.model.availability import team_lineup_adjustment

    av_cfg = ctx.cfg.get("availability", {})
    rows = []
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        players, team_games, injuries = _league_players(ctx, lg, lc)
        for g in discover(ctx, lg, hours):
            if not g.home or not g.away or g.kickoff_utc is None:
                continue
            lu = lineup_for(ctx, g.home, g.away, g.kickoff_utc)
            for team in (g.home, g.away):
                tn = team_news_from_db(ctx, team, g.kickoff_utc, None)
                if not players.empty and lc.get("has_fpl"):
                    ps, tx = epl_players(ctx, team, players, team_games, tn, lu)
                elif not players.empty:
                    ps, tx = elc_players(ctx, team, players, team_games, tn, lu)
                else:
                    ps, tx = news_only_players(team, tn, lu, injuries, g.kickoff_utc), None
                adj = team_lineup_adjustment(team, ps, tx, av_cfg)
                by_player: dict[str, dict[str, float]] = {}
                for it in adj.items:
                    d = by_player.setdefault(it.player, {"own": 0.0, "opp": 0.0})
                    d[it.target] += it.delta_log
                for p in ps:
                    d = by_player.get(p.name, {"own": 0.0, "opp": 0.0})
                    rows.append({"league": lg, "kickoff_utc": g.kickoff_utc, "match": f"{g.home} vs {g.away}",
                                 "team": team, "player": p.name, "position": p.position, "source": p.source,
                                 "play_prob": round(float(p.play_prob), 2),
                                 "share": round(float(p.minutes_share), 2) if p.xgi90 is not None else None,
                                 "ga90": round(float(p.xgi90), 2) if p.xgi90 is not None else None,
                                 "importance": p.importance, "returning": p.returning,
                                 "own_attack_pct": round(100 * (math.exp(d["own"]) - 1), 1),
                                 "opp_attack_pct": round(100 * (math.exp(d["opp"]) - 1), 1),
                                 "team_own_pct": round(100 * (adj.own_mult - 1), 1),
                                 "team_opp_pct": round(100 * (adj.opp_mult - 1), 1),
                                 "info_utc": p.info_utc, "note": (p.note or "")[:120]})
    return pd.DataFrame(rows)


# ====================================================================== 扫描
def _history_fn(token: str, start_ts: int, end_ts: int) -> pd.DataFrame:
    return pm_api.price_history(token, start_ts=start_ts, end_ts=end_ts, bucket_seconds=300)


def _trades_fn(condition_id: str, start_ts: int, end_ts: int) -> pd.DataFrame:
    """公开成交记录（纸面成交规则 trade 用）：一个市场两个代币在 [start, end] 内的成交。"""
    from engpoly.betting import pm_trades
    return pm_trades.fetch_trades(condition_id, pd.Timestamp(start_ts, unit="s", tz="UTC"),
                                  pd.Timestamp(end_ts, unit="s", tz="UTC"))


def _league_of(ctx: Context, match_key: str, league: str | None = None) -> str:
    if isinstance(league, str) and league:
        return league
    for lg, lc in (ctx.cfg.get("leagues", {}) or {}).items():
        if str(match_key).startswith(f"{lc.get('polymarket_sport', '')}-"):
            return lg
    return ""


def trade_blockers(ctx: Context, g: pm_api.PolyGame, dc: DCParams, has_market: bool) -> str | None:
    """T7：下单前核验。返回不下单的原因（None 表示可以下单）。paper 和 live 都适用。"""
    bet_cfg = ctx.cfg.get("betting", {})
    min_m = int(bet_cfg.get("min_team_matches", 5))
    reasons = []
    for t in (g.home, g.away):
        if not ctx.resolver.is_canonical(t):
            reasons.append(f"队名未识别：{t}")
        elif not dc.tradeable(t, min_m):
            reasons.append(f"{t} 在评分窗口内比赛不足 {min_m} 场，且不是核实过的升降级球队")
    if g.fixture_status == "reversed":
        reasons.append("主客方向与赛程相反")
    elif g.fixture_status != "matched":
        reasons.append("赛程里找不到这场比赛")
    if g.kickoff_source != "fixtures":
        reasons.append("开球时间未经赛程确认")
    if not has_market and bool(ctx.cfg.get("betting.require_bookmaker", True)):
        reasons.append("无庄家数据")
    max_h = float(bet_cfg.get("max_hours_before_kickoff", 24))
    if g.kickoff_utc is not None:
        hrs = (g.kickoff_utc - pd.Timestamp.now(tz="UTC")).total_seconds() / 3600
        if hrs > max_h:
            reasons.append(f"距开球超过 {max_h:g} 小时")
    return "；".join(reasons) or None


def live_gate_status(ctx: Context) -> dict:
    from engpoly.reports.perf import gate_status

    gcfg = ctx.cfg.get("betting.live_gate", {}) or {}
    if not bool(gcfg.get("enabled", True)):
        return {"ok": True, "reason": "实盘闸门已在配置中关闭", "disabled": True}
    return gate_status(ctx.db, gcfg)


def scan(ctx: Context, hours: float | None = None, mode: str = "dry", bet: bool = False,
         leagues: list[str] | None = None) -> dict[str, Path]:
    trading = bool(bet) and mode in ("paper", "live")
    lock = trade_lock(ctx) if trading else None
    if lock is not None and not lock.acquire():
        log.warning("另一个交易任务正在运行（%s），本次扫描跳过", lock.describe_holder())
        return {}
    try:
        return _scan(ctx, hours, mode if trading else "dry", trading, leagues,
                     heartbeat=lock.touch if lock is not None else None)
    finally:
        if lock is not None:
            lock.release()


def _scan(ctx: Context, hours: float | None, mode: str, trading: bool, leagues: list[str] | None,
          heartbeat=None) -> dict[str, Path]:
    hours = hours or float(ctx.cfg.get("betting.scan_hours_ahead", 72))
    bet_cfg = ctx.cfg.get("betting", {})
    tz = ctx.cfg.get("timezone", "Asia/Shanghai")
    executor = Executor(ctx.db, mode, bet_cfg, trades_fn=_trades_fn)
    allow_new = trading
    wallet = None
    if mode == "live":
        gate = live_gate_status(ctx)
        if gate.get("disabled"):
            log.warning("！！！实盘闸门已关闭：不检查纸面成绩和 live-check 就下真钱 ！！！")
        elif not gate["ok"]:
            log.error("实盘闸门未通过：%s。本次只管理已有挂单，不下新单。", gate["reason"])
            allow_new = False
        executor.reconcile_live()
        try:
            wallet = executor.wallet_balance()
        except Exception as exc:
            log.warning("查询钱包余额失败：%s（只用配置的 live_bankroll）", exc)
    elif mode == "paper":
        executor.finalize_paper_fills(_history_fn)
    risk = RiskManager(ctx.db, bet_cfg, mode, wallet) if trading else None
    equity = risk.state().equity if risk else float(bet_cfg.get("bankroll", 1000))
    open_all = ledger.resting(ledger.load_orders(ctx.db, mode, unsettled=True)) if trading else pd.DataFrame()
    if len(open_all):
        latest = pd.to_datetime(open_all["kickoff_utc"], utc=True).max()
        hours = max(hours, (latest - pd.Timestamp.now(tz="UTC")).total_seconds() / 3600 + 1)
    rest = last_match_dates(ctx) if ctx.cfg.env("FOOTBALL_DATA_ORG_TOKEN") else {}
    all_rows, headers, details = [], [], []
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        open_lg = open_all[[(_league_of(ctx, r["match_key"], r.get("league")) == lg) for _, r in open_all.iterrows()]] \
            if len(open_all) else open_all
        try:
            dc, cards = load_models(ctx, lg)
            games = discover(ctx, lg, hours)
            log.info("%s：Polymarket 上找到 %d 场比赛", lg, len(games))
            players, team_games, injuries = _league_players(ctx, lg, lc)
            token_ids = [o.token_id for g in games for m in g.markets for o in m.outcomes if o.selection is not None]
            books = pm_api.fetch_books(token_ids) if token_ids else {}
        except Exception as exc:
            log.exception("%s 读取数据出错：%s", lg, exc)
            if trading and len(open_lg):
                executor.cancel(open_lg, f"{lg} 数据出错，撤单保护", history_fn=_history_fn)
            continue
        calibrator = IsotonicCalibrator.load(ctx.models_dir / f"calibration_{lg}.json")
        seen: set[str] = set()
        for g in games:
            if heartbeat is not None:
                heartbeat()
            if not g.home or not g.away or g.kickoff_utc is None:
                continue
            seen.add(g.match_key)
            try:
                rows, header, det = _scan_game(ctx, lg, lc, g, dc, cards, books, players, team_games, injuries,
                                               rest, calibrator, executor, risk, equity, mode, trading, allow_new,
                                               bet_cfg, tz)
            except Exception as exc:
                log.exception("%s 处理出错：%s", g.match_key, exc)
                if trading and len(open_lg):
                    bad = open_lg[open_lg["match_key"] == g.match_key]
                    if len(bad):
                        executor.cancel(bad, f"定价出错，撤单保护：{exc}", books=books, history_fn=_history_fn)
                continue
            all_rows += rows
            headers.append(header)
            details += det
        if trading and len(open_lg):
            orphan = open_lg[~open_lg["match_key"].isin(seen)]
            if len(orphan):
                executor.cancel(orphan, "比赛已不在 Polymarket 列表中", history_fn=_history_fn)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    paths = write_report(all_rows, headers, details, ctx.cfg.report_dir, stamp)
    log.info("报告：%s", paths["html"])
    return paths


def _league_players(ctx: Context, lg: str, lc: dict) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame | None]:
    players = pd.DataFrame()
    team_games: dict[str, int] = {}
    if lc.get("has_fpl"):
        try:
            boot = fpl_api.fetch_bootstrap(ctx.cache_dir)
            players = fpl_api.players_df(boot, ctx.resolver)
            team_games = fpl_api.team_matches_played(
                fpl_api.fixtures_df(fpl_api.fetch_fixtures(ctx.cache_dir), boot, ctx.resolver))
        except Exception as exc:
            log.warning("FPL 读取失败：%s", exc)
    elif lc.get("espn_league") and bool(ctx.cfg.get("availability.use_espn_player_stats", True)):
        from engpoly.data import espn
        try:
            mins = ctx.cfg.get("availability.espn_minutes", {}) or {}
            players, team_games = espn.league_player_stats(
                lc["espn_league"], ctx.resolver, ctx.cache_dir,
                float(mins.get("start", 82)), float(mins.get("sub", 20)))
        except Exception as exc:
            log.warning("ESPN 球员数据读取失败（%s）：%s", lg, exc)
    injuries = None
    if not lc.get("has_fpl") and ctx.cfg.env("API_FOOTBALL_KEY") and bool(ctx.cfg.get("availability.use_api_football_injuries", True)):
        try:
            injuries = ApiFootball(ctx.cfg.env("API_FOOTBALL_KEY"), ctx.db, resolver=ctx.resolver,
                                   cache_dir=ctx.cache_dir).injuries(
                int(lc["api_football_league_id"]), int(ctx.cfg.get("api_football_season")))
        except Exception as exc:
            log.warning("API-Football 伤病失败：%s", exc)
    return players, team_games, injuries


def game_forecast(ctx, lg, lc, g, dc, cards, players, team_games, injuries, rest):
    """一场比赛的完整预测（基础模型 + 伤病、新闻、首发、红牌、休息天数）。扫描和影子记录共用。"""
    mk = latest_market_probs(ctx.db, g.home, g.away, float(ctx.cfg.get("market.max_snapshot_age_hours", 12)),
                             ctx.cfg.get("market.bookmakers", "pinnacle").split(",")[0],
                             ctx.cfg.get("market.devig_method", "power"))
    snap = pd.Timestamp(mk["snapshot_utc"]) if mk else None
    hn = team_news_from_db(ctx, g.home, g.kickoff_utc, snap)
    an = team_news_from_db(ctx, g.away, g.kickoff_utc, snap)
    lu = lineup_for(ctx, g.home, g.away, g.kickoff_utc)
    if not players.empty and lc.get("has_fpl"):
        hp, hx = epl_players(ctx, g.home, players, team_games, hn, lu)
        ap, ax = epl_players(ctx, g.away, players, team_games, an, lu)
    elif not players.empty:
        hp, hx = elc_players(ctx, g.home, players, team_games, hn, lu)
        ap, ax = elc_players(ctx, g.away, players, team_games, an, lu)
    else:
        hp, hx = news_only_players(g.home, hn, lu, injuries, g.kickoff_utc), None
        ap, ax = news_only_players(g.away, an, lu, injuries, g.kickoff_utc), None
    rh = (g.kickoff_utc - rest[g.home]).total_seconds() / 86400 if g.home in rest else None
    ra = (g.kickoff_utc - rest[g.away]).total_seconds() / 86400 if g.away in rest else None
    inp = MatchInputs(lg, g.home, g.away, g.kickoff_utc, g.referee, hp, ap, hx, ax, hn, an, rh, ra, mk)
    return forecast_match(inp, dc, cards, ctx.cfg, snapshot_utc=snap), mk, lu


def _record_adjust_items(ctx, lg: str, g, fc, lu) -> int:
    """调整明细（A8）：这场比赛这个状态（首发前 / 首发后）只留最后一次。写不进去不影响扫描。"""
    try:
        has_lu = int(bool(lu and lu.get(g.home) and lu.get(g.away)))
        base = dict(created_utc=utcnow_iso(), league=lg, match_key=g.match_key, home=g.home, away=g.away,
                    kickoff_utc=g.kickoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), has_lineup=has_lu,
                    lam_base_h=float(fc.lam_base[0]), lam_base_a=float(fc.lam_base[1]),
                    lam_adj_h=float(fc.lam_model[0]), lam_adj_a=float(fc.lam_model[1]))
        rows = [dict(base, team=it.team, player=it.player, kind=it.kind, target=it.target,
                     delta_log=float(it.delta_log), detail=str(it.detail)[:500], fresh=int(bool(it.fresh)))
                for it in fc.items]
        rows += [dict(base, kind="note", detail=str(n)[:500]) for n in fc.notes]
        ctx.db.execute("DELETE FROM adjust_items WHERE match_key=? AND has_lineup=?", (g.match_key, has_lu))
        if rows:
            ctx.db.insert_rows("adjust_items", rows)
        return len(rows)
    except Exception as exc:
        log.warning("调整明细写入失败 %s：%s", g.match_key, exc)
        return 0


def _scan_game(ctx, lg, lc, g, dc, cards, books, players, team_games, injuries, rest, calibrator, executor, risk,
               equity, mode, trading, allow_new, bet_cfg, tz):
    fc, mk, lu = game_forecast(ctx, lg, lc, g, dc, cards, players, team_games, injuries, rest)
    _record_adjust_items(ctx, lg, g, fc, lu)
    blocked = trade_blockers(ctx, g, dc, fc.has_market)
    game_books = books
    plans = []
    if trading:
        rows_open = ledger.resting(ledger.load_orders(ctx.db, mode, match_key=g.match_key, unsettled=True))
        if mode == "paper" and len(rows_open):
            executor.check_paper_fills(rows_open, books, _history_fn)
            rows_open = ledger.resting(ledger.load_orders(ctx.db, mode, match_key=g.match_key, unsettled=True))
        if mode == "live" and len(rows_open):
            own: dict[str, dict[float, float]] = {}
            for _, r in rows_open[rows_open["status"] == "live_open"].iterrows():
                left = float(r["size"]) - (ledger._num(r["filled_size"]) or 0.0)
                own.setdefault(str(r["token_id"]), {})
                own[str(r["token_id"])][float(r["price"])] = own[str(r["token_id"])].get(float(r["price"]), 0.0) + left
            game_books = {t: (b.without_own(own.get(t)) if t in own else b) for t, b in books.items()}
        cands = evaluate_game(g, fc, game_books, bet_cfg, calibrator, equity)
        cancels, kept = review_open_orders(rows_open, cands, bet_cfg, blocked)
        for row, reason in cancels:
            executor.cancel(pd.DataFrame([row]), reason, books=books, history_fn=_history_fn)
        if allow_new and not blocked:
            risk.refresh()
            pos = ledger.token_positions(risk.orders(), g.match_key)
            plans = plan_orders(g, fc, cands, bet_cfg, risk, equity, pos, kept, lg)
            for pl in plans:
                executor.place(pl, books.get(pl.token_id))
            risk.refresh()
    else:
        cands = evaluate_game(g, fc, game_books, bet_cfg, calibrator, equity)
        plans = [] if blocked else plan_orders(g, fc, cands, bet_cfg, None, equity, league=lg)
    if blocked:
        fc.notes.append(f"{g.home} vs {g.away} 不下单：{blocked}")
    ctx.db.insert_rows("forecasts", [{
        "created_utc": utcnow_iso(), "league": lg, "match_key": g.match_key, "home": g.home, "away": g.away,
        "kickoff_utc": g.kickoff_utc.isoformat(), "lam_home_model": fc.lam_model[0],
        "lam_away_model": fc.lam_model[1],
        "lam_home_market": fc.lam_market[0] if fc.lam_market else None,
        "lam_away_market": fc.lam_market[1] if fc.lam_market else None,
        "lam_home": fc.lam_final[0], "lam_away": fc.lam_final[1], "rho": fc.rho,
        "p_red_home": fc.p_red[0], "p_red_away": fc.p_red[1], "uncertain": int(fc.uncertain),
        "notes": json.dumps(fc.notes, ensure_ascii=False)}])
    rows = rows_for_game(lc.get("name", lg), g, fc, cands, plans, tz)
    det = [f"{it.team} {it.player}：{'本队进攻' if it.target == 'own' else '对手进攻'} "
           f"{math.expm1(it.delta_log):+.1%}（{it.detail}）{'【新消息】' if it.fresh else ''}"
           for it in fc.items if abs(it.delta_log) >= 0.003]
    return rows, match_header(fc), det + fc.notes


# ====================================================================== 撤单
def cancel_orders(ctx: Context, mode: str = "paper", *, minutes: float | None = None, all_: bool = False,
                  unknown: bool = False, everything: bool = False) -> dict:
    """撤单要等锁（最多 5 分钟），不能被卡住的扫描挡住。"""
    lock = trade_lock(ctx, wait_seconds=300)
    if not lock.acquire():
        log.error("5 分钟内没拿到交易锁（%s），撤单未执行", lock.describe_holder())
        return {"error": "lock"}
    try:
        ex = Executor(ctx.db, mode, ctx.cfg.get("betting", {}), trades_fn=_trades_fn)
        if everything:
            return ex.cancel_everything()
        if unknown:
            return ex.cancel_unknown([u["id"] for u in ex.reconcile_live()])
        if mode == "live":
            ex.reconcile_live()
        if all_:
            return {"cancelled": ex.cancel_all_ours(_history_fn)}
        due = ex.db.query("SELECT token_id FROM orders WHERE mode=? AND status IN ('paper_open','live_open')", (mode,))
        books = {}
        if len(due):
            try:
                books = pm_api.fetch_books(due["token_id"].astype(str).tolist())
            except Exception as exc:
                log.warning("读取订单簿失败：%s", exc)
        return {"cancelled": ex.cancel_due(minutes, books=books, history_fn=_history_fn)}
    finally:
        lock.release()


# ====================================================================== 纸面交易时段
CLOSE_GUARD_SEC = 150.0     # 扫描前：离下一个收盘时刻不足这么多秒，就先等到那一刻记收盘（A6）
CLOSE_TOL_SEC = 120.0       # 收盘记录允许的误差（shadow.CLOSE_TOL_MIN = 2 分钟）


def paper_session(ctx: Context, minutes: float = 30.0, interval_min: float = 5.0, leagues: list[str] | None = None,
                  odds: bool = True, odds_every_min: float = 0.0, lineups: bool = True, keep_orders: bool = False,
                  shadow: bool = True, clock=None, sleep=None, odds_min_age_min: float | None = None,
                  lineups_ahead_min: float = 65.0, lineup_poll_sec: float = 0.0) -> dict:
    """纸面交易时段：取赔率，然后每 interval_min 分钟（读首发 → 扫描：下新单、复核旧挂单），
    到时间后撤掉全部纸面挂单。没人盯着的时候不留挂单，纸面结果才和“每 5 分钟复核一次”的实际运行一致。
    shadow=True 时同时做影子记录：首发都公布了的比赛记一次，开球前 5 分钟按时记一次收盘盘口。
    odds_min_age_min：覆盖 ops.odds_min_age_min（联赛最新赔率快照不到这么多分钟就不取）。
    A7 开关（默认等于原来的行为）：lineups_ahead_min = 读开球前多少分钟内的首发（默认 65）；
    lineup_poll_sec > 0 时两次扫描之间每隔这么多秒读一次首发，读到新首发立刻做影子记录并马上扫描，
    同时写 lineup_window（开球前 85–45 分钟每次记胜平负、大 2.5 的盘口）和 lineups_audit（开球前约 10 分钟再读一次首发）。
    默认 0 = 关闭：这些都不做，也不建这两张表。"""
    from engpoly.research import shadow as shadow_mod

    clock = clock or time.time
    sleep = sleep or time.sleep
    t_start = clock()
    t_end = t_start + minutes * 60
    stats: dict = {"scans": 0, "odds_snapshots": 0, "lineups": 0, "errors": 0, "cancelled": None,
                   "shadow_post_lineup": 0, "shadow_close": 0}
    last_odds = None
    next_scan = t_start
    now_ts = lambda: pd.Timestamp(clock(), unit="s", tz="UTC")
    state = {"next_close": None, "last_tick": None}     # 最近一次算出的下一个收盘时刻（epoch 秒）、上次影子记录的时刻
    poll = bool(lineups) and float(lineup_poll_sec or 0) > 0
    next_poll = t_start + float(lineup_poll_sec) if poll else None
    if poll:
        stats.update(lineup_polls=0, lineup_window_rows=0, lineups_audit=0)
    poll_cache: dict = {}
    from engpoly.research import shadow_candidates as cand_mod
    cand_on = bool(shadow) and cand_mod.enabled(ctx)
    if cand_on:
        stats.update(candidate_rows=0, candidate_rounds=0, candidate_skipped_close=0, candidate_errors=0,
                     candidate_max_sec=0.0)

    def cand_tick() -> None:
        """A11：冻结的影子记录之后记候选（只报告）；离收盘不足 2 分钟跳过；出错不算时段错误。"""
        try:
            r = cand_mod.candidates_tick(ctx, leagues, now_ts(), state["next_close"])
            stats["candidate_rows"] += r["rows"]
            stats["candidate_skipped_close"] += r["skipped_close"]
            if r["matches"]:
                stats["candidate_rounds"] += 1
                stats["candidate_max_sec"] = max(stats["candidate_max_sec"], r["seconds"])
        except Exception as exc:
            stats["candidate_errors"] += 1
            log.warning("候选记录失败：%s", exc)

    def poll_lineups() -> int:
        """A7：两次扫描之间读首发；顺带记 lineup_window、lineups_audit。返回新读到首发的场数。"""
        n = 0
        stats["lineup_polls"] += 1
        try:
            n = int(run_lineups(ctx, lineups_ahead_min, leagues) or 0)
            stats["lineups"] += n
        except Exception as exc:
            stats["errors"] += 1
            log.warning("读取首发失败：%s", exc)
        for name, fn in (("lineup_window_rows", record_lineup_window), ("lineups_audit", audit_lineups)):
            try:
                stats[name] += int(fn(ctx, leagues, now_ts(), poll_cache) or 0)
            except Exception as exc:
                log.warning("%s 记录失败：%s", name, exc)
        return n

    def shadow_tick() -> float | None:
        """影子记录（冻结的 session_tick），再算下一个收盘时刻。"""
        try:
            tick = shadow_mod.session_tick(ctx, leagues, now_ts())
            stats["shadow_post_lineup"] += tick.get("post_lineup", 0)
            stats["shadow_close"] += tick.get("close", 0)
            nc = shadow_mod.next_close_time(ctx, leagues, now_ts())
            state["next_close"] = nc.timestamp() if nc is not None else None
        except Exception as exc:
            stats["errors"] += 1
            log.warning("影子记录失败：%s", exc)
        state["last_tick"] = clock()
        return state["next_close"]

    if shadow:
        try:
            nc = shadow_mod.next_close_time(ctx, leagues, now_ts())
            state["next_close"] = nc.timestamp() if nc is not None else None
        except Exception as exc:
            stats["errors"] += 1
            log.warning("影子记录失败：%s", exc)
    while True:
        t0 = clock()
        if poll and t0 >= next_poll - 1 and t0 < next_scan - 1:
            if poll_lineups() > 0:            # 读到新首发：马上记首发后影子记录，并把下一次扫描提前到现在
                if shadow:
                    shadow_tick()
                next_scan = clock()
            next_poll = clock() + float(lineup_poll_sec)
            t0 = clock()
        if t0 >= next_scan - 1:
            planned = t0
            # A6：一次扫描可能要几分钟。离下一个收盘时刻（开球前 5 分钟）不足 CLOSE_GUARD_SEC 秒，
            # 或刚过去不到允许的误差时，先睡到那一刻做影子记录，再扫描，收盘记录不会被慢扫描推出 3–7 分钟的窗口。
            nc0 = state["next_close"]
            if shadow and nc0 is not None and -CLOSE_TOL_SEC < nc0 - t0 < CLOSE_GUARD_SEC:
                sleep(max(0.0, nc0 - clock()))
                shadow_tick()
                t0 = clock()
            if odds and (last_odds is None or (odds_every_min > 0 and t0 - last_odds >= odds_every_min * 60)):
                try:
                    if odds_min_age_min is None:
                        snapshot_odds(ctx, leagues)
                    else:
                        snapshot_odds(ctx, leagues, min_age_min=odds_min_age_min)
                    stats["odds_snapshots"] += 1
                except Exception as exc:
                    stats["errors"] += 1
                    log.warning("赔率快照失败：%s", exc)
                last_odds = t0
            if lineups:
                try:
                    stats["lineups"] += int(run_lineups(ctx, lineups_ahead_min, leagues) or 0)
                except Exception as exc:
                    stats["errors"] += 1
                    log.warning("读取首发失败：%s", exc)
            try:
                scan(ctx, None, "paper", True, leagues)
                stats["scans"] += 1
            except Exception as exc:
                stats["errors"] += 1
                log.warning("扫描失败：%s", exc)
            next_scan = planned + interval_min * 60      # 扫描节拍按计划时刻排，不因为等收盘而整体后移
            if poll:
                next_poll = clock() + float(lineup_poll_sec)
        wake = next_scan
        if poll:
            wake = min(wake, next_poll)
        if shadow:
            # 刚做过影子记录（同一时刻，中间没花时间）就不重复做
            if state["last_tick"] is None or clock() - state["last_tick"] >= 1:
                shadow_tick()
            if cand_on:
                cand_tick()
            nc = state["next_close"]
            if nc is not None:
                wake = min(wake, max(nc, clock() + 1))
        if wake >= t_end:
            break
        sleep(max(0.0, wake - clock()))
    if not keep_orders:
        stats["cancelled"] = cancel_orders(ctx, "paper", all_=True)
    open_rows = ledger.resting(ledger.load_orders(ctx.db, "paper", unsettled=True))
    stats["open_after"] = int(len(open_rows))
    log.info("纸面交易时段结束：%s", stats)
    return stats


def decision_coverage(ctx: Context, leagues: list[str] | None, now: pd.Timestamp) -> dict:
    """决策批次跑完后核对（A8）：赛程里属于这一批的比赛（和 shadow.decision_batch 同样的条件）有几场、
    其中几场有决策记录。只读；在批次之后调用，不推迟决策时点。"""
    from engpoly.research import shadow as sh

    out = {}
    for lg in ctx.leagues(leagues):
        games = [g for g in discover(ctx, lg, 24 * 7) if g.home and g.away and g.kickoff_utc is not None
                 and g.kickoff_utc > now + pd.Timedelta(hours=1)
                 and abs((sh._decision_time(g.kickoff_utc) - now).total_seconds()) <= sh.DECISION_TOL_H * 3600]
        out[lg] = {"eligible": len(games), "recorded": sum(1 for g in games if sh.recorded(ctx, "decision", g.match_key))}
    return out


# ====================================================================== 结算
def settle(ctx: Context) -> pd.DataFrame:
    lock = trade_lock(ctx)
    if not lock.acquire():
        log.warning("另一个交易任务正在运行，本次结算跳过")
        return pd.DataFrame()
    try:
        return _settle(ctx)
    finally:
        lock.release()


CLOSE_MAX_SPREAD = 0.04       # 收盘价只用价差 ≤ 4 分的盘口（与 docs/D段登记.md 第 3 节一致）
CLOSE_PRE_WINDOW_MIN = 30.0   # pre_close：开球前 30 分钟内
CLOSE_HISTORY_LEAD_MIN = 5.0  # 没有影子记录时：取价格历史里开球前 5 分钟或更早的最后一个点


def closing_price_with_source(db: DB | None, token_id: str, kickoff: pd.Timestamp) -> tuple[float | None, str | None]:
    """收盘价和它的来源（A3）。

    1. 影子记录里这个代币的 close 记录（早于开球、价差 ≤ 4 分）→ 买一卖一中间价，来源 shadow_close；
    2. 否则开球前 30 分钟内最后一条价差合格的 pre_close → shadow_pre_close；
    3. 有 close / pre_close 记录、但没有一条价差合格 → None（盘口太薄，没有可信的收盘价）；
    4. 完全没有这两类记录（时段没在跑）→ 价格历史里 time ≤ 开球 − 5 分钟的最后一个点 → history；也没有就 None。
    价格历史按 5 分钟一个点，开球时间都落在点上：开球那一刻的点常是做市商撤单后的价格，所以不取。
    """
    ko = pd.Timestamp(kickoff)
    ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko.tz_convert("UTC")
    if db is not None:
        recs = db.query("SELECT kind, created_utc, bid, ask FROM shadow_records WHERE token_id=? "
                        "AND kind IN ('close','pre_close')", (str(token_id),))
        if len(recs):
            recs = recs.assign(t=pd.to_datetime(recs["created_utc"], utc=True, errors="coerce"),
                               bid=pd.to_numeric(recs["bid"], errors="coerce"),
                               ask=pd.to_numeric(recs["ask"], errors="coerce"))
            before = recs[recs["t"] < ko]
            if len(before):
                ok = before[before["bid"].notna() & before["ask"].notna()
                            & ((before["ask"] - before["bid"]) <= CLOSE_MAX_SPREAD + 1e-9)].sort_values("t")
                close = ok[ok["kind"] == "close"]
                if len(close):
                    r = close.iloc[-1]
                    return float((r["bid"] + r["ask"]) / 2), "shadow_close"
                pre = ok[(ok["kind"] == "pre_close") & (ok["t"] >= ko - pd.Timedelta(minutes=CLOSE_PRE_WINDOW_MIN))]
                if len(pre):
                    r = pre.iloc[-1]
                    return float((r["bid"] + r["ask"]) / 2), "shadow_pre_close"
                return None, None
    try:
        hist = _history_fn(token_id, int((ko - pd.Timedelta(days=3)).timestamp()),
                           int((ko + pd.Timedelta(minutes=10)).timestamp()))
    except Exception as exc:
        log.debug("收盘价读取失败 %s：%s", token_id, exc)
        return None, None
    pre = hist[hist["time"] <= ko - pd.Timedelta(minutes=CLOSE_HISTORY_LEAD_MIN)] if not hist.empty else hist
    return (float(pre["price"].iloc[-1]), "history") if len(pre) else (None, None)


def _closing_price(token_id: str, kickoff: pd.Timestamp, db: DB | None = None) -> float | None:
    return closing_price_with_source(db, token_id, kickoff)[0]


def _settle(ctx: Context) -> pd.DataFrame:
    """T11：盈亏只依赖结算价和成交量；收盘价和 CLV 分开补。

    paper 挂单的成交量要靠价格历史判定，没确认前不结算；live 单向交易所查询成交量。
    """
    bet_cfg = ctx.cfg.get("betting", {})
    paper_ex = Executor(ctx.db, "paper", bet_cfg, trades_fn=_trades_fn)
    paper_ex.cancel_due(history_fn=_history_fn)
    paper_ex.finalize_paper_fills(_history_fn)
    has_live = not ctx.db.query("SELECT 1 FROM orders WHERE mode='live' AND settled_utc IS NULL LIMIT 1").empty
    live_ex = Executor(ctx.db, "live", bet_cfg) if has_live else None
    if live_ex is not None:
        try:
            live_ex.cancel_due()
            live_ex.reconcile_live()
        except Exception as exc:
            log.error("live 对账失败：%s（live 单本次只用已确认的成交量）", exc)
    if live_ex is not None and live_ex.last_reconcile_ok:
        # 本轮对账成功跑完、仍无法确认的单：比赛结束且已结算后标为未决，盈亏按保守口径（输了按全额亏，赢了不算）
        stuck = ctx.db.query("SELECT * FROM orders WHERE mode='live' AND settled_utc IS NULL "
                             "AND status IN ('live_submitting','live_error')")
        for _, o in stuck.iterrows():
            ko = pd.Timestamp(o["kickoff_utc"])
            ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko
            if pd.Timestamp.now(tz="UTC") <= ko + pd.Timedelta(hours=2):
                continue
            payout = pm_api.token_payout(str(o["market_id"]), str(o["token_id"]))
            if payout is None:
                continue
            fee = float(o["fee_per_share"]) if pd.notna(o.get("fee_per_share")) else 0.0
            pnl = min(0.0, float(o["size"]) * (payout - float(o["price"]) - fee))
            ctx.db.update("orders", "order_ref", o["order_ref"], status="live_unresolved", settled_utc=utcnow_iso(),
                          pnl=pnl)
            log.error("live 订单 %s 下单结果始终无法确认，按保守口径记盈亏 %.2f 并标为未决：请到 Polymarket 网页核对持仓",
                      o["label"], pnl)
    df = ctx.db.query("SELECT * FROM orders WHERE mode IN ('paper','live') AND settled_utc IS NULL AND status IN "
                      "('paper_filled','paper_cancelled','paper_expired','live_filled','live_cancelled','live_expired',"
                      "'live_open')")
    now = pd.Timestamp.now(tz="UTC")
    done = []
    for _, o in df.iterrows():
        ko = pd.Timestamp(o["kickoff_utc"])
        ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko
        if now < ko + pd.Timedelta(hours=2):
            continue
        payout = pm_api.token_payout(str(o["market_id"]), str(o["token_id"]))
        if payout is None:
            continue  # 还没结算
        if o["mode"] == "paper":
            if pd.isna(o["fill_checked_utc"]):
                continue  # 成交量还没确认（等价格历史）
            filled = float(o["filled_size"] or 0.0)
        elif pd.notna(o["fill_checked_utc"]) and pd.notna(o["filled_size"]):
            filled = float(o["filled_size"])
        else:
            filled = live_ex.filled_size(str(o["exchange_order_id"])) if (live_ex and o["exchange_order_id"]) else None
            if filled is None:
                log.warning("无法确认实盘成交量：%s（下次重试）", o["label"])
                continue
        fee = float(o["fee_per_share"]) if pd.notna(o.get("fee_per_share")) else 0.0
        pnl = filled * (payout - float(o["price"]) - fee)
        closing, csrc = closing_price_with_source(ctx.db, str(o["token_id"]), ko)
        status = o["status"]
        if status == "live_open":   # 开赛时交易所已自动撤单：按成交量收尾，不再当作挂单
            status = "live_filled" if filled >= float(o["size"]) - 1e-6 else "live_expired"
        ctx.db.update("orders", "order_ref", o["order_ref"], pnl=pnl, filled_size=filled, settled_utc=utcnow_iso(),
                      closing_price=closing, closing_source=csrc, status=status,
                      fill_checked_utc=o["fill_checked_utc"] if pd.notna(o["fill_checked_utc"]) else utcnow_iso())
        done.append({"选项": o["label"], "模式": o["mode"], "下单价": o["price"], "成交股数": filled,
                     "结算价": payout, "盈亏": round(pnl, 4), "收盘价": closing, "收盘价来源": csrc,
                     "CLV": None if closing is None else round(closing - float(o["price"]) - fee, 4)})
    # 之前没取到收盘价的，补一次（只补最近 14 天）
    miss = ctx.db.query("SELECT order_ref, token_id, kickoff_utc FROM orders WHERE settled_utc IS NOT NULL "
                        "AND closing_price IS NULL AND filled_size > 0")
    for _, o in miss.iterrows():
        ko = pd.Timestamp(o["kickoff_utc"])
        ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko
        if now - ko > pd.Timedelta(days=14):
            continue
        c, csrc = closing_price_with_source(ctx.db, str(o["token_id"]), ko)
        if c is not None:
            ctx.db.update("orders", "order_ref", o["order_ref"], closing_price=c, closing_source=csrc)
    return pd.DataFrame(done)


# ====================================================================== 实盘冒烟测试
def live_check(ctx: Context, token_ids: list[str] | None = None) -> list[dict]:
    """T8：远离市场价挂最小 post-only 单 → 查询 → 撤单 → 再查询。普通二元代币和胜平负（negRisk）代币各测一次。"""
    lock = trade_lock(ctx, wait_seconds=60)
    if not lock.acquire():
        return [{"步骤": "交易锁", "结果": "失败", "说明": "另一个交易任务正在运行"}]
    try:
        return _live_check(ctx, token_ids)
    finally:
        lock.release()


def _pick_check_tokens(ctx: Context) -> list[dict]:
    """自动选测试代币：一个普通二元代币、一个胜平负（negRisk）代币。"""
    plain, neg = None, None
    for lg in ctx.leagues():
        try:
            games = discover(ctx, lg, 7 * 24)
        except Exception as exc:
            log.warning("%s 市场发现失败：%s", lg, exc)
            continue
        for g in games:
            for m in g.markets:
                if not m.accepting_orders or not m.outcomes:
                    continue
                item = {"token": m.outcomes[0].token_id, "desc": f"{g.title} / {m.question}",
                        "condition_id": m.condition_id, "neg_risk": bool(m.neg_risk)}
                if m.neg_risk and neg is None:
                    neg = item
                elif not m.neg_risk and plain is None:
                    plain = item
            if plain and neg:
                break
        if plain and neg:
            break
    return [x for x in (plain, neg) if x]


def _live_check(ctx: Context, token_ids: list[str] | None) -> list[dict]:
    from engpoly.betting.executor import _f, _get, _ts, iter_items

    steps: list[dict] = []

    def add(step: str, ok: bool, msg: str = "") -> None:
        steps.append({"步骤": step, "结果": "通过" if ok else "失败", "说明": msg})

    def finish(ok: bool) -> list[dict]:
        ctx.db.insert_rows("live_checks", [{"created_utc": utcnow_iso(), "ok": int(ok), "details": steps}])
        return steps

    ex = Executor(ctx.db, "live", ctx.cfg.get("betting", {}))
    try:
        client = ex._live_client()
        add("创建 SDK 客户端（含地区检查）", True)
    except Exception as exc:
        add("创建 SDK 客户端（含地区检查）", False, str(exc)[:200])
        return finish(False)
    try:
        bal = ex.wallet_balance()
        add("查询钱包余额", True, "SDK 没有余额接口，将只用 live_bankroll" if bal is None
            else f"{bal:.2f} pUSD（请核对与网页显示一致）")
    except Exception as exc:
        add("查询钱包余额", True, f"失败（不影响下单）：{exc}"[:200])
    all_ok = True
    for name, call in (("读取挂单列表", lambda: list(iter_items(client.list_open_orders()))),
                       ("读取成交记录", lambda: list(iter_items(client.list_account_trades())))):
        try:
            items = call()
            add(name, True, f"{len(items)} 条")
        except Exception as exc:
            add(name, False, str(exc)[:200])
            all_ok = False
    targets = ([{"token": t, "desc": t, "condition_id": "", "neg_risk": None} for t in token_ids]
               if token_ids else _pick_check_tokens(ctx))
    kinds: set[bool] = set()
    for t in targets:
        tok, desc = t["token"], t["desc"]
        try:
            book = pm_api.fetch_books([tok]).get(tok)
        except Exception as exc:
            add(f"订单簿 {desc}", False, str(exc)[:200])
            all_ok = False
            continue
        neg = bool(book.neg_risk) if (book is not None and t["neg_risk"] is None) else bool(t["neg_risk"])
        tick = (book.tick_size if book else 0.01) or 0.01
        price = round(tick, 6)
        if book is None or book.best_bid is None or book.best_bid < price + 2 * tick:
            add(f"订单簿 {desc}", False, "买一太低，远离市场的测试价会成为买一，换一个代币")
            all_ok = False
            continue
        size = float(max(book.min_order_size or 5.0, math.ceil(1.0 / price)))
        exp = int(time.time()) + 60 + 300
        try:
            resp = client.place_limit_order(asset_id=tok, side="BUY", price=f"{price:g}", size=f"{size:.2f}",
                                            post_only=True, expiration=exp)
            oid = _get(resp, "order_id", "orderID", "id")
            ok = bool(_get(resp, "ok", default=oid is not None)) and oid is not None
            add(f"下单 {desc}{'（negRisk）' if neg else ''}", ok, f"价格 {price:g} × {size:g} 股，订单号 {oid}" if ok else
                f"{_get(resp, 'code', default='')} {_get(resp, 'message', default=resp)}"[:200])
            if not ok:
                all_ok = False
                continue
            od = client.get_order(order_id=str(oid))
            add(f"查询订单 {desc}", True, f"状态 {_get(od, 'status', default='')}，已成交 {_f(_get(od, 'size_matched', default=0))}")
            listed = {str(_get(o, "id", "order_id")): o for o in iter_items(client.list_open_orders())}
            mine = listed.get(str(oid))
            fields_ok = mine is not None and (
                str(_get(mine, "asset_id", "token_id", default="")) == str(tok)
                and abs((_f(_get(mine, "price")) or -1) - price) < 1e-6
                and abs((_f(_get(mine, "original_size", "size")) or -1) - size) < 0.01
                and _ts(_get(mine, "created_at", "createdAt")) is not None)
            add(f"挂单列表里能看到并解析 {desc}", fields_ok,
                "代币、价格、股数、时间都能解析回下单时的值" if fields_ok else
                f"对账依赖这些字段：{str(mine)[:200] if mine is not None else '列表里没有这笔单'}")
            all_ok &= fields_ok
            cr = client.cancel_orders(order_ids=[str(oid)])
            canceled = {str(i) for i in (_get(cr, "canceled", default=()) or ())}
            add(f"撤单 {desc}", str(oid) in canceled, "" if str(oid) in canceled else
                str(_get(cr, "not_canceled", default={}))[:200])
            all_ok &= str(oid) in canceled
            od2 = client.get_order(order_id=str(oid))
            st2 = str(_get(od2, "status", default="")).upper()
            gone = not any(k in st2 for k in ("LIVE", "OPEN"))
            add(f"撤单后查询 {desc}", gone, f"状态 {st2}")
            all_ok &= gone
            if ok and gone:
                kinds.add(neg)
        except Exception as exc:
            add(f"下单流程 {desc}", False, str(exc)[:300])
            all_ok = False
    if kinds != {True, False}:
        add("覆盖普通代币和胜平负（negRisk）代币", False,
            "两类代币都要测通；用 --token 指定时请各给一个")
        all_ok = False
    # 持仓接口：结果未知的订单靠它核对，必须能解析出真实持仓
    held = ex.list_positions(client)
    if held is None:
        add("读取并解析持仓", False, "持仓接口不可用或字段解析不出（可在 .env 填 POLYMARKET_WALLET_ADDRESS 改用公开接口）")
        all_ok = False
    elif not held:
        add("读取并解析持仓", False, "账户里没有持仓，无法核对字段：请先在网页上买一点任意代币再运行")
        all_ok = False
    else:
        add("读取并解析持仓", True, f"{len(held)} 个代币，例如 {held[0][0][:10]}… {held[0][1]:g} 股")
    return finish(all_ok)


# ====================================================================== 检查 key
def _redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text[:160]


def check_keys(ctx: Context, free_only: bool = False) -> list[dict]:
    """逐个检查 .env 里的 key：尽量用不耗额度的接口（The Odds API /sports、API-Football /status 都不计费）。

    free_only=True 时连 API-Football 的赛季覆盖查询（计 1 次）也跳过（doctor 用）。
    """
    from engpoly.ai.llm import LLMClient, LLMError, extract_json
    from engpoly.utils.http import get_json, request

    env = ctx.cfg.env
    secrets = [env(k) or "" for k in ("ODDS_API_KEY", "FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY",
                                      "GUARDIAN_API_KEY", "LLM_API_KEY")]
    rows: list[dict] = []

    def add(name: str, ok: bool | None, msg: str) -> None:
        rows.append({"服务": name, "状态": {True: "可用", False: "失败", None: "未填写"}[ok], "说明": msg})

    # ---- The Odds API（/sports 不消耗 credits）
    key = env("ODDS_API_KEY")
    if not key:
        add("The Odds API", None, "跳过：没有庄家赔率时模型不做市场融合，门槛自动提高")
    else:
        try:
            body, hdr = request("GET", "https://api.the-odds-api.com/v4/sports", params={"apiKey": key})
            have = {s.get("key") for s in body}
            need = {lc["odds_api_sport"] for lc in ctx.cfg.leagues.values()}
            miss = need - have
            add("The Odds API", True, f"剩余 credits {hdr.get('x-requests-remaining', '?')}；"
                + ("英超、英冠都在" if not miss else f"暂时没有 {', '.join(sorted(miss))}（可能休赛）"))
        except Exception as exc:
            add("The Odds API", False, _redact(str(exc), secrets))

    # ---- football-data.org
    token = env("FOOTBALL_DATA_ORG_TOKEN")
    if not token:
        add("football-data.org", None, "跳过：用 FPL 赛程代替，没有裁判与休息天数")
    else:
        try:
            names = []
            for lc in ctx.cfg.leagues.values():
                d = get_json(f"https://api.football-data.org/v4/competitions/{lc['fdorg_code']}",
                             headers={"X-Auth-Token": token})
                names.append(d.get("name", lc["fdorg_code"]))
            add("football-data.org", True, "可访问：" + "、".join(names))
        except Exception as exc:
            add("football-data.org", False, _redact(str(exc), secrets))

    # ---- API-Football（/status 不计入每日配额；查一次英冠当季覆盖情况，计 1 次）
    key = env("API_FOOTBALL_KEY")
    if not key:
        add("API-Football", None, "跳过：英冠伤病只靠新闻抽取，没有自动首发确认")
    else:
        try:
            hdrs = {"x-apisports-key": key}
            st = get_json("https://v3.football.api-sports.io/status", headers=hdrs).get("response") or {}
            sub, req = st.get("subscription", {}) or {}, st.get("requests", {}) or {}
            season = int(ctx.cfg.get("api_football_season"))
            if free_only:
                add("API-Football", True if sub.get("plan") else False,
                    f"套餐 {sub.get('plan')}，今日已用 {req.get('current')}/{req.get('limit_day')}（未查赛季覆盖，不耗额度）")
                raise StopIteration
            lg = get_json("https://v3.football.api-sports.io/leagues", params={"id": 40, "season": season}, headers=hdrs)
            ctx.db.quota_add("api_football")
            if lg.get("errors"):
                add("API-Football", False, f"套餐 {sub.get('plan')}，但 {season} 赛季不可用：{lg['errors']}")
            else:
                cov = (((lg.get("response") or [{}])[0].get("seasons") or [{}])[0].get("coverage") or {})
                fx = cov.get("fixtures", {}) or {}
                add("API-Football", True, f"套餐 {sub.get('plan')}，今日已用 {req.get('current')}/{req.get('limit_day')}；"
                    f"英冠 {season}：伤病 {'有' if cov.get('injuries') else '无'}、首发 {'有' if fx.get('lineups') else '无'}")
        except StopIteration:
            pass
        except Exception as exc:
            add("API-Football", False, _redact(str(exc), secrets))

    # ---- 大模型
    s = ctx.cfg.llm_settings()
    if not s.get("api_key") and s.get("provider") != "ollama":
        add(f"大模型（{s.get('provider')}）", None, "跳过：engpoly news 无法运行，模型不用新闻层")
    else:
        try:
            cli = LLMClient.from_settings(s)
            out = extract_json(cli.chat([{"role": "user", "content": 'Reply with exactly this JSON: {"ok": true}'}],
                                        max_tokens=8192))
            add(f"大模型（{s.get('provider')}）", bool(out.get("ok")), f"{cli.model} @ {cli.base_url}")
        except (LLMError, ValueError, KeyError, AttributeError) as exc:
            add(f"大模型（{s.get('provider')}）", False, _redact(str(exc), secrets))

    # ---- Guardian
    key = env("GUARDIAN_API_KEY")
    if not key:
        add("The Guardian", None, "跳过：只用 Google News / BBC / Sky 的标题和摘要")
    else:
        try:
            d = get_json("https://content.guardianapis.com/search", params={"q": "football", "page-size": 1, "api-key": key})
            add("The Guardian", (d.get("response") or {}).get("status") == "ok", "可访问")
        except Exception as exc:
            add("The Guardian", False, _redact(str(exc), secrets))

    # ---- Polymarket 地区
    try:
        geo = pm_api.geoblock()
        add("Polymarket 地区", not geo.get("blocked"), f"{geo.get('country')}/{geo.get('region')}："
            + ("可以下单" if not geo.get("blocked") else "受限，不能下单"))
    except Exception as exc:
        add("Polymarket 地区", False, _redact(str(exc), secrets))
    return rows
