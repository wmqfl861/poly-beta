"""命令行背后的流程：news（新闻 + AI 抽取）、scan（扫描 Polymarket 并给出下注建议）。"""
from __future__ import annotations

import json
import logging
import os
import time
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from . import SAMPLE_ID, __version__
from .betting.staking import apply_daily_cap
from .config import market_mode
from .data import football_data, news
from .data.api_football import (ApiFootball, BudgetExceeded, fixtures_to_df, injuries_to_availability,
                                last_match_times, lineups_to_dict, player_match_stats, players_to_df)
from .data.espn import (CUP_SLUGS, LEAGUE_SLUGS, AvailabilityRules, Espn, estimate_absent_pi, events_to_df,
                        infer_availability, last_match_before, other_competition_events, recent_rows, season_data,
                        season_squads, summary_lineups)
from .data.odds_api import STATUS_ORDER, OddsApi, cache_ttl_minutes, consensus
from .model.lineup import STATUS_TO_PI, compute_player_values, form_factors
from .model.lineup_value import team_inputs as xi_team_inputs
from .news_ai.assess import assess_match, build_context, context_hash
from .news_ai.extract import extract_article
from .news_ai.llm import LLMClient
from .pipeline import (SEARCH_LABELS, Engine, MatchInfo, facts_from_payloads, freshness, load_upcoming,
                       new_run_id, price_outcomes, risk_from_cfg, save_upcoming)
from .polymarket.clob import ClobPublic
from .polymarket.gamma import GammaClient
from .polymarket.trade import place_limit_order
from .report import render_report
from .timeutil import display_now

log = logging.getLogger(__name__)


# ---------------- 球员名单缓存 ----------------
def squad_cache_dir(cfg) -> Path:
    p = Path(cfg["data_dir"]) / "cache" / "squads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_cached_squads(cfg) -> dict[str, pd.DataFrame]:
    out = {}
    # ESPN 名单（文件名以 espn_ 开头）排在后面，同一支队以它为准
    for f in sorted(squad_cache_dir(cfg).glob("*.csv"), key=lambda x: (x.name.startswith("espn_"), x.name)):
        try:
            df = pd.read_csv(f)
        except (OSError, ValueError):
            continue
        if not df.empty and "team" in df:
            out[str(df["team"].iloc[0])] = df
    return out


def ensure_squads(cfg, af: ApiFootball, teams: list[tuple[str, int, str]], season: int, history: pd.DataFrame,
                  max_calls: int) -> dict[str, pd.DataFrame]:
    """teams: [(标准队名, api 球队 id, 联赛)]，按开球时间排序。旧缓存超过 squad_refresh_days 才刷新。"""
    cache = squad_cache_dir(cfg)
    refresh = timedelta(days=cfg["api_football"]["squad_refresh_days"])
    lids = cfg["api_football"]["league_ids"]
    out, calls = {}, 0
    for team, tid, lg in teams:
        path = cache / f"{tid}_{season}.csv"
        fresh = path.exists() and time.time() - path.stat().st_mtime < refresh.total_seconds()
        if not fresh and calls < max_calls and af.remaining() > af.reserve + 3:
            try:
                n_played = int(((history["season"] == season) & (history["league"] == lg) &
                                ((history["home"] == team) | (history["away"] == team)) &
                                history["hg"].notna()).sum()) if history is not None else 0
                raw = af.team_players(tid, season)
                calls += 1
                df = players_to_df(raw, tid, lids[lg], max(n_played, 1))
                if not df.empty:
                    df["team"] = team
                    if n_played == 0:
                        df["team_matches"] = max(int(df["appearances"].max()), 1)
                    df.to_csv(path, index=False)
            except BudgetExceeded as e:
                log.warning("%s", e)
            except Exception as e:  # noqa: BLE001
                log.warning("squad %s failed: %s", team, e)
        if path.exists():
            df = pd.read_csv(path)
            if not df.empty:
                out[team] = df
    return out


def recent_player_stats(cfg, af: ApiFootball, season: int) -> pd.DataFrame:
    """各联赛最近一批已完赛比赛的球员单场数据（每个联赛约 2 次调用，缓存 12 小时）。"""
    frames = []
    for lg in cfg["leagues"]:
        try:
            fx = af.recent_league_fixtures(cfg["api_football"]["league_ids"][lg], season, last=20)
            ids = [f["fixture"]["id"] for f in fx
                   if ((f.get("fixture") or {}).get("status") or {}).get("short") in ("FT", "AET", "PEN")]
            if ids:
                frames.append(player_match_stats(af.fixtures_by_ids(ids[:20])))
        except BudgetExceeded as e:
            log.warning("%s", e)
            break
        except Exception as e:  # noqa: BLE001
            log.warning("recent fixtures %s failed: %s", lg, e)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_squads(raw: dict[str, pd.DataFrame], recent: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for team, df in raw.items():
        if recent is not None and not recent.empty and "team" in recent:
            ff = form_factors(recent[recent["team"] == team], df)
            if not ff.empty:
                df = df.drop(columns=[c for c in ("form", "form_def") if c in df]).merge(ff, on="player_id", how="left")
        out[team] = compute_player_values(df)
    return out


def rest_days_from_history(history: pd.DataFrame, team: str, kickoff: datetime) -> float | None:
    if history is None or history.empty or kickoff is None:
        return None
    d = history[((history["home"] == team) | (history["away"] == team)) & history["hg"].notna()]
    d = d[d["date"] < pd.Timestamp(kickoff.date())]
    if d.empty:
        return None
    return float((pd.Timestamp(kickoff.date()) - d["date"].max()).days)


# ---------------- ESPN 球员层 ----------------
def make_espn(cfg) -> Espn:
    pdc = cfg.get("player_data") or {}
    return Espn(pdc.get("espn_base_url") or "https://site.api.espn.com/apis/site/v2/sports/soccer",
                cache_dir=Path(cfg["data_dir"]) / "cache" / "espn")


SCHEDULE_DAYS = 35


def future_schedule(events: pd.DataFrame, league: str, now: datetime | None = None) -> pd.DataFrame:
    """ESPN 赛程里还没踢的联赛比赛（league、kickoff、home、away），延期/取消的除外。给修正层的赛程密度特征用。"""
    cols = ["league", "kickoff", "home", "away"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)
    now = now or datetime.now(timezone.utc)
    bad = events["status"].fillna("").str.upper().str.contains("POSTPONED|CANCEL|SUSPENDED|ABANDON")
    ev = events[~events["completed"].astype(bool) & ~bad & events["home"].notna() & events["away"].notna()
                & (events["kickoff"] > pd.Timestamp(now) - pd.Timedelta(hours=6))]
    return ev.assign(league=league)[cols].reset_index(drop=True)


def load_espn_season(cfg, leagues, es: Espn | None = None) -> tuple[Espn, dict]:
    """本赛季各联赛的赛程 + 球员单场数据（第一次约 3 分钟，之后只抓新比赛）。"""
    pdc = cfg.get("player_data") or {}
    es = es or make_espn(cfg)
    start = date(football_data.current_season(), 7, 1)
    # 赛程取到 35 天后：修正层的"距下一场天数"需要下一场联赛的日期（以前只取 14 天）
    until = datetime.now(timezone.utc).date() + timedelta(days=SCHEDULE_DAYS)
    out = {}
    for lg in leagues:
        if lg not in LEAGUE_SLUGS:
            continue
        try:
            out[lg] = season_data(es, lg, start, until=until, max_summaries=int(pdc.get("max_summaries_per_run", 500)))
        except Exception as e:  # noqa: BLE001
            log.warning("ESPN %s 赛季数据失败：%s", lg, e)
    return es, out


def _slug(team: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", team).strip("_")


def espn_squads(cfg, players: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """球员单场数据 → 每队球员价值表（含近期状态），并缓存名单供新闻抽取时匹配球员名。"""
    pdc = cfg.get("player_data") or {}
    raw = season_squads(players)
    if not raw:
        return {}
    n_recent = int(pdc.get("recent_form_matches", 5))
    recent = pd.concat([recent_rows(players, t, n_recent) for t in raw], ignore_index=True)
    squads = build_squads(raw, recent)
    cache, season = squad_cache_dir(cfg), football_data.current_season()
    for team, df in squads.items():
        cols = [c for c in ("team", "player_id", "name", "position", "minutes", "presence") if c in df]
        df[cols].to_csv(cache / f"espn_{_slug(team)}_{season}.csv", index=False)
    return squads


def availability_rules(cfg, players: pd.DataFrame, squads: dict) -> tuple[AvailabilityRules, dict]:
    pdc = cfg.get("player_data") or {}
    est = estimate_absent_pi(players, squads)
    a1 = pdc.get("absent_pi") or float(np.clip(est.get("absent_pi", 0.6), 0.2, 0.9))
    a2 = pdc.get("absent2_pi") or float(np.clip(est.get("absent2_pi", min(a1, 0.45)), 0.1, 0.9))
    return AvailabilityRules(absent_pi=float(a1), absent2_pi=float(a2),
                             yellow_threshold=int(pdc.get("yellow_threshold", 5))), est


COMP_NAMES = {"F1": "Ligue 1", "F2": "Ligue 2", "fra.1": "Ligue 1", "fra.2": "Ligue 2",
              "uefa.champions": "UEFA Champions League", "uefa.europa": "UEFA Europa League",
              "uefa.europa.conf": "UEFA Conference League", "fra.coupe_de_france": "Coupe de France",
              "fra.super_cup": "Trophée des Champions"}


def next_match_after(events: pd.DataFrame, ids: dict, kickoff, horizon_days: float = 6.0) -> dict:
    """每队本场之后 horizon_days 天内的下一场比赛（任何赛事）——轮换风险的依据。"""
    out = {}
    if events is None or events.empty:
        return out
    ko = pd.Timestamp(kickoff)
    ev = events[(events["kickoff"] > ko + pd.Timedelta(hours=6)) &
                (events["kickoff"] <= ko + pd.Timedelta(days=horizon_days))].sort_values("kickoff")
    for team, tid in ids.items():
        e = ev[(ev["home_id"] == tid) | (ev["away_id"] == tid)]
        if e.empty:
            continue
        r = e.iloc[0]
        home = r["home_id"] == tid
        def name(canon, raw):
            return canon if isinstance(canon, str) and canon else raw

        out[team] = {"in_days": round((r["kickoff"] - ko).total_seconds() / 86400, 1),
                     "competition": COMP_NAMES.get(str(r["league"]), str(r["league"])),
                     "opponent": name(r["away"], r["away_espn"]) if home else name(r["home"], r["home_espn"]),
                     "venue": "home" if home else "away"}
    return out


_TM_PLAYERS: dict = {}


def xi_player_rows(cfg, players: pd.DataFrame, when) -> list[dict] | None:
    """本赛季 ESPN 球员 → Transfermarkt 估值与年龄 → 实力值（首发身价用）。数据不可用时返回 None（退回 ESPN 阵容修正）。"""
    xcfg = cfg["model"].get("xi_value") or {}
    cache = Path(cfg["data_dir"]) / "cache" / "transfermarkt"
    if not all((cache / f"{t}.csv.gz").exists() for t in ("players", "player_valuations", "clubs")):
        log.info("首发身价：Transfermarkt 数据还没下载（update 会下载），本次用 ESPN 阵容修正")
        return None
    try:
        from .data.tm_players import TMPlayers, player_table

        key = (str(cache), (cache / "players.csv.gz").stat().st_mtime)
        if key not in _TM_PLAYERS:
            _TM_PLAYERS.clear()
            _TM_PLAYERS[key] = TMPlayers(cache)
        ts = pd.Timestamp(when)
        ts = ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts
        pt = player_table(_TM_PLAYERS[key], players, ts, float(xcfg.get("young", 0.15)), float(xcfg.get("old", 0.10)))
    except Exception as e:  # noqa: BLE001
        log.warning("首发身价（Transfermarkt）不可用，退回 ESPN 阵容修正：%s", e)
        return None
    return [{"id": int(r.player_id), "team": r.team, "ab": round(float(r.ab), 4), "group": r.group, "name": r.name,
             "matched": bool(r.matched)} for r in pt.itertuples()]


def xi_team_extra(inp: dict, xi_rows: list[dict], team: str) -> dict:
    """首发身价的输入（放进 info.extra["xi"][队名]）：常规/上一场首发、近期大名单 + 该队本赛季全部球员的实力值。

    以前只传近 5 场大名单里的人：官方首发里伤愈复出的主力（近 5 场不在大名单）因此"不认识"，被按全队最低值算，
    主力复出反而下调进攻。"""
    return {**inp, "players": [p for p in xi_rows if p["team"] == team]}


def espn_player_layer(cfg, pm_matches: list, infos: dict, es: Espn | None = None, extras: dict | None = None) -> dict:
    """ESPN：球员价值与状态、规则停赛、缺阵推断、首发、休息天数，写进 infos。返回每个联赛的统计。
    extras：传入时另放 extras["schedule"] = 各联赛未赛赛程（修正层用，见 future_schedule）。"""
    pdc = cfg.get("player_data") or {}
    leagues = sorted({m.league for m in pm_matches})
    es, data = load_espn_season(cfg, leagues, es)
    now = datetime.now(timezone.utc)
    stats = {}
    if extras is not None:
        extras["events"] = {lg: ev for lg, (ev, _) in data.items()}  # freshness：ESPN 上已完赛的比赛
        sched = [future_schedule(ev, lg, now) for lg, (ev, _) in data.items()]
        extras["schedule"] = pd.concat(sched, ignore_index=True) if sched else None
        if extras["schedule"] is not None:  # 赛程覆盖到哪天：之前都没有下一场时 next_any 记 30（见 congestion_features）
            extras["schedule"].attrs["until"] = (now + timedelta(days=SCHEDULE_DAYS)).date().isoformat()
    for lg, (events, players) in data.items():
        if players.empty:
            continue
        squads = espn_squads(cfg, players)
        rules, est = availability_rules(cfg, players, squads)
        xcfg = cfg["model"].get("xi_value") or {}
        xi_rows = xi_player_rows(cfg, players, now) if xcfg.get("enabled") and lg in (xcfg.get("leagues") or []) else None
        n_xi = 0
        lg_matches = [m for m in pm_matches if m.league == lg and m.kickoff]
        days = sorted({(m.kickoff - timedelta(days=k)).date() for m in lg_matches for k in range(1, 7)})
        after = sorted({(m.kickoff + timedelta(days=k)).date() for m in lg_matches for k in range(0, 6)})
        other = other_competition_events(es, sorted(set(days) | set(after)))
        all_events = pd.concat([events, other], ignore_index=True) if not other.empty else events
        team_ids = players.dropna(subset=["team_id"]).groupby("team")["team_id"].agg(lambda x: x.value_counts().index[0])
        n_flags = n_lineups = 0
        for m in lg_matches:
            info = infos[m.match_key]
            ko = pd.Timestamp(m.kickoff)
            cand = events[(events["home"] == m.home) & (events["away"] == m.away)]
            cand = cand[(cand["kickoff"] - ko).abs() <= pd.Timedelta(days=2)]
            row = cand.iloc[0] if len(cand) else None
            ids = {}
            for side, team in (("home", m.home), ("away", m.away)):
                tid = (row[f"{side}_id"] if row is not None else None) or team_ids.get(team)
                if tid:
                    ids[team] = str(tid)
                cups = []
                if tid and not other.empty:
                    o = other[other["league"].isin(CUP_SLUGS) & ((other["home_id"] == str(tid)) | (other["away_id"] == str(tid)))]
                    cups = o["kickoff"].tolist()
                av = infer_availability(players, team, m.kickoff, squads.get(team), rules, cups)
                if av:
                    info.api_availability[team] = {**av, **info.api_availability.get(team, {})}
                    n_flags += len(av)
            info.home_squad = squads.get(m.home, info.home_squad)
            info.away_squad = squads.get(m.away, info.away_squad)
            for team in (m.home, m.away):
                inp = xi_team_inputs(players, team, m.kickoff, n_typ=int(xcfg.get("n_typ", 5)))
                if not inp:
                    continue
                # 上一场首发（两个联赛都记）：大名单有名字没对上时，上一场首发过的人不直接按缺阵（审计 P1-4）
                info.extra.setdefault("prev_xi", {})[team] = list(inp["prev"])
                if xi_rows:
                    info.extra.setdefault("xi", {})[team] = xi_team_extra(inp, xi_rows, team)
                    n_xi += 1
            last = last_match_before(all_events, set(ids.values()), ko)
            for team, tid in ids.items():
                if tid in last:
                    info.rest_days[team] = (ko - last[tid]).total_seconds() / 86400
            nxt = next_match_after(all_events, ids, ko)
            if nxt:
                info.extra.setdefault("next_match", {}).update(nxt)
            if row is not None and timedelta(minutes=-5) <= m.kickoff - now <= timedelta(minutes=75):
                try:
                    lu = summary_lineups(es.summary(LEAGUE_SLUGS[lg], row["event_id"], final=False), now.isoformat())
                except Exception as e:  # noqa: BLE001
                    log.warning("ESPN 首发 %s 失败：%s", m.title, e)
                    lu = {}
                for team, v in lu.items():
                    if team in (m.home, m.away):
                        info.lineups[team] = v
                        n_lineups += 1
        stats[lg] = {"matches_with_players": int(players["event_id"].nunique()), "teams": len(squads),
                     "availability_flags": n_flags, "lineups": n_lineups, "xi_value_teams": n_xi,
                     "xi_value_matched": (round(float(np.mean([p["matched"] for p in xi_rows])), 3) if xi_rows else None),
                     "absent_pi": rules.absent_pi,
                     "absent2_pi": rules.absent2_pi, "absent_obs": est}
    stats["espn_calls"] = es.calls
    return stats


# ---------------- 新闻 ----------------
def make_llm(cfg: dict) -> LLMClient:
    lc = cfg["llm"]
    return LLMClient(lc["base_url"], lc["api_key"], lc["model"], json_mode=lc["json_mode"],
                     temperature=lc.get("temperature"), timeout=int(lc.get("timeout_seconds", 300)),
                     min_interval_seconds=lc.get("min_interval_seconds", 0.0), extra_body=lc.get("extra_body") or {},
                     max_tokens=lc.get("max_tokens"))


LLM_GRACE_SECONDS = 90  # 预算到点时，进行中的大模型调用最多再等这么久（之后放弃，文章下一轮再读）
NEWS_COLLECT_SHARE, NEWS_BODIES_SHARE = 0.30, 0.20  # 新闻预算里抓源、抓正文各最多占多少
LINEUP_TITLE_RE = re.compile(r"compo|composition|onze|groupe|convoqu|forfait|officiel")


def news_priority(articles: list, upcoming: list, now: datetime | None = None, soon_hours: float = 3.0):
    """读新闻的顺序：离开球 < soon_hours 小时的球队、标题像首发/大名单/伤停公告的文章最先；其次这些球队的其它文章；
    其余按离开球远近、发布时间由新到旧。返回 (排序键函数, {队名: 最近开球时间})。"""
    from .teams import normalize_text

    now = now or datetime.now(timezone.utc)
    nearest: dict = {}
    for u in upcoming:
        try:
            k = datetime.fromisoformat(str(u.get("kickoff")).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
        for t in (u.get("home"), u.get("away")):
            nearest[t] = min(nearest.get(t, k), k)
    far = datetime.max.replace(tzinfo=timezone.utc)

    def key(a):
        k = min((nearest[t] for t in a.teams if t in nearest), default=far)
        soon = k != far and k - now <= timedelta(hours=soon_hours)
        hit = soon and bool(LINEUP_TITLE_RE.search(normalize_text(a.title or "")))
        return (0 if hit else 1 if soon else 2), k, -(a.published.timestamp() if a.published else 0.0)

    return key, nearest


def run_news(cfg: dict, max_articles: int | None = None, max_minutes: float | None = None) -> dict:
    """抓新闻并让大模型抽取事实。离开球最近的球队的新闻先读；max_minutes 是本轮新闻的总时间预算（从函数入口算起，
    含读历史、抓源、抓正文）：抓源最多占 30%、抓正文最多占 20%，到点后没开始读的文章留到下一轮；进行中的大模型调用
    最多再等 90 秒，之后放弃（daemon 线程，不拖住扫描和进程退出），文章不标记为已处理（审计 P1-5）。

    返回值另含 unread_backlog（读完本轮后仍未读的相关文章）、unread_next24h（其中与 24 小时内开球的球队有关的）、
    feeds_failed、feeds_timeout、stage_seconds；同样的统计写进 data/last_news.json（扫描的 freshness.news 读它）。"""
    from .deadline import run_bounded

    t0 = time.monotonic()
    budget = 60 * float(max_minutes) if max_minutes else None
    end = t0 + budget if budget else None
    stages: dict = {}
    engine = Engine(cfg)
    raw_dir = Path(cfg["data_dir"]) / "raw"
    watch: set = set()
    if any(raw_dir.glob("*.csv")):
        hist = engine.load_history(download=False)
        cur = football_data.current_season()
        recent = hist[hist["season"] >= cur]
        watch = set(recent["home"]) | set(recent["away"])
    if not watch:
        watch = set(SEARCH_LABELS)
    stages["history"] = round(time.monotonic() - t0, 1)
    labels = {t: cfg["news"]["team_labels"].get(t, SEARCH_LABELS.get(t, t)) for t in watch}
    fst: dict = {}
    t1 = time.monotonic()
    articles = news.collect(cfg["news"]["rss_feeds"], labels, cfg["news"]["lookback_hours"], watch,
                            google_news=cfg["news"].get("google_news", True),
                            search_engine=cfg["news"].get("search_engine"), workers=8,
                            deadline=(t0 + NEWS_COLLECT_SHARE * budget) if budget else None, stats=fst)
    stages["news_collect"] = round(time.monotonic() - t1, 1)
    lc = cfg["llm"]
    client = make_llm(cfg)
    squads = {t: dict(zip(df["player_id"], df["name"])) for t, df in load_cached_squads(cfg).items()}
    upcoming = load_upcoming(Path(cfg["data_dir"]) / "upcoming.json")
    limit = max_articles or lc.get("max_articles_per_run", 120)
    now = datetime.now(timezone.utc)
    priority, nearest = news_priority(articles, upcoming, now)
    unread = sorted((a for a in articles if not engine.store.article_seen(a.id)), key=priority)
    todo = unread[:limit]
    if end is not None:
        client.deadline = end + LLM_GRACE_SECONDS  # 进行中的调用最多再给 1.5 分钟；之后不再发请求、不再重试
    t1 = time.monotonic()
    bst: dict = {}
    n_body = (news.fill_bodies(todo, max_articles=limit, workers=4, stats=bst,
                               deadline=min(time.monotonic() + NEWS_BODIES_SHARE * budget, end) if budget else None)
              if cfg["news"].get("fetch_full_text", True) else 0)
    stages["news_bodies"] = round(time.monotonic() - t1, 1)

    def work(a):
        if end is not None and time.monotonic() > end:
            return "skipped"
        fx = "; ".join(f"{u['home']} vs {u['away']} ({(u['kickoff'] or '')[:10]})" for u in upcoming
                       if u["home"] in a.teams or u["away"] in a.teams)
        return extract_article(client, a, squads, fx)

    cnt = {"ok": 0, "fail": 0, "facts": 0, "skip": 0}

    def save(a, facts, exc):  # 读完一篇存一篇（在主线程里写库）
        if exc is not None or facts is None:  # 调用失败：不标记为已处理，下次重试
            engine.store.save_article(a, processed=False)
            cnt["fail"] += 1
            return
        if facts == "skipped":  # 超出时间预算：不存，下一轮再读
            cnt["skip"] += 1
            return
        engine.store.save_article(a, processed=True)
        engine.store.save_facts(a.id, facts)
        cnt["ok"] += 1
        cnt["facts"] += len(facts)
        for f in facts:
            log.info("[%s] %s %s %s — %s", f.team, f.player or "", f.fact_type, f.status, f.summary_zh)

    t1 = time.monotonic()
    res = run_bounded(work, todo, workers=max(1, int(lc.get("concurrency", 1))), on_result=save, name="llm-news",
                      deadline=(end + LLM_GRACE_SECONDS) if end is not None else None)
    stages["news_llm"] = round(time.monotonic() - t1, 1)
    if res.abandoned:
        log.warning("新闻：%d 篇的大模型调用超过预算 + %d 秒仍未返回，放弃（下一轮再读）", len(res.abandoned),
                    LLM_GRACE_SECONDS)
    left = [a for a in unread if not engine.store.article_seen(a.id)]
    soon = now + timedelta(hours=24)
    out = {"articles_considered": len(articles), "full_text_fetched": n_body, "articles_processed": cnt["ok"],
           "llm_failures": cnt["fail"], "skipped_for_time": cnt["skip"] + len(res.pending),
           "llm_abandoned": len(res.abandoned),
           "facts": cnt["facts"], "llm_calls": client.calls, "tokens_in": client.tokens_in,
           "tokens_out": client.tokens_out,
           # 未读积压：本轮读完后仍未读的相关文章；unread_next24h = 其中与 24 小时内开球的球队有关的
           "unread_backlog": len(left),
           "unread_next24h": sum(1 for a in left if any(now <= nearest[t] <= soon for t in a.teams if t in nearest)),
           "feeds": fst.get("feeds"), "feeds_failed": fst.get("feeds_failed"), "feeds_timeout": fst.get("feeds_timeout"),
           "bodies_timeout": bst.get("timeout"),
           "stage_seconds": {**stages, "total": round(time.monotonic() - t0, 1)}}
    try:  # 扫描的 freshness.news 读它（扫描本身不抓新闻）
        write_json_atomic(Path(cfg["data_dir"]) / "last_news.json",
                          {"at": datetime.now(timezone.utc).isoformat(), "budget_minutes": max_minutes, **out})
    except (OSError, TypeError, ValueError) as e:
        log.warning("写 last_news.json 失败：%s", e)
    return out


# ---------------- 比赛级 AI 研判 ----------------
def run_assessments(cfg, engine: Engine, pm_matches: list, infos: dict, client: LLMClient | None = None,
                    fast: bool = False) -> dict:
    """fast=True（首发快速通道）：不调大模型，每场沿用最近 cache_hours 小时内的那次研判（不比对输入）。"""
    ac = cfg["model"].get("ai_assess") or {}
    lc = cfg["llm"]
    if not ac.get("enabled", True) or not lc.get("model") or not lc.get("base_url"):
        return {"enabled": False}
    local = (urlsplit(lc["base_url"]).hostname or "") in ("localhost", "127.0.0.1")
    if client is None and not lc.get("api_key") and not local:
        return {"enabled": False, "reason": "没有配置大模型 key"}
    if fast:  # 与正常扫描同样的开关；只是不调大模型，沿用最近一次研判
        n = 0
        for m in pm_matches:
            prev = engine.store.latest_assessment(m.match_key, float(ac.get("cache_hours", 12)))
            if prev:
                infos[m.match_key].assessment = prev
                n += 1
        return {"enabled": True, "assessed": 0, "cached": n, "fast": True}
    now = datetime.now(timezone.utc)
    horizon = timedelta(days=float(ac.get("max_days", 4)))
    season = football_data.current_season()
    todo, n_cached = [], 0
    for m in pm_matches:
        if not m.kickoff or m.kickoff - now > horizon:
            continue
        info = infos[m.match_key]
        try:
            base = engine.predict(info, use_info=False)
        except Exception:  # noqa: BLE001
            continue
        ctx = build_context(info, base.lam_base, base.mu_base, engine.history, season, info.extra)
        h = context_hash(ctx)
        cached = engine.store.get_assessment(m.match_key, h, float(ac.get("cache_hours", 12)))
        if cached:
            info.assessment = cached
            n_cached += 1
        else:
            todo.append((m, ctx, h))
    if not todo:
        return {"enabled": True, "assessed": 0, "cached": n_cached}
    from .deadline import run_bounded

    client = client or make_llm(cfg)
    budget = float((cfg["model"].get("ai_assess") or {}).get("max_minutes", 6))
    end = time.monotonic() + 60 * budget if budget > 0 else None
    if end is not None:  # AI 研判的时间预算：到点没完成的比赛本轮不加新研判，扫描照常准时出结果
        client.deadline = end
    out0 = client.tokens_out
    n_ok = 0

    def save(t, res, exc):
        nonlocal n_ok
        m, ctx, h = t
        if exc is not None or res is None:
            return
        infos[m.match_key].assessment = res
        engine.store.save_assessment(m.match_key, h, ctx, res, lc.get("model", ""))
        n_ok += 1
        log.info("AI 研判 %s：%s", m.title, res.get("summary_zh"))

    # 墙钟上限：预算 + 宽限后还没返回的调用直接放弃（daemon 线程），不让一个卡住的请求拖住整轮扫描
    rb = run_bounded(lambda t: assess_match(client, t[1]), todo, workers=max(1, int(lc.get("concurrency", 1))),
                     on_result=save, name="llm-assess", deadline=(end + LLM_GRACE_SECONDS) if end else None)
    # 失败或超时的比赛沿用最近一次研判（不比对输入，cache_hours 内），标 stale：同一场比赛不再在"有/无 AI"之间来回
    n_fb = 0
    if ac.get("fallback_latest", True):
        for m, _, _ in todo:
            info = infos[m.match_key]
            if info.assessment:
                continue
            prev = engine.store.latest_assessment(m.match_key, float(ac.get("cache_hours", 12)))
            if prev:
                info.assessment = {**prev, "stale": True}
                n_fb += 1
    return {"enabled": True, "assessed": n_ok, "failed": len(todo) - n_ok, "cached": n_cached,
            "fallback": n_fb, "timed_out": len(rb.pending) + len(rb.abandoned),
            "tokens_out": client.tokens_out - out0}


# ---------------- 扫描 ----------------
def kickoff_day(kickoff) -> str | None:
    """开球日（巴黎时间，YYYY-MM-DD）：单日限额按它分组。没有开球时间返回 None。"""
    if kickoff is None:
        return None
    ts = pd.Timestamp(kickoff)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    return ts.tz_convert("Europe/Paris").date().isoformat()


def apply_residual(cfg: dict, engine: Engine, pm_matches: list, infos: dict,
                   schedule: pd.DataFrame | None = None) -> dict:
    """给每场比赛算修正层的乘数，放进 info.extra["residual"]（Engine.predict 会用）。没有模型或过期就跳过。
    schedule：未赛联赛赛程（ESPN），让"距下一场天数"等特征与训练一致；没有时照旧并告警。"""
    rc = cfg["model"].get("residual") or {}
    if not rc.get("enabled") or not pm_matches or str(cfg["model"].get("core", "split")) != "split":
        return {"used": False, "reason": "disabled"}
    from .model.residual import ResidualModel, model_path, residual_for_fixtures

    path = model_path(cfg)
    model = ResidualModel.load(path) if path.exists() else None
    if model is None:
        log.warning("修正层模型不存在：运行 python -m ligue_poly train（或 update）后生效；本次只用统计核心")
        return {"used": False, "reason": "no model"}
    if model.age_days() > float(rc.get("max_age_days", 14)):
        log.warning("修正层模型已 %.0f 天未更新（上限 %s 天）：本次不使用，请运行 train", model.age_days(),
                    rc.get("max_age_days", 14))
        return {"used": False, "reason": "stale"}
    from .model.residual import core_fingerprint

    if model.meta.get("core") != core_fingerprint(cfg):
        log.warning("统计核心的配置和训练修正层时不同（例如改了 xG 权重）：本次照常使用，建议运行 train 或 update 重新训练")
    try:
        fixtures = [{"key": m.match_key, "league": m.league, "home": m.home, "away": m.away,
                     "kickoff": m.kickoff or datetime.now(timezone.utc)} for m in pm_matches]
        has_sched = schedule is not None and len(schedule) > 0
        if not has_sched:
            log.warning("修正层：没有未赛联赛赛程（ESPN 不可用？），距下一场天数等特征与训练不一致，乘数可能偏移")
        mults = residual_for_fixtures(cfg, engine, fixtures, model, schedule=schedule if has_sched else None)
    except Exception as e:  # noqa: BLE001
        log.warning("修正层计算失败（本次只用统计核心）：%s", e)
        return {"used": False, "reason": str(e)[:200]}
    for k, v in mults.items():
        if k in infos:
            infos[k].extra["residual"] = v
    return {"used": True, "matches": len(mults), "trained_until": model.trained_until, "schedule": has_sched}


def residual_problem(cfg: dict, stats: dict, has_matches: bool = True) -> str | None:
    """配置里要用修正层、这次却没用上：返回原因。只剩统计核心是另一个模型（大小球概率平均差三四个百分点，
    和下注门槛一样大），这种轮次照常定价、入库，但不出推荐，也不记影子。"""
    m = cfg["model"]
    if stats.get("used") or not has_matches or not (m.get("residual") or {}).get("enabled") \
            or str(m.get("core", "split")) != "split" or not (m.get("residual") or {}).get("required", True):
        return None
    why = {"no model": "还没有训练过", "stale": "太久没更新"}.get(str(stats.get("reason")), str(stats.get("reason")))
    return f"修正层没用上（{why}），这一轮只有统计核心，不出推荐：运行 python -m ligue_poly train"


def hold_back(cands: list, reason: str) -> None:
    for c in cands:
        if c.accepted or c.shadow:
            c.accepted, c.shadow, c.stake, c.shadow_stake, c.reason = False, False, 0.0, 0.0, reason


_CODE_ID: str | None = None


def engine_version(cfg: dict, residual_stats: dict) -> str:
    """这一轮用的代码、参数和修正层，写进每一行信号：版本+代码指纹 | 参数指纹 | 修正层训练到哪天。"""
    global _CODE_ID
    import hashlib

    if _CODE_ID is None:
        h, root = hashlib.sha1(), Path(__file__).resolve().parent
        for p in sorted(root.rglob("*.py")):
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
        _CODE_ID = h.hexdigest()[:10]
    keep = {k: cfg.get(k) for k in ("model", "risk", "player_data", "leagues")}
    c = hashlib.sha1(json.dumps(keep, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:10]
    res = f"residual {residual_stats.get('trained_until')}" if residual_stats.get("used") else "core only"
    return f"{__version__}+{_CODE_ID}|{c}|{res}"


def fetch_reference(cfg: dict, pm_matches: list, infos: dict, offline: bool = False, session=None) -> dict:
    """博彩参考（The Odds API，Pinnacle 优先）写进 infos[...].market；只作对照与分歧标注，不进概率、筛选与注码。

    每个联赛一个磁盘缓存（data/cache/odds_api/），离最近开球越近缓存越短（odds_api.cache_minutes）；
    offline=True（scan --offline）或没有 key 时只用缓存；剩余额度低于 odds_api.min_remaining 时也只用缓存。
    返回 {"status": ok|cache|stale|missing|disabled, "snapshot_age_min", "remaining_credits", "error",
          "matches_missing", "leagues": {联赛: {...}}}：status 取各联赛里最差的；没有参考的比赛 flag 恒为 False。"""
    oc = cfg["odds_api"]
    out = {"status": "missing", "snapshot_age_min": None, "remaining_credits": None, "error": None,
           "matches_missing": len(pm_matches), "leagues": {}}
    if not pm_matches:
        return {**out, "status": "missing", "error": "没有比赛"}
    if not cfg["model"]["market_blend"].get("enabled", True):
        return {**out, "status": "disabled", "error": "model.market_blend.enabled = false"}
    try:
        oa = OddsApi(oc.get("key") or "", oc["base_url"], session=session,
                     cache_dir=Path(cfg["data_dir"]) / "cache" / "odds_api", cache_only=offline,
                     min_remaining=int(oc.get("min_remaining", 40) or 0))
    except Exception as e:  # noqa: BLE001
        log.warning("The Odds API 不可用（本次没有博彩参考）：%s", e)
        return {**out, "error": str(e)[:200]}
    now = datetime.now(timezone.utc)
    cons = {}
    for lg in sorted({m.league for m in pm_matches}):
        sk = (oc.get("sport_keys") or {}).get(lg)
        if not sk:
            continue
        kos = [m.kickoff for m in pm_matches if m.league == lg and m.kickoff]
        hours = min((k - now).total_seconds() / 3600 for k in kos) if kos else None
        ttl = cache_ttl_minutes(oc.get("cache_minutes"), hours)
        try:
            cons.update(consensus(oa.odds(sk, oc["regions"], oc["markets"], max_age_minutes=ttl),
                                  oc["bookmakers_priority"]))
        except Exception as e:  # noqa: BLE001
            log.warning("The Odds API %s 失败（本联赛没有博彩参考）：%s", lg, e)
            oa.status.setdefault(sk, {"status": "missing", "age_min": None, "remaining": oa.known_remaining()})
            oa.status[sk]["error"] = oa.status[sk].get("error") or str(e)[:200]
        out["leagues"][lg] = {**oa.status.get(sk, {"status": "missing"}), "ttl_min": ttl}
    for m in pm_matches:
        for (h, a, day), rec in cons.items():
            if h == m.home and a == m.away and (not m.kickoff or abs(
                    (pd.Timestamp(day) - pd.Timestamp(m.kickoff.date())).days) <= 1):
                infos[m.match_key].market = rec
    lgs = list(out["leagues"].values())
    ages = [x["age_min"] for x in lgs if x.get("age_min") is not None]
    out.update(status=max((x["status"] for x in lgs), key=STATUS_ORDER.index, default="missing"),
               snapshot_age_min=max(ages) if ages else None, remaining_credits=oa.known_remaining(),
               error="；".join(f"{lg}: {x['error']}" for lg, x in out["leagues"].items() if x.get("error")) or None,
               matches_missing=sum(1 for m in pm_matches if not infos[m.match_key].market))
    return out


def _err(errors: dict, step: str, msg) -> None:
    """记一条失败（扫描照常继续）：写进 last_scan.json 的 errors[step]。"""
    text = str(msg)[:300]
    errors.setdefault(step, []).append(text)
    log.warning("%s 失败，继续：%s", step, text)


def write_json_atomic(path: Path, obj) -> None:
    """先完整写到 .tmp 再替换：定时检查读 last_scan.json 时不会读到写了一半的文件；序列化失败时旧文件保持不变。"""
    text = json.dumps(obj, ensure_ascii=False, indent=2, default=str)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def risk_policy_summary(risk, cands: list) -> dict:
    """last_scan.json["risk_policy"]：三个策略开关的当前值、被拦下的份额数（按原因）、影子数；
    bookmaker_influenced = flag_policy 让博彩参考影响了下注决策（硬约束 1：默认 none，报告顶部会写明）。"""
    from .betting.staking import bookmaker_influenced

    held: dict = {}
    for c in cands:
        if c.shadow or (not c.accepted and c.reason and (c.reason.startswith("盘口不在白名单") or
                                                         "超过上限" in c.reason or "flag_policy" in c.reason)):
            k = c.reason.split("（")[0]
            held[k] = held.get(k, 0) + 1
    return {"markets_allow": None if risk.markets_allow is None else
            [k if ln is None else f"{k}:{ln:g}" for k, ln in risk.markets_allow],
            "max_edge": risk.max_edge, "flag_policy": risk.flag_policy,
            "bookmaker_influenced": bookmaker_influenced(risk.flag_policy),
            "held": held, "shadow": sum(1 for c in cands if c.shadow)}


def polymarket_stats(pm_matches: list) -> dict:
    """last_scan.json["polymarket"]：比赛与份额数、解析时丢弃的市场 {原因: 个数} 与告警（审计 P1-8）。"""
    skipped: dict = {}
    warnings: dict = {}
    for m in pm_matches:
        for src, dst in ((getattr(m, "skipped", None) or {}, skipped), (getattr(m, "warnings", None) or {}, warnings)):
            for k, v in src.items():
                dst[k] = dst.get(k, 0) + int(v)
    return {"matches": len(pm_matches), "outcomes": sum(len(m.outcomes) for m in pm_matches),
            "skipped": dict(sorted(skipped.items())), "warnings": dict(sorted(warnings.items()))}


def load_pm_matches(gamma: GammaClient, pmc: dict, leagues: list, days: int, errors: dict,
                    incomplete: set | None = None) -> list:
    """Polymarket 上未来 days 天的比赛。按联赛、按事件各自容错：某个联赛的列表或某场比赛的盘口取不到，
    只跳过它（记进 errors["gamma"]），不让整轮扫描失败。incomplete：把没读全的联赛加进这个集合。"""
    out = []
    incomplete = set() if incomplete is None else incomplete
    for lg in leagues:
        tag = (pmc.get("tags") or {}).get(lg)
        sid = (pmc.get("series") or {}).get(lg)
        if not tag and not sid:
            continue
        try:
            events = gamma.list_upcoming_main_events(tag, days, series_id=sid)
        except Exception as e:  # noqa: BLE001
            _err(errors, "gamma", f"{lg} 赛事列表：{e}")
            incomplete.add(lg)
            continue
        for ev in events:
            try:
                m = gamma.load_match(ev)
            except Exception as e:  # noqa: BLE001
                _err(errors, "gamma", f"{ev.get('slug')}：{e}")
                incomplete.add(lg)
                continue
            if m is None:
                continue
            if not m.home or not m.away:
                log.warning("球队名未能匹配，跳过：%s（请在 teams.py 的 ALIASES 中补充）", m.title)
                continue
            if m.kickoff and m.kickoff < datetime.now(timezone.utc):
                continue
            out.append(m)
    return out


class _Laps:
    """各阶段用时（秒，累加）：last_scan.json["stage_seconds"]。"""

    def __init__(self):
        self.t0 = self.t = time.monotonic()
        self.out: dict = {}

    def __call__(self, name: str) -> None:
        now = time.monotonic()
        self.out[name] = round(self.out.get(name, 0.0) + now - self.t, 2)
        self.t = now

    def result(self) -> dict:
        return {**self.out, "total": round(time.monotonic() - self.t0, 2)}


def run_scan(cfg: dict, days: int = 3, live: bool = False, offline_history: bool = False, assume_yes: bool = False,
             confirm=input, offline_odds: bool = False, fast: bool = False) -> dict:
    """offline_history：历史数据不重新下载；offline_odds（scan --offline）：博彩参考只用磁盘缓存，不请求 The Odds API。
    fast（首发快速通道，lineups 命令用）：不调大模型（AI 研判沿用最近一次）、博彩参考只用缓存、历史不下载；
    其余流程与输出完全相同（last_scan.json、报告、入库）。

    每一步各自容错（某个事件、某场比赛、某个数据源失败只跳过它），失败记进返回值与 last_scan.json 的 errors。
    扫描期间日志每行带本次的 run_id（data/logs/ligue_poly_YYYYMMDD.log）。"""
    from .logs import set_run_id

    run_id = new_run_id()
    old = set_run_id(run_id)
    try:
        log.info("扫描开始：days=%s offline_history=%s offline_odds=%s fast=%s", days, offline_history, offline_odds,
                 fast)
        res = _run_scan(cfg, run_id, days, live, offline_history, assume_yes, confirm, offline_odds, fast)
        log.info("扫描结束：%s 场、%s 个信号、%s 个影子；用时 %s 秒；errors=%s", res.get("matches"), res.get("signals"),
                 len(res.get("shadow_list") or []), (res.get("stage_seconds") or {}).get("total"),
                 {k: len(v) for k, v in (res.get("errors") or {}).items()})
        return res
    finally:
        set_run_id(old)


def _run_scan(cfg: dict, run_id: str, days: int, live: bool, offline_history: bool, assume_yes: bool, confirm,
              offline_odds: bool, fast: bool) -> dict:
    if fast:
        offline_history = offline_odds = True
    lap = _Laps()
    errors: dict[str, list[str]] = {}
    engine = Engine(cfg)
    engine.load_history(download=not offline_history)
    csv = engine.csv_refresh or {}
    if csv.get("failed"):  # 当季 CSV 下载失败（照用本地 CSV）：记一条，报告与 freshness 里也有
        _err(errors, "csv", f"football-data.co.uk：{csv.get('error')}（用本地 CSV，{csv.get('seconds')} 秒）")
    lap("history")
    engine.fit()
    lap("fit")
    risk = risk_from_cfg(cfg)
    pmc = cfg["polymarket"]
    gamma = GammaClient(pmc["gamma_url"])
    incomplete: set = set()
    pm_matches = load_pm_matches(gamma, pmc, cfg["leagues"], days, errors, incomplete)
    save_upcoming(Path(cfg["data_dir"]) / "upcoming.json", pm_matches, incomplete)
    log.info("Polymarket: %d upcoming matches", len(pm_matches))
    pm_stats = polymarket_stats(pm_matches)
    lap("gamma")

    infos = {m.match_key: MatchInfo(m.league, m.home, m.away, m.kickoff) for m in pm_matches}

    # ---- 球员层：ESPN（默认，免费）——停赛推断、缺阵信号、球员价值/状态、首发、休息天数 ----
    src = (cfg.get("player_data") or {}).get("source", "espn")
    layer_stats: dict = {}
    layer_extras: dict = {}
    if pm_matches and src == "espn":
        try:
            layer_stats = espn_player_layer(cfg, pm_matches, infos, extras=layer_extras)
            log.info("ESPN 球员层：%s", layer_stats)
        except Exception as e:  # noqa: BLE001
            _err(errors, "espn", f"ESPN 球员层（本轮只用新闻）：{e}")

    # ---- API-Football（可选，需付费版才有当前赛季）：伤停、球员、首发 ----
    afc = cfg["api_football"]
    if src == "api_football" and afc.get("enabled") and afc.get("key") and pm_matches:
        try:
            af = ApiFootball(afc["key"], afc["base_url"], afc["daily_limit"], afc["reserve"],
                             state_file=Path(cfg["data_dir"]) / "api_football_budget.json",
                             cache_dir=Path(cfg["data_dir"]) / "cache" / "api_football")
            season = afc.get("season") or football_data.current_season()
            today = datetime.now(timezone.utc).date()
            fx_frames = []
            for lg in cfg["leagues"]:
                fx = af.fixtures(afc["league_ids"][lg], season, str(today), str(today + timedelta(days=days)))
                fx_frames.append(fixtures_to_df(fx, lg))
            fxdf = pd.concat(fx_frames, ignore_index=True) if fx_frames else pd.DataFrame()
            link = {}
            for m in pm_matches:
                cand = fxdf[(fxdf["home"] == m.home) & (fxdf["away"] == m.away)] if not fxdf.empty else fxdf
                if len(cand):
                    link[m.match_key] = cand.iloc[0]
            # 伤停（按联赛 + 日期一次）
            for lg in cfg["leagues"]:
                for d in sorted({m.kickoff.date() for m in pm_matches if m.league == lg and m.kickoff}):
                    try:
                        inj = injuries_to_availability(af.injuries(afc["league_ids"][lg], season, str(d)))
                    except BudgetExceeded as e:
                        log.warning("%s", e)
                        break
                    for m in pm_matches:
                        row = link.get(m.match_key)
                        if row is None or inj.empty:
                            continue
                        sub = inj[inj["fixture_id"] == row["fixture_id"]]
                        for team in (m.home, m.away):
                            t = sub[sub["team"] == team]
                            infos[m.match_key].api_availability[team] = {
                                int(r.player_id): {"pi": STATUS_TO_PI[r.status], "status": r.status, "reason": r.reason}
                                for r in t.itertuples() if pd.notna(r.player_id)}
            # 球员名单
            order = sorted(pm_matches, key=lambda m: m.kickoff or datetime.max.replace(tzinfo=timezone.utc))
            teams = []
            for m in order:
                row = link.get(m.match_key)
                if row is not None:
                    teams += [(m.home, int(row["home_id"]), m.league), (m.away, int(row["away_id"]), m.league)]
            raw_squads = ensure_squads(cfg, af, teams, season, engine.history, afc["max_squad_calls_per_run"])
            squads = build_squads(raw_squads, recent_player_stats(cfg, af, season))
            # 休息天数（任何赛事，含欧战/杯赛）：查开球前 4 天的全部赛程，过去日期长期缓存
            days_needed = sorted({(m.kickoff - timedelta(days=k)).date() for m in pm_matches if m.kickoff
                                  for k in range(1, 5)})
            day_fx = []
            for d in days_needed:
                if af.remaining() <= af.reserve + 2:
                    break
                try:
                    day_fx += af.fixtures_on_date(str(d))
                except BudgetExceeded:
                    break
            for m in pm_matches:
                row = link.get(m.match_key)
                if row is None or not m.kickoff or not day_fx:
                    continue
                ids = {int(row["home_id"]): m.home, int(row["away_id"]): m.away}
                for tid, when in last_match_times(day_fx, set(ids), m.kickoff).items():
                    infos[m.match_key].rest_days[ids[tid]] = (m.kickoff - when).total_seconds() / 86400
            for m in pm_matches:
                infos[m.match_key].home_squad = squads.get(m.home)
                infos[m.match_key].away_squad = squads.get(m.away)
            # 首发：开球前 75 分钟内
            now = datetime.now(timezone.utc)
            for m in pm_matches:
                row = link.get(m.match_key)
                if row is None or not m.kickoff or not (timedelta(minutes=-5) <= m.kickoff - now <= timedelta(minutes=75)):
                    continue
                try:
                    lu = lineups_to_dict(af.lineups(int(row["fixture_id"])))
                except BudgetExceeded as e:
                    log.warning("%s", e)
                    break
                for team, v in lu.items():
                    if v.get("starting"):
                        v["fetched_at"] = now.isoformat()
                        infos[m.match_key].lineups[team] = v
        except Exception as e:  # noqa: BLE001
            _err(errors, "api_football", f"API-Football（不含伤停/首发）：{e}")
    lap("espn")

    # ---- 新闻事实（自带有效期的长伤停/多场停赛另按 long_fact_days 加载） ----
    facts = facts_from_payloads(engine.store.recent_facts(
        hours=cfg["news"]["lookback_hours"] + 72, long_hours=24 * float(cfg["news"].get("long_fact_days", 60))))
    for info in infos.values():
        info.facts = [f for f in facts if f.team in (info.home, info.away)]
    lap("facts")

    # ---- 博彩赔率（只作参考：分歧标注、赛后评估；有缓存，scan --offline 只用缓存） ----
    try:
        reference = fetch_reference(cfg, pm_matches, infos, offline=offline_odds)
    except Exception as e:  # noqa: BLE001
        _err(errors, "odds_api", f"博彩参考（本轮没有）：{e}")
        reference = {"status": "missing", "snapshot_age_min": None, "remaining_credits": None, "error": str(e)[:200],
                     "matches_missing": len(pm_matches), "leagues": {}}
    lap("odds")

    # ---- 修正层（梯度提升树：近期状态、积分榜/战意、赛程密度、身价） ----
    try:
        residual_stats = apply_residual(cfg, engine, pm_matches, infos, schedule=layer_extras.get("schedule"))
    except Exception as e:  # noqa: BLE001
        _err(errors, "residual", f"修正层（本轮只用统计核心）：{e}")
        residual_stats = {"used": False, "reason": str(e)[:200]}
    lap("residual")
    core_only = residual_problem(cfg, residual_stats, bool(pm_matches))
    if core_only:
        _err(errors, "residual", core_only)

    # ---- 比赛级 AI 研判（缓存：输入不变就复用） ----
    try:
        ai_stats = run_assessments(cfg, engine, pm_matches, infos, fast=fast)
    except Exception as e:  # noqa: BLE001
        _err(errors, "assess", f"AI 研判（本轮不用）：{e}")
        ai_stats = {"enabled": True, "error": str(e)[:200]}
    lap("assess")

    # ---- 没有 API 数据时，用联赛历史估计休息天数（不含杯赛/欧战；记下来源：大名单的负向推断要据此更谨慎） ----
    for m in pm_matches:
        info = infos[m.match_key]
        for team in (m.home, m.away):
            if team not in info.rest_days:
                rd = rest_days_from_history(engine.history, team, m.kickoff)
                if rd is not None:
                    info.rest_days[team] = rd
                    info.extra.setdefault("rest_days_src", {})[team] = "league"

    # ---- 预测 + 定价（按场次容错：一场出错只跳过这一场） ----
    preds, by_match = [], {}
    tokens = [o.token_id for m in pm_matches for o in m.outcomes]
    try:
        books = ClobPublic(pmc["clob_url"]).books(tokens)
    except Exception as e:  # noqa: BLE001
        _err(errors, "books", f"Polymarket 订单簿（本轮没有卖单数据，不出信号）：{e}")
        books = {}
    # 一场比赛一张订单簿都没取到 = 这一轮没看到它的价格，不等于“看过、没有便宜的”：这些行不入库，
    # 否则账本的 last 口径会把上一轮选中的注当成已经放弃
    no_books = {m.match_key for m in pm_matches if m.outcomes and not any(o.token_id in books for o in m.outcomes)}
    if no_books and "books" not in errors:
        _err(errors, "books", f"{len(no_books)} 场比赛没有取到订单簿，这一轮不入库：" + "，".join(sorted(no_books)[:5]))
    lap("books")
    mb = cfg["model"]["market_blend"]
    for m in pm_matches:
        info = infos[m.match_key]
        try:
            pred = engine.predict(info)
            engine.store.save_prediction(run_id, pred, "full")
            engine.store.save_prediction(run_id, engine.predict(info, use_info=False), "stat_only")
            engine.store.save_prediction(run_id, engine.predict(info, use_news=False), "no_news")
            if info.assessment:
                engine.store.save_prediction(run_id, engine.predict(info, use_ai=False), "no_ai")
            cands = price_outcomes(pred, m, books, risk, require_anchor=bool(mb.get("require_anchor_for_bets", False)),
                                   flag_pts=float((mb.get("divergence") or {}).get("flag_pts", 0.08)))
        except Exception as e:  # noqa: BLE001
            _err(errors, "pricing", f"预测/定价 {m.title}：{e}")
            continue
        if core_only:
            hold_back(cands, core_only)
        preds.append(pred)
        by_match[pred.match_key] = cands
    all_cands = [c for cs in by_match.values() for c in cs]
    # 单日上限按开球日（巴黎时间）分别计：以前整个扫描窗口共用一个上限，周五的注会被周六、周日的信号压低
    apply_daily_cap(all_cands, risk, {m.match_key: kickoff_day(m.kickoff) for m in pm_matches})
    kickoff_of = {m.match_key: m.kickoff for m in pm_matches}
    lineup_of = {p.match_key: (p.details or {}).get("lineup_status") or {} for p in preds}
    lap("price")

    # ---- 下单（可选） ----
    live_ok = live and pmc.get("live_trading")
    orders = []
    engine_id = engine_version(cfg, residual_stats)
    for mk, cands in by_match.items():  # 每场比赛的信号一起入库、提交一次（以前每行提交一次，一次扫描上千次）
        if mk in no_books:
            continue
        try:
            for c in cands:
                payload = None
                if c.accepted and c.stake > 0:
                    use_maker = pmc.get("post_only", True) and c.maker_price
                    price = c.maker_price if use_maker else c.limit_price
                    size = round(c.stake / price, 2) if price else 0
                    if price and size >= c.min_size:
                        go = live_ok and (assume_yes or confirm(
                            f"下单 {c.match_key} {c.label} 价格 {price} 数量 {size}？[y/N] ").strip().lower() == "y")
                        payload = place_limit_order(c.token_id, "BUY", price, size, post_only=bool(use_maker),
                                                    private_key_env=pmc["private_key_env"], dry_run=not go)
                        orders.append(payload)
                engine.store.save_signal(run_id, c, payload, commit=False, sample=SAMPLE_ID, engine=engine_id)
            engine.store.commit()
        except Exception as e:  # noqa: BLE001
            engine.store.conn.rollback()
            _err(errors, "db", f"信号入库 {mk}：{e}")
    lap("db")

    try:  # 数据新鲜度（历史缺口、修正层、身价、参考、新闻）：越界项在报告顶部列出
        fresh = freshness(engine, layer_extras.get("events"), reference)
    except Exception as e:  # noqa: BLE001
        _err(errors, "freshness", f"数据新鲜度：{e}")
        fresh = {"error": str(e)[:200], "alerts": []}
    lap("freshness")
    rp = risk_policy_summary(risk, all_cands)
    rep_dir = Path(cfg["data_dir"]) / "reports"
    rep: Path | None = rep_dir / f"report_{run_id}.html"
    try:
        rep_dir.mkdir(parents=True, exist_ok=True)
        html = render_report(preds, by_match, {"generated": display_now(cfg.get("timezone_display")).strftime(
                                                   "%Y-%m-%d %H:%M"),
                                               "bankroll": risk.bankroll, "live": bool(live_ok), "run_id": run_id,
                                               "tz_display": cfg.get("timezone_display", "Asia/Shanghai"),
                                               "market_mode": market_mode(cfg),
                                               "model_note": cfg.get("report_note"), "reference": reference,
                                               "freshness": fresh, "risk_policy": rp, "errors": errors,
                                               "ai_assess": ai_stats,
                                               "ai_cap": float((cfg["model"].get("ai_assess") or {}).get("cap", 0.04))})
        rep.write_text(html, encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        _err(errors, "report", f"HTML 报告：{e}")
        rep = None
    lap("report")
    res = {"run_id": run_id, "matches": len(preds), "signals": sum(c.accepted and c.stake > 0 for c in all_cands),
            "orders": orders, "report": str(rep) if rep else None, "player_layer": layer_stats,
            "market_anchor": sum(1 for i in infos.values() if i.market), "market_mode": market_mode(cfg),
            "reference": reference,
            "flagged_matches": sum(1 for p in preds if ((p.details or {}).get("reference") or {}).get("flag")),
            "flagged_outcomes": sum(1 for c in all_cands if c.flag), "residual": residual_stats,
            "ai_assess": ai_stats,
            "next_kickoff": min((m.kickoff for m in pm_matches if m.kickoff and m.kickoff > datetime.now(timezone.utc)),
                                default=None),
            "signal_list": [{"match": c.match_key, "bet": c.label, "p_model": round(float(c.p_model), 4),
                             "price": round(float(c.a_eff), 3),  # 含价差与手续费的实际买入均价
                             "ev": round(float(c.ev), 4), "stake_usdc": round(float(c.stake), 2),
                             "p_ref": None if c.p_ref is None else round(float(c.p_ref), 4), "flag": bool(c.flag),
                             "kickoff": kickoff_of[c.match_key].isoformat() if kickoff_of.get(c.match_key) else None,
                             "day_scale": round(float(c.day_scale), 4),
                             "ref_status": c.ref_status,  # missing = 没有博彩参考：flag 为 False 只是"未对照"
                             "tier": c.tier,  # 盘口分层 A（大小 2.5、双方进球）/ B（其它大小线、胜平负）/ C（单队大小、让球）
                             "token_id": c.token_id, "edge": round(float(c.edge), 4),  # edge = 折扣后概率 − 含费均价
                             # 本场首发状态"主队/客队"：official / official_partial / media / expected / none
                             "lineup_status": "/".join(str(lineup_of.get(c.match_key, {}).get(k) or "none")
                                                       for k in ("home", "away"))}
                            for c in all_cands if c.accepted and c.stake > 0],
            # 影子记录（不推荐）：通过了模型全部筛选、只因策略开关（白名单 / max_edge / flag_policy）没推荐的份额；
            # 账本把它们记成假想下注，与推荐组前向比较。shadow_stake = 单独定额时的假想金额（不计单日上限）
            "shadow_list": [{"match": c.match_key, "bet": c.label, "p_model": round(float(c.p_model), 4),
                             "price": round(float(c.a_eff), 3), "ev": round(float(c.ev), 4),
                             "edge": round(float(c.edge), 4), "shadow_stake": round(float(c.shadow_stake), 2),
                             "p_ref": None if c.p_ref is None else round(float(c.p_ref), 4), "flag": bool(c.flag),
                             "ref_status": c.ref_status, "tier": c.tier, "reason": c.reason,
                             "kickoff": kickoff_of[c.match_key].isoformat() if kickoff_of.get(c.match_key) else None}
                            for c in all_cands if c.shadow],
            "risk_policy": rp,
            # 每场的首发状态 {match_key: {home, away: official|official_partial|media|expected|none, fetched_at}}
            "lineups": {p.match_key: (p.details or {}).get("lineup_status") for p in preds},
            "freshness": fresh,  # 数据新鲜度；alerts = 越界项（报告顶部同样列出）
            "polymarket": pm_stats,  # {matches, outcomes, skipped: {原因: 个数}, warnings}
            "stage_seconds": lap.result(),  # 各阶段用时（history、fit、gamma、espn、facts、odds、residual、assess、
                                            # books、price、db、freshness、report、total）
            "fast": bool(fast),
            "errors": errors}  # 各步骤的失败（空 = 全部正常）：{步骤: [说明, ...]}
    try:  # 最近一次扫描的摘要（定时检查读它）；原子写入，不会被读到一半
        write_json_atomic(Path(cfg["data_dir"]) / "last_scan.json", res)
    except (OSError, TypeError, ValueError) as e:
        log.warning("写 last_scan.json 失败：%s", e)
    return res


# ---------------- 首发快速通道（lineups 命令，审计 P1-1） ----------------
def lineup_window(cfg: dict, within_minutes: float, now: datetime | None = None) -> list[dict]:
    """upcoming.json（上一次扫描写的）里 0 < 开球 − 现在 ≤ within_minutes 分钟的比赛。"""
    from .pipeline import _utc

    now = now or datetime.now(timezone.utc)
    out = []
    for u in load_upcoming(Path(cfg["data_dir"]) / "upcoming.json"):
        ko = _utc(u.get("kickoff"))
        if ko is None or u.get("league") not in LEAGUE_SLUGS or not u.get("home") or not u.get("away"):
            continue
        if 0 < (ko - now).total_seconds() / 60 <= within_minutes:
            out.append({"league": u["league"], "home": u["home"], "away": u["away"], "kickoff": ko,
                        "match_key": f"{u['league']}:{ko.strftime('%Y-%m-%d')}:{u['home']}-{u['away']}"})
    return out


def _espn_event_id(es: Espn, m: dict) -> str | None:
    """在开球日前后一天的 ESPN 赛程里找这场比赛的 event id。"""
    slug = LEAGUE_SLUGS[m["league"]]
    for d in (m["kickoff"].date(), m["kickoff"].date() - timedelta(days=1), m["kickoff"].date() + timedelta(days=1)):
        try:
            ev = events_to_df(es.scoreboard(slug, d), m["league"])
        except Exception as e:  # noqa: BLE001
            log.warning("ESPN 赛程 %s %s 失败：%s", slug, d, e)
            continue
        hit = ev[(ev["home"] == m["home"]) & (ev["away"] == m["away"])]
        if len(hit):
            return str(hit.iloc[0]["event_id"])
    return None


def _lineup_hash(starting) -> str:
    import hashlib

    return hashlib.sha1(",".join(str(x) for x in sorted(int(i) for i in starting)).encode()).hexdigest()[:16]


def run_lineups(cfg: dict, within: float = 75.0, until: float = 10.0, poll: float = 120.0, max_wait: float = 55.0,
                es: Espn | None = None, scan=None, sleep=time.sleep, clock=None) -> dict:
    """首发快速通道：盯住 within 分钟内开球的比赛，每 poll 秒（不走缓存）拉一次 ESPN 赛前数据；
    一旦有新出现的首发，马上跑一次 run_scan(days=1, fast=True)（不调大模型、博彩参考只用缓存、历史不下载）。
    窗口内所有比赛两队首发都已扫描过、或都过了"开球前 until 分钟"、或已等了 max_wait 分钟 → 退出。
    状态存 data/lineup_state.json：{match_key: {队名: {"hash": 首发球员 id 的哈希, "seen_at", "scanned"}}}。"""
    clock = clock or (lambda: datetime.now(timezone.utc))
    scan = scan or (lambda: run_scan(cfg, days=1, offline_history=True, fast=True))
    start = clock()
    matches = lineup_window(cfg, within, start)
    out = {"matches": [m["match_key"] for m in matches], "polls": 0, "scans": [], "reason": None}
    if not matches:
        out["reason"] = f"{within:g} 分钟内没有要开球的比赛（以 upcoming.json 为准）"
        return out
    es = es or make_espn(cfg)
    path = Path(cfg["data_dir"]) / "lineup_state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    ids = {m["match_key"]: _espn_event_id(es, m) for m in matches}
    while True:
        now = clock()
        live = [m for m in matches if now < m["kickoff"] - timedelta(minutes=until) and ids.get(m["match_key"])]
        new = []
        for m in live:
            mk = m["match_key"]
            try:
                lu = summary_lineups(es.summary(LEAGUE_SLUGS[m["league"]], ids[mk], final=False, refresh=True),
                                     now.isoformat())
            except Exception as e:  # noqa: BLE001
                log.warning("ESPN 首发 %s 失败：%s", mk, e)
                continue
            st = state.setdefault(mk, {})
            for team in (m["home"], m["away"]):
                if team in lu:
                    h = _lineup_hash(lu[team]["starting"])
                    if (st.get(team) or {}).get("hash") != h:
                        st[team] = {"hash": h, "seen_at": now.isoformat(), "scanned": False}
                        new.append(f"{mk} {team}")
        out["polls"] += 1
        if new:
            log.info("新公布的首发：%s → 快速扫描", "；".join(new))
            try:
                res = scan()
                out["scans"].append({"run_id": (res or {}).get("run_id"), "new": new,
                                     "signals": (res or {}).get("signals"), "lineups": (res or {}).get("lineups")})
                for v in state.values():
                    for t in v.values():
                        t["scanned"] = True
            except Exception as e:  # noqa: BLE001
                log.warning("快速扫描失败（下一轮再试）：%s", e)
                out["scans"].append({"error": str(e)[:200], "new": new})
        try:
            write_json_atomic(path, state)
        except OSError as e:
            log.warning("写 lineup_state.json 失败：%s", e)
        done = all(sum(1 for t in (m["home"], m["away"]) if (state.get(m["match_key"], {}).get(t) or {}).get("scanned"))
                   == 2 for m in matches)
        if done:
            out["reason"] = "窗口内所有比赛两队首发都已扫描"
            break
        if not [m for m in matches if clock() < m["kickoff"] - timedelta(minutes=until) and ids.get(m["match_key"])]:
            out["reason"] = f"所有比赛都已过开球前 {until:g} 分钟（或在 ESPN 找不到）"
            break
        if (clock() - start).total_seconds() / 60 + poll / 60 > max_wait:
            out["reason"] = f"已等待 {max_wait:g} 分钟"
            break
        sleep(poll)
    out["lineups"] = {mk: {t: v.get("seen_at") for t, v in st.items()} for mk, st in state.items()
                      if mk in out["matches"]}
    return out
