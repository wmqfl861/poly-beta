"""比赛日运行（需联网）：抓数据 → 拟合 → 调整 → 与 Polymarket 比价 → 生成建议报告（不下单）。

    python scripts/run_matchday.py --config config.yaml
    python scripts/run_matchday.py --leagues BL2 --no-news --bankroll 500

每个数据源独立容错：某个源失败只会打印警告并跳过对应调整，不会中断整轮计算。
建议在开球前 72h / 24h / 3h / 60min / 5min 各跑一次（见 README 的调度示例）。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Queue

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from blpoly.config import load_config, model_params  # noqa: E402
from blpoly.data import openligadb as oldb  # noqa: E402
from blpoly.data.football_data_uk import load_history  # noqa: E402
from blpoly.data.xg import add_xg  # noqa: E402
from blpoly.features.availability import Absence  # noqa: E402
from blpoly.features.discipline import CardEvent, compute_suspensions  # noqa: E402
from blpoly.features.schedule_form import rest_days  # noqa: E402
from blpoly.iosafe import atomic_to_csv  # noqa: E402
from blpoly.logutil import install_redaction, redact  # noqa: E402
from blpoly.model.dixon_coles import fit_dixon_coles, priors_for_new_teams  # noqa: E402
from blpoly.model.markets import MarketSpec  # noqa: E402
from blpoly.pipeline import (MatchInput, evaluate_tokens, finalize_day, price_match, size_match,  # noqa: E402
                             write_minimal_report, write_report)
from blpoly.runstatus import STATUS  # noqa: E402
from blpoly.textutil import best_match, team_key  # noqa: E402

log = logging.getLogger("matchday")


def safe(label: str, fn, *a, default=None, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001 — 每个数据源都允许失败
        log.warning("%s 失败：%s", label, e)
        STATUS.add("warn", label, f"失败：{redact(str(e))[:120]}")   # 报告顶部「本次运行状态」里也能看到（F18）
        return default


def swap_spec(s: MarketSpec) -> MarketSpec:
    """Polymarket 主客与赛程相反时，把盘口里的主/客对调。"""
    kind = {"home_win": "away_win", "away_win": "home_win"}.get(s.kind, s.kind)
    team = {"home": "away", "away": "home"}.get(s.team or "", s.team)
    return MarketSpec(kind, s.line, team, s.negate)


def card_store(cfg, lg: str) -> Path:
    return Path(cfg.data_dir) / f"cache/cards_{lg}_{cfg.season}.csv"


def update_cards(api, cfg, lg: str, fixtures_all: list[dict], max_calls: int) -> list[CardEvent]:
    """增量抓取已结束比赛的牌面事件，累积存到本地（首次运行可用 --backfill-cards 分几天补齐）。"""
    from blpoly.data.api_football import events_to_cards

    store = card_store(cfg, lg)
    old = pd.read_csv(store, parse_dates=["date"]) if store.exists() else pd.DataFrame(columns=["fixture", "date", "team", "player", "card"])
    done = set(old["fixture"].astype(int)) if len(old) else set()
    finished = [f for f in fixtures_all if (f.get("fixture") or {}).get("status", {}).get("short") in ("FT", "AET", "PEN")]
    finished.sort(key=lambda f: f["fixture"]["date"], reverse=True)
    new_rows, calls = [], 0
    for f in finished:
        fid = int(f["fixture"]["id"])
        if fid in done or calls >= max_calls:
            continue
        evs = safe(f"事件 {fid}", api.events, fid, default=[])
        calls += 1
        for e in events_to_cards(evs, f["fixture"]["date"]):
            new_rows.append({"fixture": fid, "date": pd.Timestamp(e.date).tz_localize(None) if pd.Timestamp(e.date).tzinfo else e.date,
                             "team": e.team, "player": e.player, "card": e.card})
        if not evs:
            new_rows.append({"fixture": fid, "date": pd.Timestamp(f["fixture"]["date"]).tz_localize(None), "team": "", "player": "", "card": ""})
    allc = pd.concat([old, pd.DataFrame(new_rows)], ignore_index=True)
    atomic_to_csv(allc, store, index=False)
    allc = allc[allc["card"].isin(["Y", "YR", "R"])]
    return [CardEvent(pd.Timestamp(r.date), r.team, r.player, r.card) for r in allc.itertuples()]


def load_manual(manual_dir: Path, to_model, absences: dict, squads: dict) -> None:
    """手工补充（优先级最高）：
    data/manual/absences.csv  列：team,player,prob_out,reason,position   （prob_out=0 表示确认可出场，会移除其它来源的同名缺阵）
    data/manual/players.csv   列：team,player,position,quality,start_rate,att_share（覆盖/补充名单）
    """
    from blpoly.features.availability import Player
    from blpoly.textutil import person_key

    f = manual_dir / "players.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            t = to_model(str(r.team))
            if not t:
                continue
            lst = [p for p in squads.get(t, []) if person_key(p.name) != person_key(str(r.player))]
            num = lambda v: None if pd.isna(v) else float(v)  # noqa: E731
            lst.append(Player(str(r.player), t, str(r.position), num(r.quality), num(getattr(r, "att_share", None)), num(r.start_rate)))
            squads[t] = lst
    f = manual_dir / "absences.csv"
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            t = to_model(str(r.team))
            if not t:
                continue
            keep = [a for a in absences.get(t, []) if person_key(a.player) != person_key(str(r.player))]
            if float(r.prob_out) > 0:
                keep.append(Absence(str(r.player), t, float(r.prob_out), f"手工：{getattr(r, 'reason', '')}", "manual",
                                    position=getattr(r, "position", None) if not pd.isna(getattr(r, "position", None)) else None))
            absences[t] = keep


@dataclass
class Job:
    league: str
    model: object
    inp: MatchInput
    raw: tuple[str, str]          # 赛程源里的主客队名（查新闻用）
    game: object | None = None    # 对应的 Polymarket 比赛
    li: str = "na"                # LigaInsider：ok（两队都取到）/ fail / na（德乙没有）/ off（没开）


def _utc(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col, utc=True)


def missing_results(season_df: pd.DataFrame | None, H: pd.DataFrame, model_teams: list[str], now: pd.Timestamp,
                    season_start: pd.Timestamp, settle_hours: float = 12.0) -> pd.DataFrame:
    """F17：OpenLigaDB 里本赛季已经踢完（开球早于 settle_hours 小时前）、历史数据（football-data.co.uk）里还没有的比赛。
    按（主队、客队，日期相差不超过 1 天）比，队名换成模型队名；对不上模型队名的比赛不比。
    返回列 date（英国日期，和历史数据同口径）, home, away, hg, ag, hthg, htag 的 DataFrame。"""
    cols = ["date", "home", "away", "hg", "ag", "hthg", "htag"]
    if season_df is None or season_df.empty or H is None or H.empty:
        return pd.DataFrame(columns=cols)
    f = season_df[season_df["finished"].astype(bool) & season_df["hg"].notna() & season_df["ag"].notna()].copy()
    ko = pd.to_datetime(f["kickoff"], utc=True)
    f = f[(ko < now - pd.Timedelta(hours=settle_hours)) & (ko.dt.tz_localize(None) >= season_start)]
    if f.empty:
        return pd.DataFrame(columns=cols)
    names = {n: best_match(n, model_teams) for n in set(f["home"]) | set(f["away"])}
    f["home"], f["away"] = f["home"].map(names), f["away"].map(names)
    f = f.dropna(subset=["home", "away"])
    f["date"] = pd.to_datetime(f["kickoff"], utc=True).dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    have = H.loc[H["date"] >= season_start - pd.Timedelta(days=2), ["date", "home", "away"]]
    seen = {}
    for r in have.itertuples(index=False):
        seen.setdefault((r.home, r.away), []).append(pd.Timestamp(r.date))
    miss = [r for r in f.itertuples(index=False)
            if not any(abs((d - r.date).days) <= 1 for d in seen.get((r.home, r.away), []))]
    out = pd.DataFrame([{c: getattr(r, c, None) for c in cols} for r in miss], columns=cols)
    for c in ("hg", "ag", "hthg", "htag"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def prepare_league(lg: str, cfg, args, ctx: dict) -> tuple[list[Job], dict]:
    """一个联赛：赛程 → 模型 → 赔率 → 伤停/停赛/名单 → 休息天数 → Polymarket 盘口。"""
    hist, now = ctx["hist"], ctx["now"]
    now_naive = now.tz_localize(None)
    data_dir = Path(cfg.data_dir)
    fx = safe(f"{lg} 赛程（OpenLigaDB）", oldb.upcoming, lg, cfg.season, cfg.polymarket.horizon_days, default=pd.DataFrame())
    if (fx is None or fx.empty) and lg == "BL1" and os.getenv("FOOTBALL_DATA_ORG_KEY"):
        from blpoly.data import football_data_org as fdo

        fx = safe("德甲赛程（football-data.org 备援）", fdo.upcoming, lg, cfg.polymarket.horizon_days, default=pd.DataFrame())
    if fx is not None and not fx.empty:
        # 已经开球的比赛不再定价（赛程源会保留开球 2 小时内、未结束的比赛；拿赛前概率去比滚球价格会出假信号）
        ko = pd.to_datetime(fx["kickoff"], utc=True)
        keep = ko > now
        if getattr(args, "kickoff_within", None):
            keep &= ko <= now + pd.Timedelta(hours=args.kickoff_within)
        fx = fx[keep].reset_index(drop=True)
        if fx.empty:
            log.info("%s 没有待开球的比赛%s", lg, f"（未来 {args.kickoff_within:g} 小时内）" if getattr(args, "kickoff_within", None) else "")
            return [], {}
    if fx is None or fx.empty:
        log.warning("%s 未来 %s 天没有比赛", lg, cfg.polymarket.horizon_days)
        return [], {}
    H = hist[hist["league"] == lg]
    model_teams = sorted(set(H["home"]) | set(H["away"]))
    name_map = {n: (best_match(n, model_teams) or n) for n in sorted(set(fx["home"]) | set(fx["away"]))}
    unmapped = [n for n, m in name_map.items() if m not in model_teams]
    if unmapped:
        log.warning("%s 赛程队名未能对应到历史数据：%s", lg, unmapped)
    season_start = pd.Timestamp(cfg.season, 7, 1)
    # 本赛季 OpenLigaDB 全季赛程（F17 核对历史数据有没有滞后；后面算休息天数也用它，一次运行只取一次）
    season_df = safe(f"OpenLigaDB {lg} 赛程", lambda: oldb.to_frame(oldb.get_matchdata(lg, cfg.season), lg), default=None)
    miss = missing_results(season_df, H, model_teams, now, season_start)
    hl_patch = None
    if not miss.empty:
        teams = sorted(set(miss["home"]) | set(miss["away"]))
        patch_on = bool(getattr(getattr(cfg, "data", None), "patch_missing_results", False))
        STATUS.add("warn", "历史数据", f"{lg} 历史数据比 OpenLigaDB 少 {len(miss)} 场已踢完的比赛（football-data.co.uk 还没更新）："
                   f"涉及 {'、'.join(teams[:10])}{' 等' if len(teams) > 10 else ''}；"
                   + ("已按 data.patch_missing_results 用 OpenLigaDB 的比分补进模型（射门等技术统计为空）" if patch_on else
                      "这些球队的近期状态、Elo、DC 评分少算了最近的比赛（data.patch_missing_results 关着，只提示不补）"))
        if patch_on:  # F17 第 2 步（D9 没答复，默认关）：把缺的比赛用 OpenLigaDB 的比分补进去再拟合
            hl_patch = miss.assign(league=lg, season=cfg.season)
            H = pd.concat([H, hl_patch], ignore_index=True).sort_values("date").reset_index(drop=True)
    mp = model_params(cfg, lg)
    prev = safe("上赛季末模型", fit_dixon_coles, H, ref_date=season_start, league=lg, **mp)
    cur_teams = sorted(set(name_map.values()) | set(H.loc[H["date"] >= season_start, "home"]))
    model = fit_dixon_coles(H, ref_date=now_naive, priors=priors_for_new_teams(prev, cur_teams), extra_teams=cur_teams, league=lg, **mp)
    log.info("%s 模型：%d 场，半衰期 %.0f 天，κ=%.2f，xG 权重 %.1f；主场优势 %.3f，ρ=%.3f", lg, model.n_matches,
             mp["half_life_days"], mp["kappa"], mp["xg_weight"], model.home_adv, model.rho)
    teams_here = sorted(set(name_map.values()))
    raw_of = {m: n for n, m in name_map.items()}

    # 特征模型（默认）：DC 作为特征之一，直接预测每队进球
    glm_lams: dict = {}
    if getattr(cfg.model, "kind", "dc") == "glm" and ctx.get("hist_long") is not None:
        from blpoly.model.goal_glm import dc_history, glm_lambdas

        def _glm():
            HL = ctx["hist_long"] if hl_patch is None else pd.concat([ctx["hist_long"], hl_patch], ignore_index=True)
            dc_hist = dc_history(HL, lg, data_dir / f"cache/dc_wf_{lg}.csv", mp, now_naive)
            fixtures, dc_up = [], {}
            for r in fx.itertuples():
                h_, a_ = name_map[r.home], name_map[r.away]
                if model.has_team(h_) and model.has_team(a_):
                    day = r.kickoff.tz_convert("Europe/Berlin").tz_localize(None).normalize()
                    fixtures.append((h_, a_, day))
                    dc_up[(h_, a_)] = model.lambdas(h_, a_)
            return glm_lambdas(HL[(HL["league"] == lg) & (HL["date"] < now_naive)], dc_hist, fixtures, dc_up,
                               alpha=float(getattr(cfg.model, "glm_alpha", 0.1)))

        glm_lams = safe(f"{lg} 特征模型", _glm, default={}) or {}
        log.info("%s 特征模型：%d 场给出预期进球（其余用 DC）", lg, len(glm_lams))

    def to_model(n: str) -> str | None:
        return best_match(n, teams_here) if n else None

    # 市场先验（最锐利的一家，通常是 Pinnacle）
    odds = {}
    oa = ctx.get("odds_api")
    if oa is not None:
        from blpoly.data.odds_api import cached_odds, odds_frame

        oc = cfg.odds_api

        def _odds():
            ev, info = cached_odds(oa, lg, data_dir / "cache", float(getattr(oc, "cache_minutes", 0) or 0),
                                   int(getattr(oc, "min_remaining", 0) or 0))
            return odds_frame(ev), info

        df, info = safe(f"{lg} 赔率（The Odds API）", _odds, default=(pd.DataFrame(), None))
        for r in df.itertuples():
            h, a = to_model(r.home), to_model(r.away)
            if h and a:
                odds[(h, a)] = {k: getattr(r, k, None) for k in ("h", "d", "a", "total_line", "over", "under", "book_1x2", "book_ou", "asof")}
        if info and info["source"] == "cache":
            log.info("%s 赔率：用 %.0f 分钟前取的缓存（当时 The Odds API 剩余额度 %s），%d 场", lg, info["age_min"], info["remaining"], len(odds))
        elif info and info["source"] == "skipped":
            log.warning("%s 赔率：The Odds API 上次剩余额度 %s，低于 odds_api.min_remaining，本次不请求", lg, info["remaining"])
        else:
            log.info("%s 赔率：%d 场；The Odds API 剩余额度 %s", lg, len(odds), oa.remaining)
    # 参考赔率备援（用户 12-14 同意）：The Odds API 没给出的比赛，用 football-data.co.uk fixtures.csv 的市场平均赔率作参考
    if getattr(cfg.market_prior, "fallback_fixtures_csv", False) and cfg.market_prior.enabled:
        need = {(name_map[r.home], name_map[r.away]): r.kickoff for r in fx.itertuples()}
        need = {k: v for k, v in need.items() if k not in odds}
        if need:
            from blpoly.data.football_data_uk import fixture_odds, load_fixtures

            if "fdcouk_fixtures" not in ctx:  # 一次运行只下载一次
                ctx["fdcouk_fixtures"] = safe("football-data.co.uk 赛前赔率（fixtures.csv）", load_fixtures, default=None)
            n_fb = 0
            for r in fixture_odds(ctx.get("fdcouk_fixtures"), lg).itertuples():
                h = r.home if r.home in teams_here else to_model(r.home)
                a = r.away if r.away in teams_here else to_model(r.away)
                ko_ = need.get((h, a))
                if ko_ is None or abs((ko_.tz_convert("Europe/Berlin").tz_localize(None).normalize() - r.date).days) > 1:
                    continue
                odds[(h, a)] = {k: getattr(r, k, None) for k in ("h", "d", "a", "total_line", "over", "under", "book_1x2", "book_ou")}
                odds[(h, a)]["asof"] = None
                n_fb += 1
            log.info("%s 参考赔率备援（football-data.co.uk 市场平均）：缺参考的 %d 场里补上 %d 场", lg, len(need), n_fb)

    # 伤停、停赛、名单
    absences: dict[str, list[Absence]] = {}
    squads: dict = {}
    api = ctx.get("api")
    if api is not None and ctx.get("api_season"):
        from blpoly.data.api_football import injuries_to_absences

        for x in safe(f"{lg} 伤停", lambda: injuries_to_absences(api.injuries(lg, cfg.season)), default=[]) or []:
            t = to_model(x.team)
            if t and (x.asof is None or abs((x.asof.tz_convert("UTC") if x.asof.tzinfo else x.asof.tz_localize("UTC")) - now) < pd.Timedelta(days=cfg.polymarket.horizon_days)):
                absences.setdefault(t, []).append(x)
        fixtures_all = safe(f"{lg} 赛季赛程", api.fixtures, lg, cfg.season, default=[]) or []
        cards = update_cards(api, cfg, lg, fixtures_all, args.backfill_cards)
        dates: dict[str, list] = {}
        for f in fixtures_all:
            d = pd.Timestamp(f["fixture"]["date"]).tz_convert("UTC").tz_localize(None)
            for side in ("home", "away"):
                t = to_model(f["teams"][side]["name"])
                if t:
                    dates.setdefault(t, []).append(d)
        for r in fx.itertuples():
            ko = r.kickoff.tz_convert("UTC").tz_localize(None)
            evs = [CardEvent(c.date, to_model(c.team) or c.team, c.player, c.card) for c in cards]
            susp, _ = compute_suspensions([e for e in evs if e.team in (name_map[r.home], name_map[r.away])], dates, ko)
            for s_ in susp:
                absences.setdefault(s_.team, []).append(Absence(s_.player, s_.team, 1.0, s_.reason, "cards"))
    if api is not None:
        from blpoly.data.api_football import squads_for

        res = safe(f"{lg} 球员名单（API-Football）", squads_for, api, {t: [raw_of.get(t, t)] for t in teams_here}, default=({}, {}))
        squads.update(res[0])
        log.info("%s 名单：%d/%d 队（%s）", lg, len(res[0]), len(teams_here), "，".join(f"{k}→{v}" for k, v in res[1].items()))
    if lg == "BL1" and len(squads) < len(teams_here) and os.getenv("FOOTBALL_DATA_ORG_KEY"):
        from blpoly.data import football_data_org as fdo
        from blpoly.features.availability import Player

        sq = safe("德甲名单（football-data.org）", fdo.squads, "BL1", cfg.season, cache_dir=data_dir / "cache") or {}
        got = []
        for name, players in sq.items():
            t = to_model(name)
            if t and t not in squads:
                squads[t] = [Player(n, t, pos) for n, pos in players]
                got.append(t)
        log.info("德甲名单（football-data.org）：%d 队", len(got))
    if lg == "BL1" and cfg.model.use_understat:
        from blpoly.data.understat import league_data, squads_from_players

        d = safe("Understat 球员", league_data, cfg.season, cache_dir=data_dir / "cache/understat")
        if d:
            squads.update(squads_from_players(d, teams_here))
    dfb = ctx.get("dfb")
    if dfb is not None and not dfb.empty:
        from blpoly.data.dfb import to_absences

        n0 = sum(len(v) for v in absences.values())
        for x in to_absences(dfb[dfb["league"] == lg]):
            t = to_model(x.team)
            if t:
                absences.setdefault(t, []).append(x)
        log.info("%s DFB 停赛：%d 人", lg, sum(len(v) for v in absences.values()) - n0)
    li_teams: set | None = None
    if lg == "BL1" and getattr(cfg.adjustments.news, "ligainsider", True) and not args.no_news:
        li_teams = add_ligainsider(teams_here, absences, squads, data_dir, now)
    load_manual(data_dir / "manual", to_model, absences, squads)

    # 休息天数（联赛 + 德国杯 + 欧战）
    frames = []
    for c in (lg, "DFB"):
        f = season_df if c == lg else safe(f"OpenLigaDB {c} 赛程", lambda c=c: oldb.to_frame(oldb.get_matchdata(c, cfg.season), c),
                                            default=None)
        if f is not None and not f.empty:
            frames.append(f[["kickoff", "home", "away"]].assign(kickoff=lambda d: _utc(d["kickoff"])))
    euro = ctx.get("euro")
    if euro is not None and not euro.empty:
        frames.append(euro[["kickoff", "home", "away"]].assign(kickoff=lambda d: _utc(d["kickoff"])))
    played = pd.concat(frames, ignore_index=True).dropna(subset=["kickoff"]) if frames else pd.DataFrame()
    if not played.empty:
        played = played.assign(date=played["kickoff"].dt.tz_localize(None),
                               home=played["home"].map(lambda n: to_model(n) or n),
                               away=played["away"].map(lambda n: to_model(n) or n))

    # Polymarket
    games, books = [], {}
    if not args.no_polymarket:
        from blpoly.polymarket.clob import ClobPublic
        from blpoly.polymarket.gamma import GammaClient

        extra = getattr(cfg.polymarket.extra_tag_ids, lg, []) if hasattr(cfg.polymarket.extra_tag_ids, lg) else []
        games = safe(f"{lg} Polymarket 盘口", GammaClient().discover_games, lg, cfg.polymarket.horizon_days, extra_tag_ids=extra, default=[]) or []
        bad_lines = [x for g in games for x in getattr(g, "problems", [])]
        if bad_lines:  # F14：题目里的线和 line 字段对不上的盘口已跳过
            STATUS.add("warn", "Polymarket 盘口", f"{lg} {len(bad_lines)} 个盘口题目里的线和 line 字段对不上，已跳过：{bad_lines[0][:100]}")

    jobs = []
    for r in fx.itertuples():
        h, a = name_map[r.home], name_map[r.away]
        if not (model.has_team(h) and model.has_team(a)):
            log.warning("模型缺少球队 %s / %s，跳过", h, a)
            continue
        ko = r.kickoff.tz_convert("UTC").tz_localize(None)
        rd = {t: (rest_days(t, ko, played) if not played.empty else None) for t in (h, a)}
        inp = MatchInput(lg, h, a, r.kickoff, odds=odds.get((h, a)), absences={t: absences.get(t, []) for t in (h, a)},
                         squads={t: squads.get(t, []) for t in (h, a)}, news={}, rest_days=rd, labels={h: r.home, a: r.away},
                         lam_override=glm_lams.get((h, a)), lam_dc=model.lambdas(h, a))
        if inp.odds is None:
            inp.flags.append("没有取到外部赔率：只用模型，不融合市场先验")
        g = next((g for g in games if {team_key(g.home), team_key(g.away)} == {team_key(r.home), team_key(r.away)}
                  or {to_model(g.home), to_model(g.away)} == {h, a}), None)
        if g is None and games:
            log.warning("%s vs %s 在 Polymarket 上没找到对应比赛", r.home, r.away)
        g = check_pm_game(g, r, h, a, to_model, now)   # F14：主客方向、开球时间和赛程交叉核对
        li = "na" if lg != "BL1" else ("off" if li_teams is None else ("ok" if {h, a} <= li_teams else "fail"))
        jobs.append(Job(lg, model, inp, (r.home, r.away), g, li))
    if not args.no_polymarket and games:
        # 只取能对上赛程的比赛的订单簿（F3 第 3 步：1 小时扫描只算 1 场，以前却取了 11 场 770 个）。这一次的报价给
        # 「读新闻前先更新收盘报价」用；读完新闻后会再取一次（见 _run）
        from blpoly.polymarket.clob import ClobPublic

        toks = [t.token_id for j in jobs if j.game is not None for t in j.game.tokens]
        books = safe("订单簿", ClobPublic().books, toks, default={}) if toks else {}
        books = {} if books is None else books        # 全部没取到时也要留着 BookMap（带 failed_tokens），才看得见
        report_book_failures(books, len(toks), f"{lg} 订单簿")
        ctx.setdefault("book_t0", time.monotonic())
        log.info("%s Polymarket：%d 场比赛，对上赛程 %d 场、%d 个结果代币，%d 个订单簿", lg, len(games),
                 sum(j.game is not None for j in jobs), len(toks), len(books))
    return jobs, books


KICKOFF_GAP_MIN = 15   # Polymarket 的开球时间和赛程差这么多分钟以上就记警告（F14）


def pm_orientation(g, raw_home: str, raw_away: str, h: str, a: str, to_model) -> str | None:
    """Polymarket 这场比赛的主客和赛程的关系：same / swapped；判断不了返回 None（F14）。
    先用两边的原始队名直接判断（_side 必须一个是 home、一个是 away），判断不了再用模型队名；两种都能判断但结论相反也算判断不了。"""
    from blpoly.polymarket.gamma import _side

    ok = (("home", "away"), ("away", "home"))
    raw = (_side(g.home, raw_home, raw_away), _side(g.away, raw_home, raw_away))
    mdl = ({h: "home", a: "away"}.get(to_model(g.home)), {h: "home", a: "away"}.get(to_model(g.away)))
    if raw in ok and mdl in ok and raw != mdl:
        return None
    side = raw if raw in ok else mdl if mdl in ok else None
    return None if side is None else ("same" if side == ("home", "away") else "swapped")


def check_pm_game(g, r, h: str, a: str, to_model, now: pd.Timestamp):
    """对上赛程的 Polymarket 比赛做交叉核对（F14），返回能用的比赛或 None：
    - 主客方向判断不了 → 这场不比价、记警告；Polymarket 主客和赛程相反 → 把盘口里的主 / 客对调；
    - Polymarket 的开球时间和赛程差 15 分钟以上 → 记警告；Polymarket 显示已经开球 → 这场不比价（不拿赛前概率去比滚球价格）。"""
    if g is None:
        return None
    from blpoly.pipeline import _bj

    who = f"{r.home} vs {r.away}"
    side = pm_orientation(g, r.home, r.away, h, a, to_model)
    if side is None:
        log.warning("%s：Polymarket 的主客（%s / %s）对不上赛程，这场不比价", who, g.home, g.away)
        STATUS.add("warn", "Polymarket 对阵", f"{who}：Polymarket 的主客（{g.home} / {g.away}）对不上赛程，这场不比价")
        return None
    if side == "swapped":                       # Polymarket 主客与赛程相反
        for t in g.tokens:
            t.spec = swap_spec(t.spec)
    ko_pm = getattr(g, "kickoff", None)
    if ko_pm is not None:
        ko_fx = pd.Timestamp(r.kickoff)
        ko_fx = ko_fx.tz_localize("UTC") if ko_fx.tzinfo is None else ko_fx
        gap = abs((ko_pm - ko_fx).total_seconds()) / 60
        if gap > KICKOFF_GAP_MIN:
            STATUS.add("warn", "开球时间", f"{who}：Polymarket 的开球时间（北京 {_bj(ko_pm)}）和赛程（北京 {_bj(ko_fx)}）差 {gap:.0f} 分钟")
        if ko_pm <= now:
            STATUS.add("warn", "开球时间", f"{who}：Polymarket 显示已经开球（北京 {_bj(ko_pm)}），这场不比价")
            return None
    return g


def report_book_failures(books, n_wanted: int, label: str) -> None:
    """订单簿有分片 / 结果没取到时写进运行状态（F14）：这些结果会退回 Gamma 摘要报价（没有挂单量），纸面记录里 quote_src=gamma。"""
    ft = getattr(books, "failed_tokens", None) or []
    if ft:
        STATUS.add("warn", label, f"{len(ft)} / {n_wanted} 个结果没取到订单簿（{getattr(books, 'failed_chunks', 0)} 个分片整批失败），"
                   "这些结果用 Gamma 摘要报价（没有挂单量，记录里 quote_src=gamma）")


def add_ligainsider(teams: list[str], absences: dict, squads: dict, data_dir: Path, now: pd.Timestamp) -> set:
    """LigaInsider（德甲）：编辑维护的下一场缺阵名单、预计首发里带伤的人；缺阵球员的本赛季首发占比写进名单，
    缺阵损失按首发率加权（和 Transfermarkt 首发名单回测校准的口径一致）。"""
    from blpoly.data import ligainsider as li
    from blpoly.features.availability import Player
    from blpoly.textutil import person_key

    infos = safe("LigaInsider 缺阵名单", li.fetch_teams, teams, cache_dir=data_dir / "cache/ligainsider", default={}) or {}
    n = 0
    for team, info in infos.items():
        for x in li.to_absences(info, now):
            absences.setdefault(team, []).append(x)
            n += 1
        sq = squads.setdefault(team, [])
        for name, (rate, pos) in li.start_rates(info).items():
            hit = best_match(name, [q.name for q in sq], key=person_key) if sq else None
            if hit:
                for q in sq:
                    if q.name == hit:
                        q.start_rate = rate
                        if pos and q.position == "MID" and pos != "MID":
                            q.position = pos
            else:
                sq.append(Player(name, team, pos or "MID", start_rate=rate))
    log.info("LigaInsider：%d 队，缺阵 / 带伤 %d 人", len(infos), n)
    if len(infos) < len(teams):  # 网页改版时可能一个都对不上、也不报错
        STATUS.add("warn", "LigaInsider", f"{len(teams) - len(infos)} / {len(teams)} 支球队没取到："
                   f"{'、'.join(t for t in teams if t not in infos)[:120]}")
    no_box = sorted(t for t, inf in infos.items() if getattr(inf, "opponent", None) is None)
    if no_box:  # 球队页取到了、但没有「Gegen … fehlen」那一节：缺阵名单是空的，不是「全员健康」（12-14 实测出现过）
        STATUS.add("warn", "LigaInsider", f"{len(no_box)} / {len(infos)} 支球队的页面上没有「Gegen … fehlen」缺阵一节"
                   f"（网站改版，或者还没更新到下一场），这些队这次没有 LigaInsider 缺阵：{'、'.join(no_box)[:120]}")
    return set(infos)


def read_news(jobs: list[Job], articles_pool: list, cfg, now: pd.Timestamp, budget_sec: float | None = None) -> dict:
    """给每支球队找相关新闻，交给 LLM 抽取伤停/阵容事件（并行，每个线程独占一个客户端）。

    F6：按文章缓存（blpoly/news/cache.py，data/cache/news_v3/）。每队把相关文章分成「有缓存」和「待读」，只有待读的
    按 llm.articles_per_call 分批交给大模型；读成功的一批按事件的 article_id 归到各篇文章、每篇写一个缓存文件
    （没有事件的也写，下次不再重读）；article_id 不在这一批里的事件丢弃、计入被拒；失败或跳过的一批不写缓存，下次重试。
    最后把缓存里的和新读的原始事件合在一起重新校验（validate_events），所以改校验规则不用作废缓存。
    F9：总时限 budget_sec（不给就用 llm.budget_sec，默认 1000 秒），从这里一开始（抓各队 feed 之前）起算；
    每批开始前剩余时间少于 llm.batch_min_sec（默认 30 秒）就跳过，这一批的超时取 min(配置的 timeout, 剩余时间)；
    先读离开球最近的比赛；没读成的篇数记在 j.inp.news[队]["unread"]。返回统计。"""
    from blpoly.news import cache as ncache
    from blpoly.news.extractor import (EXTRACT_VERSION, drop_opponent_players, events_to_signals, extract_raw,
                                       validate_events)
    from blpoly.news.llm_client import from_config
    from blpoly.news.sources import fetch_feed, google_news_url, relevant, team_feeds

    t_start = time.monotonic()
    budget = float(budget_sec if budget_sec is not None else (getattr(cfg.llm, "budget_sec", 1000) or 0))
    deadline = t_start + budget
    min_batch = float(getattr(cfg.llm, "batch_min_sec", 30) or 0)
    llm_timeout = float(getattr(cfg.llm, "timeout", 300) or 300)
    stats = {"teams": 0, "articles": 0, "cached": 0, "read": 0, "skipped": 0, "failed": 0, "llm_unavailable": False,
             "budget": budget, "google_news_cut": 0, "llm_calls": 0}
    nc = cfg.adjustments.news
    clear_min = float(getattr(nc, "clear_min_certainty", 0.7))   # F7：新闻要把握度够高、明确说能出场，才清掉别的来源的缺阵
    tasks = []
    team_cache: dict[str, list] = {}
    for j in jobs:
        for side, team, opp, raw in (("home", j.inp.home, j.inp.away, j.raw[0]), ("away", j.inp.away, j.inp.home, j.raw[1])):
            names = [p.name for p in j.inp.squads.get(team, [])]
            since = now - pd.Timedelta(hours=nc.lookback_hours)
            rel = relevant(articles_pool, [raw, team], names, since=since)
            if getattr(nc, "team_feeds", True):  # kicker 球队 feed、地方报纸：本身就是写这支队的，不再要求文中出现队名
                if team not in team_cache:
                    team_cache[team] = []
                    for src, url in team_feeds(team):
                        team_cache[team] += safe(f"{src} {team}", fetch_feed, url, src, default=[]) or []
                rel += relevant(team_cache[team], [raw, team], names, since=since, require_team=False)
            if nc.google_news:  # 按队名检索的结果本身就是关于这支队的，不再要求文中出现队名
                if time.monotonic() - t_start > budget / 3:  # 抓 feed 用掉三分之一预算之后，剩下的球队不再查 Google News
                    stats["google_news_cut"] += 1
                else:
                    q = f'"{raw}" (verletzt OR fällt OR fehlt OR fraglich OR Sperre OR Startelf OR Trainer OR Ausfall)'
                    g = safe(f"Google News {raw}", fetch_feed, google_news_url(q), "google_news", default=[]) or []
                    rel += relevant(g, [raw, team], names, since=since, require_team=False)
            far = pd.Timestamp(0, tz="UTC")
            uniq = {}
            for a in sorted(rel, key=lambda a: a.published if a.published is not None else far, reverse=True):
                uniq.setdefault(a.title.lower()[:60], a)
            rel = list({a.id: a for a in uniq.values()}.values())[: nc.max_articles_per_team]   # 同一个链接只留一篇
            tasks.append({"job": j, "side": side, "team": team, "opp": opp, "rel": rel, "names": names})
    if stats["google_news_cut"]:
        STATUS.add("warn", "新闻", f"抓 feed 用掉了三分之一以上的时间预算，{stats['google_news_cut']} 支球队这次没查 Google News")
    stats["teams"] = len(tasks)
    stats["articles"] = sum(len(t["rel"]) for t in tasks)

    # F6：先查按文章的缓存，只有没缓存的文章才交给大模型
    cache_dir = Path(cfg.data_dir) / ncache.CACHE_SUBDIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = cfg.llm.model
    for t in tasks:
        t["keys"] = {a.id: ncache.article_key(model, EXTRACT_VERSION, t["team"], t["opp"], t["job"].inp.kickoff, a)
                     for a in t["rel"]}
        t["raw"], t["todo"], t["dropped"], t["sec"] = {}, [], 0, 0.0
        t["n"] = {"cache": 0, "read": 0, "skipped": 0, "failed": 0}
        for a in t["rel"]:
            ev = ncache.get(cache_dir, t["keys"][a.id])
            if ev is None:
                t["todo"].append(a)
            else:
                t["raw"][a.id] = ev
                t["n"]["cache"] += 1
    # 思考模式下一次读太多篇会超过代理的连接时长，按 articles_per_call 分批；先读离开球最近的比赛
    per = max(1, int(getattr(cfg.llm, "articles_per_call", 6) or 6))
    chunks = [(t, t["todo"][i:i + per]) for t in tasks for i in range(0, len(t["todo"]), per)]
    chunks.sort(key=lambda c: c[0]["job"].inp.kickoff)
    workers = max(1, int(getattr(cfg.llm, "workers", 2) or 1))
    pool: Queue = Queue()
    if chunks:
        for _ in range(workers):
            c = safe("LLM 初始化", from_config, cfg.llm)
            if c is not None:
                pool.put(c)
        if pool.empty():
            stats["llm_unavailable"] = True
            n_todo = sum(len(t["todo"]) for t in tasks)
            STATUS.add("error", "新闻", f"大模型客户端初始化失败，{n_todo} 篇没缓存的新闻这次没读"
                       f"（只用了缓存里的 {sum(t['n']['cache'] for t in tasks)} 篇；新闻修正可能不完整）")
            for t in tasks:
                t["n"]["failed"] += len(t["todo"])
            chunks = []
        else:
            log.info("新闻：%d 支球队、相关 %d 篇，其中 %d 篇有缓存，%d 篇待读（%d 批，%s，%d 路并行，时间预算 %.0f 秒）", len(tasks),
                     stats["articles"], sum(t["n"]["cache"] for t in tasks), sum(len(t["todo"]) for t in tasks), len(chunks),
                     cfg.llm.model, pool.qsize(), budget)

    def run(item):
        """读一批没缓存的文章。返回 (item, {article_id: 原始事件}, 丢弃的事件数, 秒, 状态)；状态：read / skipped / failed。"""
        t, arts = item
        j = t["job"]
        if deadline - time.monotonic() < max(min_batch, 0.0) or deadline - time.monotonic() <= 0:
            return item, {}, 0, 0.0, "skipped"
        llm = pool.get()
        t0 = time.time()
        try:
            left = deadline - time.monotonic()
            if left < max(min_batch, 0.0) or left <= 0:
                return item, {}, 0, 0.0, "skipped"
            raw = extract_raw(llm, t["team"], t["opp"], j.inp.kickoff, arts, t["names"], timeout=min(llm_timeout, left))
        except Exception as e:  # noqa: BLE001
            log.warning("%s 新闻抽取失败：%s", t["team"], e)
            return item, {}, 0, time.time() - t0, "failed"
        finally:
            pool.put(llm)
        sec = time.time() - t0
        by_id: dict[str, list] = {a.id: [] for a in arts}
        dropped = 0
        for e in raw:
            aid = str(e.get("article_id", "")).strip()
            if aid in by_id:
                by_id[aid].append(e)
            else:                                  # article_id 不在这一批里（编造的、或正文里伪造的编号）：丢弃
                dropped += 1
        for a in arts:                             # 每篇各写一个缓存文件，没有事件的也写
            safe("新闻缓存写入", ncache.put, cache_dir, t["keys"][a.id],
                 ncache.payload(model, EXTRACT_VERSION, t["team"], t["opp"], j.inp.kickoff, a, by_id[a.id], sec, len(arts)))
        return item, by_id, dropped, sec, "read"

    if chunks:
        with ThreadPoolExecutor(pool.qsize()) as ex:
            for (t, arts), by_id, dropped, sec, state in ex.map(run, chunks):
                t["raw"].update(by_id)
                t["dropped"] += dropped
                t["sec"] += sec
                t["n"][state] += len(arts)
                stats["llm_calls"] += int(state in ("read", "failed"))
    for t in tasks:
        j, side, team, rel, names, n = t["job"], t["side"], t["team"], t["rel"], t["names"], t["n"]
        raw_all = [e for a in rel for e in t["raw"].get(a.id, [])]
        ok, rejected = validate_events(raw_all, rel, names)
        j.inp.news[team] = events_to_signals(ok, rel, team, side, nc.rotation_max, nc.review_certainty,
                                             clear_min_certainty=clear_min)
        j.inp.news[team]["events"] = ok
        unread = n["skipped"] + n["failed"]
        j.inp.news[team].update(unread=unread, cached=n["cache"], read=n["read"])
        for k in ("skipped", "failed", "read"):
            stats[k] += n[k]
        stats["cached"] += n["cache"]
        log.info("%s：相关 %d 篇（缓存 %d 篇、新读 %d 篇、没读成 %d 篇）→ %d 条事件通过校验，%d 条被拒（读取共 %.0f 秒）",
                 team, len(rel), n["cache"], n["read"], unread, len(ok), len(rejected) + t["dropped"], t["sec"])
    if stats["skipped"] or (stats["failed"] and not stats["llm_unavailable"]):
        STATUS.add("warn", "新闻", f"{stats['skipped'] + stats['failed']} 篇没读成：时间预算（{budget:.0f} 秒）用完跳过 {stats['skipped']} 篇、"
                   f"读取失败 {stats['failed']} 篇；涉及的比赛在明细里有标注")
    log.info("新闻读完：%d 支球队、相关 %d 篇（缓存 %d、新读 %d、跳过 %d、失败 %d；大模型调用 %d 次），用时 %.0f 秒", stats["teams"],
             stats["articles"], stats["cached"], stats["read"], stats["skipped"], stats["failed"], stats["llm_calls"],
             time.monotonic() - t_start)
    # 同一场里把对手球员记到本队名下的，去掉（名单 / DFB 停赛 / LigaInsider 说他是对手的人）
    for j in jobs:
        for x, y in ((j.inp.home, j.inp.away), (j.inp.away, j.inp.home)):
            sig = j.inp.news.get(x)
            if not sig:
                continue
            own = [p.name for p in j.inp.squads.get(x, [])] + [a.player for a in j.inp.absences.get(x, [])]
            opp = [p.name for p in j.inp.squads.get(y, [])] + [a.player for a in j.inp.absences.get(y, [])]
            sig["absences"], dropped = drop_opponent_players(sig["absences"], own, opp)
            for name in dropped:
                log.warning("%s：新闻把对手球员 %s 记成了本队缺阵，已去掉", x, name)
                j.inp.flags.append(f"新闻把对手球员 {name} 记到了 {x} 名下，已去掉")
    return stats


def inputs_tag(j: Job, news_state: str) -> str:
    """纸面 / 模拟 CSV 的 inputs 列（F18）：这场比赛当时的输入状态。book= 由逐个结果的报价来源另外补上。
    odds=<参考来源或 none>;li=<ok|fail|na|off>;news=<ok|partial|fail|off>"""
    odds = (j.inp.odds or {}).get("book_1x2") or "none"
    news = news_state
    if news == "ok" and any(int((j.inp.news.get(t) or {}).get("unread", 0) or 0) > 0 for t in (j.inp.home, j.inp.away)):
        news = "partial"
    return f"odds={odds};li={j.li};news={news}"


def euro_fixtures(cfg, args, data_dir: Path) -> pd.DataFrame:
    """欧战赛程（F12、O4 第 5 项）：OpenLigaDB 的欧冠 / 欧联 / 欧协联，踢完的也在，缓存 adjustments.rest.euro_cache_hours 小时。
    OpenLigaDB 一个都没取到时，才退回 The Odds API /events（不耗额度，但只有没踢的比赛；--no-odds 或没有 key 时也不退）。"""
    rc = cfg.adjustments.rest
    codes = list(getattr(rc, "euro_shortcuts", None) or oldb.EURO_SHORTCUTS)
    hours = float(getattr(rc, "euro_cache_hours", 6.0) or 0.0)
    euro = safe("欧战赛程（OpenLigaDB）", oldb.cached_european_fixtures, cfg.season, data_dir / "cache", hours, codes, default=None)
    if euro is not None and not euro.empty:
        failed = euro.attrs.get("failed") or []
        log.info("欧战赛程（OpenLigaDB，%s）：%d 场%s", "缓存" if euro.attrs.get("source") == "cache" else "刚取的", len(euro),
                 f"；没取到 {failed}" if failed else "")
        if failed:
            STATUS.add("warn", "欧战赛程", f"OpenLigaDB 的 {'、'.join(failed)} 没取到（赛季代码变了的话改 adjustments.rest.euro_shortcuts）")
        return euro
    if not args.no_odds and cfg.odds_api.enabled and os.getenv("ODDS_API_KEY"):
        from blpoly.data.odds_api import european_fixtures as odds_euro

        STATUS.add("warn", "欧战赛程", "OpenLigaDB 没取到，退回 The Odds API /events（只有没踢的比赛，刚踢完欧战的休息天数会缺）")
        return safe("欧战赛程（The Odds API /events，不耗额度）", odds_euro, default=pd.DataFrame())
    STATUS.add("warn", "欧战赛程", "OpenLigaDB 没取到：这次没有欧战之后的休息天数修正")
    return pd.DataFrame()


def shadow_variants(cfg) -> list[str]:
    """O1：配置 paper.shadow_variants 里认得的变体（base / ref）；不认得的（比如 O5 的 alt:…，还没实现）记一条警告后跳过。"""
    from blpoly import paper

    raw = getattr(getattr(cfg, "paper", None), "shadow_variants", None) or []
    raw = [raw] if isinstance(raw, str) else list(raw)
    bad = [v for v in raw if v not in paper.SHADOW_VARIANTS]
    if bad:
        STATUS.add("warn", "影子账本", f"不认得的变体 {bad}（目前只有 {list(paper.SHADOW_VARIANTS)}），已跳过")
    return [v for v in dict.fromkeys(raw) if v in paper.SHADOW_VARIANTS]


def pm_payouts_for(books: list, now: pd.Timestamp) -> dict | None:
    """F2：要结算 / 要核对的 token（open 且已过开球的，加上最近 3 天已结算、还没记 Polymarket 结果的）去 Polymarket 查结算结果。
    失败时返回 None（照常按 OpenLigaDB 结算）。"""
    from blpoly.polymarket.gamma import GammaClient
    from blpoly.settle import tokens_to_check

    toks = []
    for _, book, p_ in books:
        if p_.exists():
            toks += tokens_to_check(safe(f"读取 {p_.name}", book.load, p_, default=None), now)
    toks = list(dict.fromkeys(toks))
    if not toks:
        return None
    got = safe("Polymarket 结算结果", GammaClient().resolved_payouts, toks, default=None)
    if got is not None:
        log.info("Polymarket 结算结果：查 %d 个结果代币，%d 个已结算", len(toks), len(got))
    return got


def report_settlement(label: str, n, pm_fallback: bool) -> None:
    """结算之后：日志、和 Polymarket 不一致的告警、按 Polymarket 结算的提示（F2）。n 是 settle() 的返回值（SettleCount）。"""
    if n:
        src = getattr(n, "by_src", {}) or {}
        extra = "，".join(f"{k} {v} 注" for k, v in src.items() if k != "oldb")
        log.info("%s：结算 %d 注%s", label, n, f"（其中 {extra}）" if extra else "")
        if extra:
            STATUS.add("info", "结算", f"{label}有 {sum(v for k, v in src.items() if k != 'oldb')} 注按 Polymarket 的结算结果结算"
                       f"（{extra}；比赛延期 / 取消 / 腰斩时 OpenLigaDB 没有赛果）")
    for r in getattr(n, "mismatches", []) or []:
        log.warning("%s：%s vs %s %s 按 OpenLigaDB 比分记为 %g，Polymarket 的兑付是 %g，请人工核对", label, r.get("home_label"),
                    r.get("away_label"), r.get("market"), float(r.get("win")), float(r.get("pm_payout")))
    mm = getattr(n, "mismatches", []) or []
    if mm:
        STATUS.add("warn", "结算核对", f"{label} {len(mm)} 注和 Polymarket 的结算不一致（按 OpenLigaDB 比分记账）：" + "；".join(
            f"{r.get('home_label')} vs {r.get('away_label')} {r.get('market')}" for r in mm[:3]))
    wait = getattr(n, "pm_waiting", []) or []
    if wait and not pm_fallback:
        STATUS.add("info", "结算", f"{label} {len(wait)} 注 Polymarket 已结算、OpenLigaDB 还没有赛果；"
                   "settle.pm_fallback 关着，先保持未结算")


def _section(title: str, fn, *a, **k) -> list[str]:
    """报告里的一段：生成失败时只写一行说明，不连累整份报告（F18）。"""
    try:
        return list(fn(*a, **k) or [])
    except Exception as e:  # noqa: BLE001
        log.warning("报告「%s」这一段生成失败：%s", title, e)
        STATUS.add("error", f"报告「{title}」", f"{type(e).__name__}：{redact(str(e))[:120]}")
        return ["", f"## {title}", "", "（这一段生成失败，见日志）"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--leagues", nargs="+")
    ap.add_argument("--bankroll", type=float)
    ap.add_argument("--no-news", action="store_true")
    ap.add_argument("--no-polymarket", action="store_true")
    ap.add_argument("--backfill-cards", type=int, default=8, help="本次最多补抓多少场比赛的牌面事件（需 API-Football 当季权限）")
    ap.add_argument("--kickoff-within", type=float, default=None, help="只算多少小时内开球的比赛（例如开球前 1 小时跑时用 2）")
    ap.add_argument("--no-odds", action="store_true",
                    help="完全不请求 The Odds API（包括 OpenLigaDB 取不到欧战赛程时的 /events 备援）；参考赔率只用备援（market_prior.fallback_fixtures_csv）")
    ap.add_argument("--news-budget", type=float, default=None,
                    help="读新闻的总时限（秒），从抓各队 feed 开始算；不给就用配置 llm.budget_sec（默认 1000）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    install_redaction()  # 日志、未捕获异常里的 key 一律换成 ***
    STATUS.reset()
    cfg = load_config(args.config)
    now = pd.Timestamp.now(tz="UTC")
    tag = now.tz_convert("Asia/Shanghai").strftime("%Y%m%d_%H%M")
    done: dict = {}
    try:
        _run(args, cfg, now, tag, done)
    except Exception as e:
        # 完整报告没写出来时，至少留一份只有运行状态和异常类型的最小报告（F18）；然后照常以非 0 退出
        if not done.get("report"):
            STATUS.add("error", "运行中断", f"{type(e).__name__}：{redact(str(e))[:150]}")
            path = safe("最小报告", write_minimal_report, cfg.report_dir, tag, STATUS.lines(), type(e).__name__)
            if path:
                log.error("运行中断（%s），已写最小报告：%s", type(e).__name__, path)
        raise


def _run(args, cfg, now: pd.Timestamp, tag: str, done: dict) -> None:
    leagues = args.leagues or cfg.leagues
    bankroll = args.bankroll or cfg.bankroll_usd
    data_dir = Path(cfg.data_dir)

    hist = load_history(("D1", "D2"), cfg.history_seasons, data_dir / "raw")
    hist = add_xg(hist, use_understat=cfg.model.use_understat, shots_proxy=cfg.model.shots_proxy, coefs=cfg.model.shots_proxy_coefs,
                  seasons=cfg.history_seasons, cache_dir=data_dir / "cache/understat")
    log.info("历史比赛 %d 场；含 xG（或射门代理）的 %d 场", len(hist), int(hist["hxg"].notna().sum()))
    ctx = {"hist": hist, "now": now}
    if getattr(cfg.model, "kind", "dc") == "glm":
        first = int(getattr(cfg.model, "glm_first_season", 2005))
        hl = safe("长历史（特征模型用）", load_history, ("D1", "D2"), list(range(first, cfg.season + 1)), data_dir / "raw")
        if hl is not None:
            hl = add_xg(hl, use_understat=False, shots_proxy=cfg.model.shots_proxy, coefs=cfg.model.shots_proxy_coefs)
            for c in ("hs", "as_", "hst", "ast", "hc", "ac"):
                if c not in hl.columns:
                    hl[c] = float("nan")
            ctx["hist_long"] = hl
            log.info("长历史 %d 场（%d 赛季起）", len(hl), first)

    if cfg.api_football.enabled:
        from blpoly.data.api_football import APIFootball

        api = safe("API-Football 初始化", APIFootball, cache_dir=data_dir / "cache/api_football", daily_budget=cfg.api_football.daily_budget)
        err = safe("API-Football 账号检查", api.account_error) if api is not None else None
        if err:
            log.warning("API-Football 不可用（%s）：跳过它的全部接口", err)
            STATUS.add("info", "API-Football", f"不可用（{str(err)[:80]}），跳过它的全部接口")
            api = None
        ctx["api"] = api
        if api is not None:
            ctx["api_season"] = bool(safe("API-Football 当季权限检查", api.season_available, leagues[0], cfg.season, default=False))
            if not ctx["api_season"]:
                log.warning("API-Football 免费档取不到 %s 赛季：跳过它的伤停/赛程/牌面接口（停赛用 DFB 官网，伤病靠新闻），只取球员名单", cfg.season)
    from blpoly.data.dfb import dfb_suspensions

    ctx["dfb"] = safe("DFB 停赛页", dfb_suspensions)
    ctx["euro"] = euro_fixtures(cfg, args, data_dir)   # F12：欧战赛程（算休息天数）改用 OpenLigaDB
    if args.no_odds:
        log.info("--no-odds：本次不请求 The Odds API")
        STATUS.add("info", "The Odds API", "按 --no-odds 跳过")
    elif cfg.odds_api.enabled and os.getenv("ODDS_API_KEY"):
        from blpoly.data.odds_api import OddsAPI

        if cfg.market_prior.enabled:
            ctx["odds_api"] = safe("The Odds API 初始化", OddsAPI)

    jobs, books = [], {}
    for lg in leagues:
        j, b = prepare_league(lg, cfg, args, ctx)
        jobs += j
        books.update(b)
    jobs.sort(key=lambda j: (j.league, j.inp.kickoff))
    from blpoly import paper

    ppath = data_dir / "paper/experimental.csv"
    shpath = data_dir / "paper" / paper.SHADOW_FILE           # O1：影子账本
    variants = shadow_variants(cfg)
    if not args.no_polymarket and jobs and (ppath.exists() or shpath.exists()):
        # 读新闻之前先把已有记录的最新报价落盘（F9）：后面即使被 timeout 杀掉，收盘报价也已经更新
        from blpoly.pipeline import _quote

        quotes = {t.token_id: (bid, ask) for j in jobs if j.game is not None for t in j.game.tokens
                  for ask, bid, _ in [_quote(t, books)]}
        for label, p_ in (("纸面记录", ppath), ("影子账本", shpath)):
            if not p_.exists():
                continue
            n_q = safe(f"{label}（读新闻前更新报价）", paper.refresh_quotes, quotes, now, p_, default=0)
            if n_q:
                log.info("%s：读新闻前更新了 %d 注的报价", label, n_q)
    want_glm = getattr(cfg.model, "kind", "dc") == "glm"
    fell_back = [j for j in jobs if want_glm and j.inp.model_kind != "glm"]
    if fell_back:  # F11：特征模型出错时以前会悄悄退回 DC
        STATUS.add("error", "特征模型", f"特征模型失败，{len(fell_back)} 场退回 DC："
                   + "、".join(f"{j.inp.label(j.inp.home)} vs {j.inp.label(j.inp.away)}" for j in fell_back[:6])
                   + "（这些比赛照常出报价，但不新记纸面、不下模拟单）")
    no_ref = [j for j in jobs if not j.inp.odds]
    if no_ref:
        STATUS.add("warn", "参考赔率", f"{len(no_ref)} 场没有参考赔率（⚠ 标记在这些场次不可用，记录里归入「没有参考赔率」）")
    fb = [j for j in jobs if (j.inp.odds or {}).get("book_1x2") == "fdcouk_avg"]
    if fb:
        STATUS.add("info", "参考赔率", f"{len(fb)} 场用 football-data.co.uk 市场平均赔率作参考（The Odds API 没取到）")

    news_on = bool(cfg.adjustments.news.enabled and not args.no_news)
    news_state = "off" if not news_on else "ok"
    if news_on and jobs:
        from blpoly.news.sources import DEFAULT_FEEDS, fetch_feed

        pool = []
        for src, url in DEFAULT_FEEDS.items():
            pool += safe(f"RSS {src}", fetch_feed, url, src, default=[]) or []
        log.info("RSS 新闻 %d 篇", len(pool))
        try:  # 读新闻整体失败也要出报告（F9）
            st = read_news(jobs, pool, cfg, now, budget_sec=args.news_budget)
            if st.get("llm_unavailable"):
                news_state = "fail"
        except Exception as e:  # noqa: BLE001
            log.error("新闻整体读取失败：%s", e)
            STATUS.add("error", "新闻", f"新闻整体读取失败（{type(e).__name__}：{redact(str(e))[:100]}），本次定价没有新闻修正")
            news_state = "fail"

    # F3：读完新闻后重取订单簿，只取本次要定价的比赛。第一次的报价旧于 polymarket.requote_after_sec（默认 60 秒）才需要重取；
    # 需要重取而失败时沿用旧报价，这次扫描不新记纸面、不下模拟单（只更新报价和结算）
    quote_time, stale_quotes = now, False
    if not args.no_polymarket and "book_t0" in ctx:
        age = time.monotonic() - ctx["book_t0"]
        toks = [t.token_id for j in jobs if j.game is not None for t in j.game.tokens]
        if toks and age > float(getattr(cfg.polymarket, "requote_after_sec", 60) or 0):
            from blpoly.polymarket.clob import ClobPublic

            fresh = safe("订单簿（读完新闻后重取）", ClobPublic().books, toks, default=None)
            if fresh:
                report_book_failures(fresh, len(toks), "订单簿（读完新闻后重取）")
                books.update(fresh)
                quote_time = pd.Timestamp.now(tz="UTC")
                log.info("读完新闻后重取订单簿：%d 个（第一次取到现在 %.0f 秒）", len(fresh), age)
            else:
                stale_quotes = True
                STATUS.add("warn", "订单簿", f"读完新闻后重取失败，报价是读新闻前的（{age:.0f} 秒前）；本次不新记纸面、不下模拟单，只更新报价和结算")
        else:
            quote_time = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=age)  # 第一次取到的报价还新：按取到的时间记

    pricings, cands_all, recs_all = [], [], []
    for j in jobs:  # 逐场隔离（F18）：一场出错记一条错误，继续下一场
        who = f"{j.inp.label(j.inp.home)} vs {j.inp.label(j.inp.away)}"
        try:
            p = price_match(j.inp, j.model, cfg, hist)
        except Exception as e:  # noqa: BLE001
            log.error("%s 定价失败：%s", who, e)
            STATUS.add("error", f"定价 {who}", f"{type(e).__name__}：{redact(str(e))[:120]}（这场不出报价）")
            continue
        pricings.append(p)
        if j.game is None:
            continue
        try:
            cands = evaluate_tokens(p, j.game.tokens, books, cfg)
            base = inputs_tag(j, news_state)
            cands["inputs"] = [f"{base};book={'book' if (b := books.get(t)) is not None and (b.asks or b.bids) else 'gamma'}"
                               for t in cands["token_id"]]
            cands["no_new"] = bool(want_glm and j.inp.model_kind != "glm")   # F11：退回 DC 的比赛不新记、不下单
            cands_all.append(cands)
            sized = size_match(p, cands, cfg, bankroll)
            if not sized.empty:
                recs_all.append(sized)
        except Exception as e:  # noqa: BLE001
            log.error("%s 比价失败：%s", who, e)
            STATUS.add("error", f"比价 {who}", f"{type(e).__name__}：{redact(str(e))[:120]}（这场不出报价）")

    cands = pd.concat(cands_all, ignore_index=True) if cands_all else pd.DataFrame()
    recs = finalize_day(pd.concat(recs_all, ignore_index=True), cfg, bankroll) if recs_all else pd.DataFrame()
    # 试验性清单的纸面记录（只记账不下单）：先结算已结束的比赛，再记下本次新进入开球前约 24 小时窗口的单
    from blpoly import sim

    spath = data_dir / "paper/sim_trades.csv"
    scfg_raw = getattr(cfg, "sim", None)
    sim_on = bool(getattr(scfg_raw, "enabled", False))
    scfg = sim.from_cfg(scfg_raw)
    if ppath.exists() or (sim_on and spath.exists()) or shpath.exists():
        res = safe("赛果（OpenLigaDB）", lambda: pd.concat(
            [oldb.to_frame(oldb.get_matchdata(lg, cfg.season), lg) for lg in leagues], ignore_index=True), default=None)
        books_ = [("纸面记录", paper, ppath)] + ([("模拟账户", sim, spath)] if sim_on else []) + [("影子账本", paper, shpath)]
        pm_pay = None if args.no_polymarket else pm_payouts_for(books_, now)
        pm_fb = bool(getattr(getattr(cfg, "settle", None), "pm_fallback", False))
        for label, book, p_ in books_:
            if not p_.exists() or (res is None and not pm_pay):
                continue
            extra_args = (scfg,) if book is sim else ()
            n = safe(f"{label}结算", book.settle, p_, res, *extra_args, now, pm_pay, pm_fb, default=0)
            report_settlement(label, n, pm_fb)
    from blpoly.settle import stale_open

    n_stale = [len(stale_open(safe(f"读取 {p_.name}", book.load, p_, default=pd.DataFrame()), now)) if p_.exists() else 0
               for book, p_ in ((paper, ppath), (sim, spath))]
    if any(n_stale):  # F13：开球已过 36 小时还没结算
        STATUS.add("warn", "结算", f"开球已过 36 小时还没结算：纸面 {n_stale[0]} 注、模拟 {n_stale[1]} 注（可能延期 / 取消 / 腰斩，见报告「超时未结算」）")
    q_band = (getattr(cfg.edge, "q_min", 0.0), getattr(cfg.edge, "q_max", 1.0))
    # 距开球小时数和 recorded_at / placed_at 用报价时间；scan_time 是扫描开始时间（和 news_moves.csv 一致）
    n_rec = safe("纸面记录", paper.record, cands, quote_time, ppath, q_band=q_band, scan_time=now, allow_new=not stale_quotes,
                 default=0)
    for v in variants:  # O1：影子账本，同一条规则只换概率来源；不产生任何建议
        n_sh = safe(f"影子账本 {v}", paper.record, cands, quote_time, shpath, q_band=q_band, scan_time=now,
                    allow_new=not stale_quotes, q_col=paper.SHADOW_VARIANTS[v], variant=v, default=0)
        if n_sh:
            log.info("影子账本 %s：新记 %d 注", v, n_sh)
    mpath = data_dir / "paper/news_moves_v2.csv"   # F22：新文件；旧的 news_moves.csv 只读，汇总时两个都读
    safe("新闻修正记录", paper.record_news_moves, pricings, cands, now, mpath, default=0)
    if n_rec:
        log.info("纸面记录：新记 %d 注（%s）", n_rec, ppath)
    extra = _section("试验性清单的纸面记录", paper.summary_lines, ppath)
    if sim_on:
        new_sim = [] if stale_quotes else safe("模拟账户下单", sim.trade, cands, quote_time, spath, scfg, scan_time=now, default=[])
        if new_sim:
            log.info("模拟账户：新下 %d 注，共 %.0f %s", len(new_sim), sum(r["stake_cny"] for r in new_sim), scfg.currency)
        extra += _section("模拟账户", sim.summary_lines, spath, scfg, new_sim)
    extra += _section("新闻有没有领先市场", paper.news_moves_summary, mpath)
    if variants or shpath.exists():
        extra += _section("影子账本", paper.shadow_summary_lines, shpath)
    path = write_report(pricings, cands, recs, cfg.report_dir, tag, cfg.edge.min_ev, cfg.edge.w_model,
                        extra=extra, q_band=q_band, status_lines=STATUS.lines(), z_note=want_glm,
                        show_totals=bool(getattr(getattr(cfg, "experimental", None), "show_totals", False)),
                        show_best=bool(getattr(getattr(cfg, "experimental", None), "best_per_category", False)))
    done["report"] = path
    log.info("报告已生成：%s（建议 %d 注，均未下单）", path, len(recs))


if __name__ == "__main__":
    main()
