"""engpoly doctor（T0）：在用户电脑上用真实数据逐项自检，输出“通过 / 警告 / 失败”。

不调用 API-Football、The Odds API 的计费接口（API-Football 只读本地缓存，赔率只读数据库里已有的快照）。
原始样本去掉 key、截断后存到 data/doctor/<时间>/，出问题时把这个目录发回来，用于补离线回归测试。
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from engpoly.data import fpl as fpl_api
from engpoly.data import polymarket as pm_api
from engpoly.data.football_data_uk import download_season, parse_csv
from engpoly.data.odds_api import latest_market_probs
from engpoly.utils.teams import resolver_from_settings

log = logging.getLogger(__name__)

PASS, WARN, FAIL = "通过", "警告", "失败"
CORE_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
EXTRA_COLS = ["Referee", "HxG", "AxG", "HY", "AY", "HR", "AR"]
# 收盘基准：Pinnacle 或 Betfair 交易所有一组齐全即可（2026/27 起文件里没有 Pinnacle）
CLOSE_SETS = [["PSCH", "PSCD", "PSCA", "PC>2.5", "PC<2.5"], ["BFECH", "BFECD", "BFECA", "BFEC>2.5", "BFEC<2.5"]]
SECRET_ENV = ["ODDS_API_KEY", "FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY", "GUARDIAN_API_KEY", "LLM_API_KEY",
              "POLYMARKET_PRIVATE_KEY", "POLYMARKET_WALLET_ADDRESS"]


class Doctor:
    def __init__(self, ctx, out_dir: Path):
        self.ctx = ctx
        self.out_dir = out_dir
        self.rows: list[dict] = []
        self.secrets = [v for v in (ctx.cfg.env(k) for k in SECRET_ENV) if v]
        out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, item: str, status: str, msg: str = "") -> None:
        self.rows.append({"项目": item, "结果": status, "说明": msg})

    def run(self, item: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            self.add(item, FAIL, f"{type(exc).__name__}: {self.redact(str(exc))[:300]}")
            return None

    def redact(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "***")
        return text

    def save(self, name: str, obj: Any, limit: int = 200_000) -> None:
        text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str, indent=1)
        (self.out_dir / name).write_text(self.redact(text)[:limit], encoding="utf-8")


def run_doctor(ctx, leagues: list[str] | None = None) -> tuple[list[dict], Path]:
    out_dir = ctx.cfg.data_dir / "doctor" / datetime.now().strftime("%Y%m%d_%H%M%S")
    d = Doctor(ctx, out_dir)
    from engpoly.runner import check_keys

    keys = d.run("key 检查", lambda: check_keys(ctx, free_only=True)) or []
    for k in keys:
        st = {"可用": PASS, "未填写": WARN}.get(k.get("状态"), FAIL)
        d.add(f"key：{k.get('服务', '')}", st, d.redact(str(k.get("说明", "")))[:200])
    team_sets: dict[str, dict[str, set[str]]] = {}
    for lg in ctx.leagues(leagues):
        team_sets[lg] = _league_checks(d, lg)
    _fpl_names(d, ctx)
    if ctx.cfg.get("availability.use_api_football_injuries", False):
        _api_football_cache_names(d, ctx)
    _cross_source(d, team_sets)
    _lineup_match_rate(d, ctx)
    _sdk(d, ctx)
    d.save("checks.json", d.rows)
    return d.rows, out_dir


# ---------------------------------------------------------------- 各联赛
def _league_checks(d: Doctor, lg: str) -> dict[str, set[str]]:
    ctx = d.ctx
    lc = ctx.league_cfg(lg)
    sets: dict[str, set[str]] = {}
    cur = ctx.cfg.get("current_season")

    # 1. football-data.co.uk 当季文件
    def fd_uk() -> None:
        res = resolver_from_settings(ctx.cfg)
        path = download_season(lc["fd_code"], cur, ctx.cfg.data_dir, current=True)
        raw = path.read_bytes()
        lines = raw.decode("latin-1").splitlines()
        d.save(f"{lg}_football_data_uk_head.csv", "\n".join(lines[:30]))
        header = [c.strip().lstrip("\ufeff").lstrip("\u00ef\u00bb\u00bf") for c in lines[0].split(",")] if lines else []
        miss_core = [c for c in CORE_COLS if c not in header]
        miss_extra = [c for c in EXTRA_COLS if c not in header]
        if not any(all(c in header for c in cs) for cs in CLOSE_SETS):
            miss_extra.append("收盘赔率（Pinnacle 或 Betfair 交易所）")
        df = parse_csv(raw, lc["fd_code"], cur, res)
        if miss_core:
            d.add(f"{lg} football-data.co.uk 当季列", FAIL, f"缺核心列：{miss_core}")
        elif miss_extra:
            d.add(f"{lg} football-data.co.uk 当季列", WARN, f"{len(df)} 场；缺：{miss_extra}")
        else:
            src = "Pinnacle" if all(c in header for c in CLOSE_SETS[0]) else "Betfair 交易所"
            d.add(f"{lg} football-data.co.uk 当季列", PASS, f"{len(df)} 场，xG、裁判齐全，收盘基准用 {src}")
        sets["football-data.co.uk"] = set(df["home"]) | set(df["away"])
        if res.unmatched:
            d.add(f"{lg} football-data.co.uk 队名", FAIL, f"解析不了：{sorted(res.unmatched)}")
    d.run(f"{lg} football-data.co.uk", fd_uk)

    # 2. Polymarket 市场
    games: list[pm_api.PolyGame] = []

    def poly() -> None:
        res = resolver_from_settings(ctx.cfg)
        events = pm_api.list_events(int(lc["polymarket_tag_id"]))
        d.save(f"{lg}_polymarket_events_sample.json", events[:4])
        gs = pm_api.group_games(events, lc["polymarket_sport"], res)
        now = pd.Timestamp.now(tz="UTC")
        for g in gs:
            pm_api.assign_selections(g, res)
            if g.kickoff_utc is not None and now - pd.Timedelta(hours=2) <= g.kickoff_utc <= now + pd.Timedelta(days=7):
                games.append(g)
        sets["Polymarket"] = {t for g in games for t in (g.home, g.away) if t}
        if not games:
            d.add(f"{lg} Polymarket 比赛", WARN, f"事件 {len(events)} 个，但未来 7 天没有可解析的比赛")
            return
        fam = Counter()
        unmapped, unsupported = [], Counter()
        v2 = 0
        for g in games:
            for m in g.markets:
                v2 += m.version == "v2"
                if m.market_type not in pm_api.SUPPORTED_TYPES:
                    unsupported[m.market_type or "（空）"] += 1
                    continue
                if any(o.selection is None for o in m.outcomes):
                    unmapped.append(f"[{m.market_type}] {m.question} / {m.group_item_title} / {[o.label for o in m.outcomes]}")
                for o in m.outcomes:
                    if o.selection is not None:
                        fam[o.selection.family] += 1
        d.add(f"{lg} Polymarket 比赛", PASS, f"未来 7 天 {len(games)} 场；可交易代币按盘口：{dict(fam)}；V2 市场 {v2} 个")
        if unmapped:
            d.add(f"{lg} Polymarket 未映射盘口", WARN, f"{len(unmapped)} 个，例如：{unmapped[:5]}")
            d.save(f"{lg}_unmapped_markets.json", unmapped)
        if unsupported:
            d.add(f"{lg} Polymarket 其他盘口类型", PASS, f"不交易的类型：{dict(unsupported)}")
        if res.unmatched:
            d.add(f"{lg} Polymarket 队名", FAIL, f"解析不了：{sorted(res.unmatched)}")
    d.run(f"{lg} Polymarket 市场", poly)

    tokens = [o.token_id for g in games for m in g.markets for o in m.outcomes if o.selection is not None]

    # 3. 订单簿（V1 / V2）
    def books() -> None:
        sample = tokens[:60]
        bk = pm_api.fetch_books(sample)
        missing = [t for t in sample if t not in bk]
        one = next(iter(bk.values()), None)
        if one is not None:
            d.save(f"{lg}_book_sample.json", {"token_id": one.token_id, "bids": one.bids[:5], "asks": one.asks[:5],
                                              "tick": one.tick_size, "min_size": one.min_order_size})
        d.add(f"{lg} 订单簿", PASS if not missing else WARN, f"取到 {len(bk)}/{len(sample)} 个代币"
              + (f"；取不到的例如 {missing[:3]}" if missing else ""))
    if tokens:
        d.run(f"{lg} 订单簿", books)

    # 4. 开球时间与赛程
    def fixtures() -> None:
        from engpoly.runner import upcoming_fixtures

        fx = upcoming_fixtures(ctx, lg, 7 * 24)
        sets["赛程"] = set(fx["home"]) | set(fx["away"]) if not fx.empty else set()
        if fx.empty:
            d.add(f"{lg} 赛程", FAIL if lg == "ELC" else WARN,
                  "取不到赛程（英冠只能用 football-data.org，没有赛程时不会下单）")
            return
        stat, diffs = Counter(), []
        for g in games:
            same = fx[(fx["home"] == g.home) & (fx["away"] == g.away)]
            rev = fx[(fx["home"] == g.away) & (fx["away"] == g.home)]
            if len(same):
                stat["matched"] += 1
                if g.kickoff_utc is not None:
                    diffs.append(abs((same["kickoff_utc"].iloc[0] - g.kickoff_utc).total_seconds()) / 60)
            elif len(rev):
                stat["reversed"] += 1
            else:
                stat["missing"] += 1
            stat[f"source={g.kickoff_source}"] += 1
        big = sum(1 for x in diffs if x > 15)
        ok = stat["reversed"] == 0 and stat["missing"] == 0 and big == 0
        d.add(f"{lg} 开球时间与主客方向", PASS if ok else WARN,
              f"{dict(stat)}；Polymarket 与赛程开球时间相差 > 15 分钟的 {big} 场")
    d.run(f"{lg} 赛程", fixtures)

    # 5. 价格历史
    def history() -> None:
        tok = tokens[0]
        now = pd.Timestamp.now(tz="UTC")
        h = pm_api.price_history(tok, start_ts=int((now - pd.Timedelta(days=2)).timestamp()),
                                 end_ts=int(now.timestamp()), bucket_seconds=300)
        d.save(f"{lg}_price_history_sample.json", h.head(20).astype(str).to_dict("records"))
        d.add(f"{lg} 价格历史", PASS if len(h) else WARN, f"{len(h)} 个点，字段 {list(h.columns)}")
    if tokens:
        d.run(f"{lg} 价格历史", history)

    # 6. 结算价
    def settlement() -> None:
        closed = pm_api.list_closed_events_recent(int(lc["polymarket_tag_id"]),
                                                  pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10), max_pages=2)
        res = resolver_from_settings(ctx.cfg)
        done = [g for g in pm_api.group_games(closed, lc["polymarket_sport"], res, include_closed=True) if g.markets]
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)   # 刚结束的比赛可能还没结算
        done = [g for g in done if g.kickoff_utc is not None and g.kickoff_utc < cutoff]
        for g in done[:5]:
            m = g.markets[0]
            pays = [pm_api.token_payout(m.market_id, o.token_id) for o in m.outcomes]
            if all(p is not None for p in pays):
                d.add(f"{lg} 结算价", PASS, f"{g.title} / {m.question}：{pays}")
                # 已结束比赛能否取到开球前的价格历史：取不到的话收盘价、CLV 都是空的，纸面挂单也无法判定成交
                ko = g.kickoff_utc
                if ko is not None:
                    try:
                        h = pm_api.price_history(m.outcomes[0].token_id, start_ts=int((ko - pd.Timedelta(days=1)).timestamp()),
                                                 end_ts=int((ko + pd.Timedelta(minutes=10)).timestamp()), bucket_seconds=300)
                        pre = h[h["time"] <= ko]
                        d.add(f"{lg} 已结束比赛的价格历史", PASS if len(pre) else FAIL,
                              f"开球前 {len(pre)} 个点" if len(pre) else "取不到开球前的价格：CLV 和纸面成交判定都会失效")
                    except Exception as exc:
                        d.add(f"{lg} 已结束比赛的价格历史", FAIL, f"{type(exc).__name__}: {d.redact(str(exc))[:200]}")
                return
        d.add(f"{lg} 结算价", WARN, f"最近 {len(done)} 场已结束比赛里没读到结算价（可能尚未结算）")
    d.run(f"{lg} 结算价", settlement)

    # 7. 赔率快照能否对上
    def odds() -> None:
        snap = ctx.db.query("SELECT DISTINCT home, away FROM odds_snapshots WHERE league=?", (lg,))
        if snap.empty:
            d.add(f"{lg} 赔率快照", WARN, "数据库里还没有赔率快照（先运行 engpoly odds）")
            return
        bad = sorted({t for t in set(snap["home"]) | set(snap["away"]) if not ctx.resolver.is_canonical(t)})
        sets["The Odds API"] = set(snap["home"]) | set(snap["away"])
        hit = sum(1 for g in games if latest_market_probs(ctx.db, g.home, g.away, 48.0) is not None)
        msg = f"未来 7 天 {len(games)} 场 Polymarket 比赛里，48 小时内有赔率快照的 {hit} 场"
        if bad:
            d.add(f"{lg} 赔率队名", FAIL, f"解析不了：{bad}")
        d.add(f"{lg} 赔率快照", PASS if hit else WARN, msg)
    d.run(f"{lg} 赔率快照", odds)

    # 8. 首发来源（ESPN）：今天到 7 天后的赛程能否取到、队名能否识别
    def espn_check() -> None:
        from engpoly.data import espn

        code = lc.get("espn_league")
        if not code:
            return
        res = resolver_from_settings(ctx.cfg)
        n = 0
        for k in range(8):
            day = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=k)).strftime("%Y%m%d")
            n += len(espn.fixtures(code, day, res))
        if res.unmatched:
            d.add(f"{lg} ESPN 队名", FAIL, f"解析不了：{sorted(res.unmatched)}")
        d.add(f"{lg} 首发来源（ESPN）", PASS if n else WARN, f"未来 7 天 {n} 场比赛；首发约开球前 60 分钟公布")
    d.run(f"{lg} 首发来源（ESPN）", espn_check)

    # 9. 新闻来源
    def news() -> None:
        from engpoly.data.news import collect_team_news

        if not games:
            return
        team = games[0].home
        arts = collect_team_news(team, ctx.resolver, ctx.cfg.get("news", {}), ctx.cfg.env("GUARDIAN_API_KEY"), {})
        by = Counter(a.source for a in arts)
        d.save(f"{lg}_news_sample.json", [{"source": a.source, "title": a.title,
                                           "published": str(a.published_utc)} for a in arts[:15]])
        d.add(f"{lg} 新闻（{team}）", PASS if arts else WARN, f"{len(arts)} 篇：{dict(by)}")
    d.run(f"{lg} 新闻", news)
    return sets


# ---------------------------------------------------------------- 跨源
def _fpl_names(d: Doctor, ctx) -> None:
    def run() -> None:
        res = resolver_from_settings(ctx.cfg)
        boot = fpl_api.fetch_bootstrap(ctx.cache_dir)
        names = fpl_api.team_map(boot, res)
        d.add("FPL 队名", FAIL if res.unmatched else PASS,
              f"解析不了：{sorted(res.unmatched)}" if res.unmatched else f"{len(names)} 队全部解析")
    if any(ctx.league_cfg(lg).get("has_fpl") for lg in ctx.leagues()):
        d.run("FPL 队名", run)


def _api_football_cache_names(d: Doctor, ctx) -> None:
    folder = Path(ctx.cache_dir) / "api_football"
    files = list(folder.glob("*.json")) if folder.exists() else []
    if not files:
        d.add("API-Football 队名（缓存）", WARN, "还没有缓存（运行过 scan 或 lineups 后再查）")
        return
    res = resolver_from_settings(ctx.cfg)
    names: set[str] = set()
    for f in files[:200]:
        try:
            body = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for r in body.get("response", []) if isinstance(body, dict) else []:
            for key in ("team",):
                t = (r.get(key) or {}).get("name") if isinstance(r, dict) else None
                if t:
                    names.add(t)
            teams = (r.get("teams") or {}) if isinstance(r, dict) else {}
            for side in ("home", "away"):
                t = (teams.get(side) or {}).get("name")
                if t:
                    names.add(t)
    for n in names:
        res.resolve(n)
    d.add("API-Football 队名（缓存）", FAIL if res.unmatched else PASS,
          f"解析不了：{sorted(res.unmatched)}" if res.unmatched else f"{len(names)} 个名字全部解析")


def _cross_source(d: Doctor, team_sets: dict[str, dict[str, set[str]]]) -> None:
    for lg, sets in team_sets.items():
        base = sets.get("football-data.co.uk")
        if not base:
            continue
        for src, names in sets.items():
            if src == "football-data.co.uk":
                continue
            extra = sorted(names - base)
            if extra:
                d.add(f"{lg} 跨源一致性（{src}）", WARN,
                      f"这些队不在 football-data.co.uk 当季数据里：{extra}（队名写法不一致，或刚升降级）")
        if all(not (n - base) for s, n in sets.items() if s != "football-data.co.uk"):
            d.add(f"{lg} 跨源一致性", PASS, "各数据源的队名都能对上")


def _lineup_match_rate(d: Doctor, ctx) -> None:
    from engpoly.ai.extractor import match_player

    lu = ctx.db.query("SELECT team, player FROM lineups")
    if lu.empty:
        d.add("首发名字匹配率", WARN, "还没有首发数据（比赛前 65 分钟内运行 engpoly lineups 后再查）")
        return

    def run() -> None:
        players = fpl_api.players_df(fpl_api.fetch_bootstrap(ctx.cache_dir), ctx.resolver)
        sub = lu[lu["team"].isin(set(players["team"]))]
        if sub.empty:
            d.add("首发名字匹配率", WARN, "首发里没有英超球队，无法与 FPL 名单比对")
            return
        hit = 0
        for _, r in sub.iterrows():
            names = players[players["team"] == r["team"]]
            pool = list(names["full_name"]) + list(names["name"])
            hit += match_player(str(r["player"]), pool) is not None
        rate = hit / len(sub)
        d.add("首发名字匹配率", PASS if rate >= 0.9 else WARN, f"{hit}/{len(sub)} = {rate:.0%}")
    d.run("首发名字匹配率", run)


def _sdk(d: Doctor, ctx) -> None:
    if not ctx.cfg.env("POLYMARKET_PRIVATE_KEY"):
        d.add("Polymarket SDK", PASS, "没有私钥，只能 dry / paper（实盘前请运行 engpoly live-check）")
        return

    def run() -> None:
        from polymarket import SecureClient  # pip install polymarket-client

        kwargs = {"private_key": ctx.cfg.env("POLYMARKET_PRIVATE_KEY")}
        if ctx.cfg.env("POLYMARKET_WALLET_ADDRESS"):
            kwargs["wallet"] = ctx.cfg.env("POLYMARKET_WALLET_ADDRESS")
        SecureClient.create(**kwargs)
        d.add("Polymarket SDK", PASS, "能创建客户端（未下单；实盘前请运行 engpoly live-check）")
    d.run("Polymarket SDK", run)
