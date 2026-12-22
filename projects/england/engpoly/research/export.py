"""研究数据导出（在用户电脑上运行一次，把生成的压缩包上传，用于离线研究）。

内容：
- football-data.co.uk：配置里各赛季的英超 E0、英冠 E1 原始 CSV（含 Pinnacle 赛前 / 收盘赔率、xG、裁判）；
- Polymarket：已结束的英超、英冠单场比赛的盘口元数据（问题、类型、盘口线、代币、结算价）和价格历史
  （默认开球前 5 天到开球后 3 小时、每小时一个点）；
- 当前英超、英冠市场的流动性奖励设置（公开接口，尽力而为）；
- 本机数据库里已有的赔率快照、预测、纸面订单。
不含任何 key。价格历史逐个代币缓存，中断后重跑会接着下载。
"""
from __future__ import annotations

import json
import logging
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from engpoly import __version__
from engpoly.data import polymarket as pm_api
from engpoly.data.football_data_uk import download_season

log = logging.getLogger(__name__)

# 每场比赛导出的代币：胜平负三个“是”、大小球、双进“是”、两队让球、两队单队大小球
KEEP = {
    "moneyline": lambda sel: sel.kind in ("home_win", "draw", "away_win"),
    "totals": lambda sel: sel.kind == "total_over",
    "both_teams_to_score": lambda sel: sel.kind == "btts_yes",
    "spreads": lambda sel: True,
    "team_totals": lambda sel: sel.kind == "team_over",
}


def _market_rows(lg: str, g: pm_api.PolyGame) -> list[dict]:
    rows = []
    seen_spread_markets: set[str] = set()
    for m in g.markets:
        prices = list(m.gamma_prices) + [None] * 2
        for idx, o in enumerate(m.outcomes):
            sel = o.selection
            if sel is None:
                continue
            fam = sel.family
            keep = KEEP.get(fam)
            if keep is None or not keep(sel):
                continue
            if fam == "spreads":            # 一个让球市场两个代币互补，只取一个
                if m.market_id in seen_spread_markets:
                    continue
                seen_spread_markets.add(m.market_id)
            rows.append({
                "league": lg, "match_key": g.match_key, "home": g.home, "away": g.away,
                "kickoff_utc": g.kickoff_utc.isoformat() if g.kickoff_utc is not None else None,
                "kickoff_source": g.kickoff_source, "market_id": m.market_id, "condition_id": m.condition_id,
                "market_type": m.market_type, "family": fam, "question": m.question,
                "group_item_title": m.group_item_title, "line": m.line, "version": m.version,
                "neg_risk": m.neg_risk, "token_id": o.token_id, "outcome": o.label, "sel_kind": sel.kind,
                "sel_side": sel.side, "sel_line": sel.line, "resolved_price": prices[idx],
            })
    return rows


def _fetch_history(token: str, start: pd.Timestamp, end: pd.Timestamp, fidelity_min: int,
                   cache_dir: Path) -> pd.DataFrame | None:
    cp = cache_dir / f"{token}.csv"
    if cp.exists():
        try:
            return pd.read_csv(cp, parse_dates=["time"])
        except Exception:
            cp.unlink(missing_ok=True)
    try:
        h = pm_api.price_history(token, start_ts=int(start.timestamp()), end_ts=int(end.timestamp()),
                                 bucket_seconds=fidelity_min * 60)
    except Exception as exc:
        log.debug("价格历史失败 %s：%s", token, exc)
        return None
    h.to_csv(cp, index=False)
    return h


def export_research(ctx, since: str = "2025-08-01", leagues: list[str] | None = None, fidelity_min: int = 60,
                    days_before: float = 5.0, max_games: int | None = None, out_root: Path | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    root = Path(out_root or (ctx.cfg.data_dir / "research"))
    work = root / f"export_{stamp}"
    cache = root / "cache" / f"prices_{fidelity_min}m"
    work.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"engpoly_version": __version__, "created": stamp, "since": since,
                                "fidelity_min": fidelity_min, "days_before": days_before, "errors": []}
    since_ts = pd.Timestamp(since, tz="UTC")
    now = pd.Timestamp.now(tz="UTC")

    # ---------------- football-data.co.uk
    fd_dir = work / "football_data_uk"
    fd_dir.mkdir(exist_ok=True)
    n_fd = 0
    for lg in ctx.leagues(leagues):
        code = ctx.league_cfg(lg)["fd_code"]
        for season in ctx.cfg.get("seasons", []):
            try:
                path = download_season(code, season, ctx.cfg.data_dir, current=season == ctx.cfg.get("current_season"))
                shutil.copy(path, fd_dir / f"{code}_{season}.csv")
                n_fd += 1
            except Exception as exc:
                manifest["errors"].append(f"football-data.co.uk {code} {season}: {exc}")
    manifest["football_data_uk_files"] = n_fd

    # ---------------- Polymarket 已结束的比赛
    rows: list[dict] = []
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        try:
            events = pm_api.list_closed_events_recent(int(lc["polymarket_tag_id"]), since_ts)
        except Exception as exc:
            manifest["errors"].append(f"{lg} 事件列表：{exc}")
            continue
        games = pm_api.group_games(events, lc["polymarket_sport"], ctx.resolver, include_closed=True)
        games = [g for g in games if g.kickoff_utc is not None and since_ts <= g.kickoff_utc <= now - pd.Timedelta(hours=3)]
        games.sort(key=lambda g: g.kickoff_utc)
        if max_games:
            games = games[-max_games:]
        for g in games:
            pm_api.assign_selections(g, ctx.resolver)
            rows += _market_rows(lg, g)
        manifest[f"{lg}_games"] = len(games)
        log.info("%s：已结束比赛 %d 场", lg, len(games))
    markets = pd.DataFrame(rows)
    markets.to_csv(work / "polymarket_markets.csv", index=False, encoding="utf-8")
    manifest["tokens"] = int(len(markets))

    # ---------------- 价格历史（逐个代币，带缓存，可续传）
    parts, missing = [], 0
    t0 = time.time()
    for k, r in enumerate(markets.itertuples(index=False), 1):
        ko = pd.Timestamp(r.kickoff_utc)
        h = _fetch_history(str(r.token_id), ko - pd.Timedelta(days=days_before), ko + pd.Timedelta(hours=3),
                           fidelity_min, cache)
        if h is None:
            missing += 1
            continue
        if len(h):
            parts.append(h.assign(token_id=str(r.token_id))[["token_id", "time", "price"]])
        if k % 200 == 0:
            log.info("价格历史 %d/%d（%.0f 秒）", k, len(markets), time.time() - t0)
    prices = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["token_id", "time", "price"])
    prices.to_csv(work / "polymarket_prices.csv.gz", index=False, compression="gzip")
    manifest.update(price_points=int(len(prices)), price_missing_tokens=missing)

    # ---------------- 当前流动性奖励设置（公开接口）
    rewards = {}
    for q in ("premier league", "championship", "epl", "efl"):
        try:
            from engpoly.utils.http import get_json

            rewards[q] = get_json(f"{pm_api.CLOB}/rewards/markets/multi", params={"q": q})
        except Exception as exc:
            manifest["errors"].append(f"奖励设置 {q}：{exc}")
    (work / "polymarket_rewards.json").write_text(json.dumps(rewards, ensure_ascii=False, default=str)[:5_000_000],
                                                  encoding="utf-8")

    # ---------------- 本机数据库里已有的数据
    for table in ("odds_snapshots", "forecasts", "orders"):
        try:
            df = ctx.db.query(f"SELECT * FROM {table}")
            if table == "orders" and "raw" in df.columns:
                df = df.drop(columns=["raw"])
            df.to_csv(work / f"db_{table}.csv", index=False, encoding="utf-8")
            manifest[f"db_{table}"] = int(len(df))
        except Exception as exc:
            manifest["errors"].append(f"数据库 {table}：{exc}")

    (work / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    zpath = root / f"research_export_{stamp}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work))
    shutil.rmtree(work, ignore_errors=True)
    log.info("研究数据：%s", zpath)
    return zpath
