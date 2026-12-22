"""新闻层回测：AI 量化的新闻能不能把“开盘前”价格推向“收盘”价格？

做法（只用当时能看到的信息）：
- 比赛取 football-data.co.uk 里有开盘前与收盘赔率的场次（2026/27 是 Betfair 交易所价格）；
- 每队取比赛日之前 N 天到前一天的 Google News 标题（历史检索只有日期精度，比赛当天的一律不用，防止混进赛后信息）；
- LLM 量化每队的变化 → Δlog λ、Δlog μ，加到开盘前价格反推出的 λ、μ 上；
- 比较“开盘前”“开盘前 + 新闻”“收盘”三者：离收盘价有多近（收盘价已经包含了赛前全部公开信息）、对数损失，
  以及新闻带来的概率变化和“开盘→收盘”的实际变化是否同向（相关系数）。
样本只有几十场，结论要看方向和量级，不要只看显著性。
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.teams import TeamMapper
from ..model.market_implied import devig_power, devig_shin, implied_rates_from_odds
from ..model.markets import Market, fair_value, one_x_two
from ..model.scoreline import score_matrix
from ..news.lineup_news import ROSTER_LOOKBACK, get_lineups, news_rosters, pre_match_xi, prefetch_lineups, roster_text
from ..news.rss import fetch_feed
from ..news.team_assessment import assess_team, collect_headlines, describe, match_effect
from .real import MARKET_SOURCES, _cols


def cached_fetch(cache_dir: str | Path):
    """RSS 抓取结果落盘缓存（重跑回测不再请求 Google）。"""
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)

    def fetch(url: str, source: str = ""):
        f = d / (hashlib.sha256(url.encode()).hexdigest()[:20] + ".json")
        if f.exists():
            items = json.loads(f.read_text("utf-8"))
        else:
            items = [{**it, "published_at": it["published_at"].isoformat() if it.get("published_at") else None}
                     for it in fetch_feed(url, source)]
            f.write_text(json.dumps(items, ensure_ascii=False), "utf-8")
        return [{**it, "published_at": pd.Timestamp(it["published_at"]).to_pydatetime() if it.get("published_at") else None}
                for it in items]

    return fetch


def _probs(lam, mu, rho):
    P = score_matrix(lam, mu, rho, max_goals=12)
    return (*one_x_two(P), fair_value(P, Market("total", 2.5)))


def run_news_backtest(df: pd.DataFrame, league: str, start, end, router, squads: dict[str, list[str]] | None = None,
                      kappas=(0.25, 0.5, 1.0), days_before: int = 4, workers: int = 3, rss_cache: str | Path = "data/cache/rss",
                      log=print, news_roster: bool = True, replicate: int = 1) -> dict:
    d = df[(df["league"] == league) & (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].copy()
    o_open, s_open = _cols(d, MARKET_SOURCES["o_open"])
    o_close, _ = _cols(d, MARKET_SOURCES["o_close"])
    ou_open, _ = _cols(d, MARKET_SOURCES["ou_open"])
    ou_close, _ = _cols(d, MARKET_SOURCES["ou_close"])
    ok = np.isfinite(o_open).all(1) & np.isfinite(o_close).all(1) & np.isfinite(ou_open).all(1) & np.isfinite(ou_close).all(1)
    d, o_open, o_close, ou_open, ou_close, s_open = d[ok], o_open[ok], o_close[ok], ou_open[ok], ou_close[ok], s_open[ok]
    log(f"{league}：{len(d)} 场有开盘前和收盘价格（来源 {pd.Series(s_open).value_counts().to_dict()}）")

    from ..news import team_assessment as _ta

    _ta.FAILURE_DIR = Path(rss_cache).parent / "llm_failures"
    smap = TeamMapper(list((squads or {}).keys())) if squads else None
    fetch = cached_fetch(rss_cache)
    lineup_cache = Path(rss_cache).parent / "lineups"
    if news_roster:
        prefetch_lineups(df, league, [(r.home, r.away, r.date.date()) for r in d.itertuples()], lineup_cache,
                         lookback=ROSTER_LOOKBACK, workers=max(4, workers), log=log)
    jobs, n_roster, n_xi = [], 0, 0
    for i, r in enumerate(d.itertuples()):
        day = r.date.date()
        lu = get_lineups(league, r.home, r.away, day, lineup_cache) if news_roster else None
        for team, opp, home in ((r.home, r.away, True), (r.away, r.home, False)):
            hl = collect_headlines([team], day - timedelta(days=days_before), day, fetch=fetch)
            sq = squads.get(smap.map(team)) if smap and smap.map(team) else None
            xi = None
            if news_roster:
                # 新闻名单：只用这场之前各场的预计 / 官方首发（不看未来）；本场的预计首发只有在比赛日之前发布才用
                roster = news_rosters(df, league, [team], day, lineup_cache, lookback=ROSTER_LOOKBACK).get(team)
                n_roster += roster is not None
                sq = roster_text(roster, sq) or sq
                xi = pre_match_xi(lu, "home" if home else "away", day)
                n_xi += xi is not None
            jobs.append((i, team, opp, home, day, hl, sq, xi))
    log(f"新闻标题已取好：{len(jobs)} 个队次，平均每队 {np.mean([len(j[5]) for j in jobs]):.1f} 条；"
        f"有新闻名单的 {n_roster} 个、有本场预计首发的 {n_xi} 个；开始 LLM 量化（{workers} 路并发）")

    import time as _time

    def work(job):
        i, team, opp, home, day, hl, sq, xi = job
        t0 = _time.time()
        a, prov = assess_team(router, team, opp, home, day, hl, sq, probable_xi=xi, replicate=replicate)
        return i, home, a, prov, len(hl), team, _time.time() - t0

    res: dict[tuple[int, bool], tuple] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for n, f in enumerate(futs, 1):
            i, home, a, prov, nh, team, secs = f.result()
            res[(i, home)] = (a, prov, nh)
            log(f"  {n}/{len(jobs)} {team} {prov} {secs:.0f}s {'OK' if a is not None else '失败'}")

    rows = []
    for i, r in enumerate(d.itertuples()):
        imp = implied_rates_from_odds(tuple(o_open[i]), tuple(ou_open[i]), 2.5, free="rho")
        lam, mu, rho = imp["lam"], imp["mu"], imp["rho"]
        q_close = devig_shin(tuple(o_close[i]))
        q_close_over = devig_power(tuple(ou_close[i]))[0]
        ah, ph, nh = res[(i, True)]
        aa, pa, na = res[(i, False)]
        p0 = _probs(lam, mu, rho)
        row = {"date": r.date.date(), "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag, "lam": lam, "mu": mu, "rho": rho,
               "p_home_open": p0[0], "p_draw_open": p0[1], "p_away_open": p0[2], "p_over_open": p0[3],
               "p_home_close": q_close[0], "p_draw_close": q_close[1], "p_away_close": q_close[2], "p_over_close": q_close_over,
               "n_news_home": nh, "n_news_away": na, "llm_home": ph, "llm_away": pa,
               "news_home": describe(ah), "news_away": describe(aa)}
        for k in kappas:
            for mode, tag in (("full", f"{k}"), ("supremacy", f"s{k}")):
                dh, da = match_effect(ah, aa, k, mode)
                p = _probs(lam * np.exp(dh), mu * np.exp(da), rho)
                row.update({f"dh_{tag}": dh, f"da_{tag}": da, f"p_home_{tag}": p[0], f"p_draw_{tag}": p[1],
                            f"p_away_{tag}": p[2], f"p_over_{tag}": p[3]})
        rows.append(row)
    out = pd.DataFrame(rows)
    return {"pred": out, "summary": summarize(out, kappas), "league": league, "start": str(start), "end": str(end),
            "days_before": days_before}


def _ll(p, y):
    return float(-np.mean(np.log(np.clip(p, 1e-9, 1.0))))


def summarize(t: pd.DataFrame, kappas) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame()
    y = np.where(t.hg > t.ag, 0, np.where(t.hg == t.ag, 1, 2))
    yo = ((t.hg + t.ag) > 2.5).to_numpy()

    def block(name, ph, pd_, pa, po):
        P = np.column_stack([ph, pd_, pa])
        Q = t[["p_home_close", "p_draw_close", "p_away_close"]].to_numpy()
        qo = t["p_over_close"].to_numpy()
        return {
            "版本": name,
            "离收盘距离_1x2(平方和×100)": float(np.mean(((P - Q) ** 2).sum(1)) * 100),
            "离收盘距离_大2.5(平方×100)": float(np.mean((po - qo) ** 2) * 100),
            "对数损失_1x2": _ll(P[np.arange(len(y)), y], None),
            "对数损失_大2.5": _ll(np.where(yo, po, 1 - po), None),
        }

    rows = [block("开盘前", t.p_home_open, t.p_draw_open, t.p_away_open, t.p_over_open)]
    tags = [(f"{k}", f"开盘前+新闻（各自调整）κ={k}") for k in kappas] + [(f"s{k}", f"开盘前+新闻（只调相对强弱）κ={k}") for k in kappas]
    for k, name in tags:
        if f"p_home_{k}" not in t:
            continue
        r = block(name, t[f"p_home_{k}"], t[f"p_draw_{k}"], t[f"p_away_{k}"], t[f"p_over_{k}"])
        move_h = t.p_home_close - t.p_home_open
        news_h = t[f"p_home_{k}"] - t.p_home_open
        move_o = t.p_over_close - t.p_over_open
        news_o = t[f"p_over_{k}"] - t.p_over_open
        active = (t[f"dh_{k}"].abs() + t[f"da_{k}"].abs()) > 1e-9
        r.update({
            "有调整的场次": int(active.sum()),
            "相关_主胜(新闻变化 vs 开盘→收盘)": float(np.corrcoef(news_h[active], move_h[active])[0, 1]) if active.sum() > 2 else np.nan,
            "相关_大2.5": float(np.corrcoef(news_o[active], move_o[active])[0, 1]) if active.sum() > 2 else np.nan,
            "方向一致率_主胜": float(np.mean(np.sign(news_h[active]) == np.sign(move_h[active]))) if active.sum() else np.nan,
        })
        rows.append(r)
    rows.append(block("收盘", t.p_home_close, t.p_draw_close, t.p_away_close, t.p_over_close))
    out = pd.DataFrame(rows)
    # 自助法：只调相对强弱时，1X2 离收盘距离的改善量的 95% 区间
    rng = np.random.default_rng(0)
    Q = t[["p_home_close", "p_draw_close", "p_away_close"]].to_numpy()
    base = ((t[["p_home_open", "p_draw_open", "p_away_open"]].to_numpy() - Q) ** 2).sum(1)
    ci = {}
    for k in kappas:
        if f"p_home_s{k}" in t:
            imp = base - ((t[[f"p_home_s{k}", f"p_draw_s{k}", f"p_away_s{k}"]].to_numpy() - Q) ** 2).sum(1)
            bs = [imp[rng.integers(0, len(imp), len(imp))].mean() for _ in range(4000)]
            ci[f"开盘前+新闻（只调相对强弱）κ={k}"] = f"[{np.percentile(bs, 2.5) * 100:+.3f}, {np.percentile(bs, 97.5) * 100:+.3f}]"
    out["距离改善95%区间_1x2"] = out["版本"].map(ci)
    return out


def write_news_report(res: dict, out_dir: str | Path) -> Path:
    from .real import _md

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"news_backtest_{res['league']}_{str(res['start'])[:10]}_{str(res['end'])[:10]}{res.get('tag', '')}"
    res["pred"].to_csv(out / f"{name}.csv", index=False)
    t = res["pred"]
    lines = [
        f"# 新闻层回测：{res['league']}（{res['start']} 至 {res['end']}{'，' + res['tag'].strip('_') if res.get('tag') else ''}）",
        "",
        f"- 场次 {len(t)}；每队用比赛日前 {res['days_before']} 天到前一天的 Google News 标题，LLM 量化后加到开盘前价格上。",
        f"- 平均每队标题数：主 {t.n_news_home.mean():.1f}、客 {t.n_news_away.mean():.1f}；LLM 平台：{pd.concat([t.llm_home, t.llm_away]).value_counts(dropna=False).to_dict()}",
        "",
        "## 结果（离收盘越近、对数损失越小越好；相关系数 > 0 表示新闻把价格往收盘方向推）",
        "",
        _md(res["summary"]),
        "",
        "## 调整最大的 10 场（只调相对强弱，κ=0.5）",
        "",
    ]
    if "dh_s0.5" in t:
        top = t.assign(size=t["dh_s0.5"].abs()).sort_values("size", ascending=False).head(10)
        lines.append(_md(top[["date", "home", "away", "dh_s0.5", "p_home_open", "p_home_s0.5", "p_home_close", "news_home", "news_away"]]))
    path = out / f"{name}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def kappa_curve(t: pd.DataFrame, mode: str = "supremacy", grid=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """新闻调整量和 κ 成正比（Δ = κ·把握度·log(1+变化%)），所以从 κ=1 的调整量就能算任意 κ 下的价格。
    在细网格上找让价格离收盘最近的 κ*，再对比赛做自助重抽样，给出 κ* 的区间。"""
    grid = np.round(np.arange(0.0, 2.0001, 0.05), 2) if grid is None else np.asarray(grid, float)
    tag = "s1.0" if mode == "supremacy" else "1.0"
    uh, ua = t[f"dh_{tag}"].to_numpy(float), t[f"da_{tag}"].to_numpy(float)
    lam, mu, rho = t["lam"].to_numpy(float), t["mu"].to_numpy(float), t["rho"].to_numpy(float)
    Q = t[["p_home_close", "p_draw_close", "p_away_close"]].to_numpy(float)
    qo = t["p_over_close"].to_numpy(float)
    D = np.zeros((len(grid), len(t)))
    Do = np.zeros_like(D)
    for j, k in enumerate(grid):
        for i in range(len(t)):
            if k == 0 or (uh[i] == 0 and ua[i] == 0):
                p = (t["p_home_open"].iat[i], t["p_draw_open"].iat[i], t["p_away_open"].iat[i], t["p_over_open"].iat[i])
            else:
                p = _probs(lam[i] * np.exp(k * uh[i]), mu[i] * np.exp(k * ua[i]), rho[i])
            D[j, i] = sum((p[c] - Q[i, c]) ** 2 for c in range(3))
            Do[j, i] = (p[3] - qo[i]) ** 2
    curve = D.mean(1)
    best = float(grid[int(np.argmin(curve))])
    rng = np.random.default_rng(seed)
    boots = np.array([grid[int(np.argmin(D[:, rng.integers(0, len(t), len(t))].mean(1)))] for _ in range(n_boot)])
    return {"grid": grid, "dist_1x2": curve * 100, "dist_over": Do.mean(1) * 100, "best": best,
            "ci90": (float(np.percentile(boots, 5)), float(np.percentile(boots, 95))),
            "p_better_than_0": float(np.mean(boots > 0)), "n": len(t),
            "n_active": int(((np.abs(uh) + np.abs(ua)) > 1e-12).sum())}


def pooled_report(csv_paths: list[str | Path], out_path: str | Path, kappas=(0.25, 0.5, 1.0)) -> pd.DataFrame:
    """把多次新闻层回测（不同联赛、月份）合在一起算，样本越大 κ 越能定准。"""
    from .real import _md

    frames = []
    for p in csv_paths:
        t = pd.read_csv(p)
        t["来源"] = Path(p).stem.replace("news_backtest_", "")
        t["联赛"] = "意甲" if "serie_a" in Path(p).stem else "意乙"
        frames.append(t)
    allt = pd.concat(frames, ignore_index=True)
    parts = ([("全部", allt)] + [(k, g) for k, g in allt.groupby("联赛")] + [(k, g) for k, g in allt.groupby("来源")])
    lines = ["# 新闻层回测汇总", "",
             "离收盘距离越小越好；κ* 是让 1X2 价格离收盘最近的收缩系数（细网格 0～2，步长 0.05），区间来自对比赛的自助重抽样。", ""]
    krows, tables = [], []
    for name, g in parts:
        g = g.reset_index(drop=True)
        for mode, label in (("supremacy", "只调相对强弱"), ("full", "各自调整")):
            kc = kappa_curve(g, mode)
            j = int(np.argmin(kc["dist_1x2"]))
            krows.append({"样本": name, "场次": kc["n"], "有调整": kc["n_active"], "方式": label, "κ*": kc["best"],
                          "κ* 90%区间": f"[{kc['ci90'][0]:.2f}, {kc['ci90'][1]:.2f}]",
                          "κ*>0 的比例": kc["p_better_than_0"],
                          "开盘前距离_1x2": kc["dist_1x2"][0], "κ*距离_1x2": kc["dist_1x2"][j],
                          "κ=0.5 距离_1x2": float(np.interp(0.5, kc["grid"], kc["dist_1x2"])),
                          "κ*时距离_大2.5": kc["dist_over"][j], "开盘前距离_大2.5": kc["dist_over"][0]})
        s = summarize(g, kappas)
        s.insert(0, "样本", f"{name}（{len(g)} 场）")
        tables.append(s)
    kt = pd.DataFrame(krows)
    lines += ["## κ 标定", "", _md(kt), ""]
    for (name, g), s in zip(parts, tables):
        lines += [f"## {name}（{len(g)} 场）", "", _md(s.drop(columns=["样本"])), ""]
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return kt


__all__ = ["run_news_backtest", "summarize", "write_news_report", "cached_fetch", "pooled_report", "kappa_curve"]
