"""命令行入口：python -m ligue_poly <命令>"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

from . import SAMPLE_ID

log = logging.getLogger(__name__)


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def cmd_init(args, cfg_path: Path) -> None:
    example = Path(__file__).resolve().parent.parent / "config.example.yaml"
    if cfg_path.exists():
        print(f"{cfg_path} 已存在，未覆盖。")
    elif example.exists():
        shutil.copy(example, cfg_path)
        print(f"已创建 {cfg_path}，请填写各项 key。")
    else:
        print("找不到 config.example.yaml")


def cmd_update(cfg) -> None:
    from .data import football_data
    from .pipeline import Engine

    eng = Engine(cfg)
    hist = eng.load_history(download=True, refresh_csv=True)  # update 总是重新下载当季 CSV（不受 watch 的节流约束）
    if hist.empty:
        print("没有下载到数据，请检查网络。")
        return
    summary = hist.groupby(["league", "season"]).agg(matches=("home", "size"), played=("hg", "count"),
                                                     xg=("hxg", "count")).reset_index()
    print(summary.to_string(index=False))
    print(f"当前赛季：{football_data.current_season()}")
    if (cfg.get("player_data") or {}).get("source", "espn") == "espn":
        from .runner import espn_squads, load_espn_season

        print("ESPN 球员层数据（第一次约 3 分钟，之后只抓新比赛）……")
        es, data = load_espn_season(cfg, cfg["leagues"])
        for lg, (events, players) in data.items():
            sq = espn_squads(cfg, players)
            print(f"  {lg}：赛程 {len(events)} 场，已完赛 {int(events['completed'].sum()) if len(events) else 0} 场，"
                  f"球员单场记录 {len(players)} 条，球队名单 {len(sq)} 支（已缓存，供新闻匹配球员）")
        print(f"  ESPN 请求 {es.calls} 次")
    maybe_train(cfg)


def cmd_evaluate_full(cfg, args) -> None:
    """evaluate --full：完整链路（核心 + 修正层 + 风格 + 红牌）逐场前推，存 data/eval/<tag>.pkl；--compare 做配对比较。"""
    from .research import harness

    leagues = [args.league] if args.league else None
    if args.full:
        res = harness.run_full(cfg, offline=args.offline, tag=args.tag, jobs=max(1, int(args.jobs or 1)),
                               use_cache=not args.no_cache)
        harness.print_summary(res["summary"], leagues)
        print(f"逐场表与汇总已保存 {res['path']}（及同名 .json）")
        tag, table = res["tag"], res["table"]
    else:  # 只比较两个已保存的结果
        if not args.tag:
            print("--compare 需要 --full（先跑一次）或 --tag <已保存的结果>")
            return
        tag, table = args.tag, harness.load_eval(cfg, args.tag)["table"]
    if args.compare:
        cmp = harness.compare_tables(table, harness.load_eval(cfg, args.compare)["table"], cfg)
        harness.print_compare(cmp, tag, args.compare)
        out = harness.eval_dir(cfg) / f"compare_{tag}_vs_{args.compare}.json"
        harness.write_json(out, cmp)
        print(f"配对比较已保存 {out}")


def cmd_evaluate(cfg, args) -> None:
    """纯模型回测（统计核心，不看当场赔率）：准确度对比博彩开/收盘价 + 模拟在 Polymarket 下注。"""
    import pandas as pd

    if getattr(args, "full", False) or getattr(args, "compare", None):
        return cmd_evaluate_full(cfg, args)

    from .model.residual import monthly_values
    from .pipeline import Engine
    from .research import model_lab as ml
    from .timeutil import utc_today

    eng = Engine(cfg)
    hist = ml.add_market_fair(eng.load_history(download=not args.offline))
    values = monthly_values(cfg, hist["date"].min())
    leagues = [args.league] if args.league else cfg["leagues"]
    for lg in leagues:
        sc = (cfg["model"].get("split") or {}).get(lg)
        if not sc:
            continue

        def spec(d):
            kw = {k: v for k, v in (d or {}).items() if k in ml.DC2Spec.__dataclass_fields__}
            if "value_beta" in kw:
                kw["value_beta"] = tuple(kw["value_beta"])
            return ml.DC2Spec(**kw, values=values)

        print(f"===== {lg}：逐周前推 {args.start} 起（每周只用当时之前的数据）……", flush=True)
        bt = ml.walk_forward(hist, lg, args.start, pd.Timestamp(utc_today()) + pd.Timedelta(days=1),
                             ml.SplitSpec(sup=spec(sc.get("sup")), tot=spec(sc.get("tot"))).fit)
        out = Path(cfg["data_dir"]) / f"evaluate_{lg}.csv"
        bt.to_csv(out)
        _print({"accuracy_logloss": ml.accuracy(bt), "divergence_vs_close": ml.divergence_quantiles(bt)})
        rk = cfg["risk"]
        band = (float(rk.get("min_prob", 0.0)), float(rk.get("max_prob", 1.0)))
        for at in ("open", "close"):
            r = ml.band_report(bt, at, bands=((0.0, 1.0), band), min_edge=float(rk["min_edge"]),
                               min_ev=float(rk["min_ev"]))
            print(f"--- 下注模拟：选注只用我方模型概率（优势 ≥ {rk['min_edge']}、EV ≥ {rk['min_ev']}）；"
                  f"按{'赛前（开盘）' if at == 'open' else '收盘'}价近似 Polymarket 成交价（+半个价差+吃单手续费）")
            print(r[["band", "group", "bets", "hit_rate", "exp_hit_model", "exp_hit_market", "roi", "roi_ci95",
                     "clv"]].to_string(index=False))
        print(f"逐场预测已保存 {out}")


def cmd_fit(cfg, args) -> None:
    from .pipeline import Engine

    eng = Engine(cfg)
    eng.load_history(download=not args.offline)
    for lg, m in eng.fit().items():
        print(f"\n== {lg}：{m.n_matches} 场，主场优势 {m.home_adv:.3f}，ρ {m.rho:.3f}，截距 {m.intercept:.3f}")
        tab = m.ratings_table()
        vr = eng.value_rel.get(lg) or {}
        if vr:
            tab["rel_log_value"] = tab["team"].map(vr)
        print(tab.round(3).to_string(index=False))
        if vr:
            print("rel_log_value = 相对 log 身价（Transfermarkt，用作强弱先验）；exp_gf/exp_ga = 对平均对手的场均进球/失球")


def cmd_predict(cfg, args) -> None:
    from datetime import datetime, timezone

    from .pipeline import Engine, MatchInfo
    from .teams import canonical_team

    eng = Engine(cfg)
    eng.load_history(download=not args.offline)
    eng.fit()
    home = canonical_team(args.home) or args.home
    away = canonical_team(args.away) or args.away
    info = MatchInfo(args.league, home, away, datetime.now(timezone.utc))
    if args.odds:
        from .model.market_blend import market_probs_from_odds

        o = [float(x) for x in args.odds.split(",")]
        info.market = market_probs_from_odds(o[:3], o[3:5] if len(o) >= 5 else None)
        info.market["snapshot"] = datetime.now(timezone.utc).isoformat()
    pred = eng.predict(info)
    s = pred.summary()
    print(f"{home} vs {away}（{args.league}）")
    _print({"lambda": s["lambda"], "red_card_prob": s["red_card_prob"], "markets": s["markets"],
            "likely_scores": pred.pricer.most_likely_scores(6)})


def cmd_news(cfg, args) -> None:
    from .runner import run_news

    _print(run_news(cfg, args.max))


def cmd_scan(cfg, args) -> None:
    from .runner import run_scan

    # --offline：历史不重新下载，博彩参考也只用缓存（不消耗 The Odds API 额度）
    res = run_scan(cfg, days=args.days, live=args.live, offline_history=args.offline, assume_yes=args.yes,
                   offline_odds=args.offline)
    _print(res)


def cmd_lineups(cfg, args) -> None:
    """首发快速通道：盯住即将开球的比赛，ESPN 一出首发就快速重扫（不调大模型、不下载历史、博彩参考只用缓存）。"""
    from .runner import run_lineups

    _print(run_lineups(cfg, within=args.within, until=args.until, poll=args.poll, max_wait=args.max_wait))


PREMATCH_STATE = ".prematch_state.json"  # data/ 下：已经跑过赛前那一轮的开球时间（每个开球时段只跑成一次）
PREMATCH_TRIES = 3        # 一个时段最多试几次
PREMATCH_RUN_MIN = 45     # 一轮最多跑这么多分钟；更久的当作中断


def prematch_due(upcoming: list[dict], done: set, now, lead: float = 50.0, min_lead: float = 10.0) -> list[str]:
    """该跑"赛前一轮"的开球时间（ISO，UTC）：离开球 ≤ lead 分钟、> min_lead 分钟、且这个开球时间还没跑过。
    upcoming = data/upcoming.json（每次扫描写入）。同一时刻开球的几场比赛算一个时段，只跑一次。"""
    from datetime import datetime, timezone

    out = set()
    for u in upcoming or []:
        k = u.get("kickoff")
        if not k:
            continue
        try:
            ko = datetime.fromisoformat(str(k).replace("Z", "+00:00"))
        except ValueError:
            continue
        ko = ko if ko.tzinfo else ko.replace(tzinfo=timezone.utc)
        key = ko.astimezone(timezone.utc).isoformat()
        mins = (ko - now).total_seconds() / 60
        if min_lead < mins <= lead and key not in done:
            out.add(key)
    return sorted(out)


def cmd_prematch(cfg, args) -> None:
    """给系统定时任务用（每 10 分钟跑一次）：有比赛进入开球前 lead 分钟时，跑一次 watch --once（读新闻 + 完整扫描），
    接着盯首发（同 lineups）；每个开球时段只跑一次，其余时候 1 秒内退出、不联网。
    等价于会话里"开球前 50 分钟 watch --once，然后 lineups"的那条定时任务——在自己电脑上不用逐场手工加任务。"""
    import json as _json
    from argparse import Namespace
    from datetime import timezone

    from .pipeline import load_upcoming
    from .timeutil import utc_now

    data = Path(cfg["data_dir"])
    state_path = data / PREMATCH_STATE
    try:
        state = _json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    from datetime import datetime, timedelta

    done = set(state.get("done") or [])
    now = utc_now()
    # 正在跑的时段（另一个进程，一轮可能要几十分钟）先不碰；过了 PREMATCH_RUN_MIN 分钟还没收尾的当它中断了
    running = {k: t for k, t in (state.get("running") or {}).items()
               if now - datetime.fromisoformat(t) < timedelta(minutes=PREMATCH_RUN_MIN)}
    tries = {k: int(n) for k, n in (state.get("tries") or {}).items()}
    due = prematch_due(load_upcoming(data / "upcoming.json"), done | set(running), now, lead=args.lead,
                       min_lead=args.min_lead)
    if not due:
        _print({"prematch": "没有进入开球前 %g 分钟的比赛（以 upcoming.json 为准），不运行" % args.lead})
        return
    cutoff = (now - timedelta(days=2)).astimezone(timezone.utc).isoformat()
    keep = {k for k in done if k >= cutoff}  # 只留最近两天的记录（ISO 字符串、同为 UTC，可直接比较）

    def remember(finished: set, busy: dict, count: dict) -> None:
        state_path.write_text(_json.dumps({"done": sorted(keep | finished), "running": busy, "updated": now.isoformat(),
                                           "tries": {k: n for k, n in count.items() if k >= cutoff}},
                                          ensure_ascii=False), encoding="utf-8")

    # 跑成功了才算“已跑过”。以前先记再跑，这一轮一失败，这个时段就再也没有开球前的价格了
    tries.update({k: tries.get(k, 0) + 1 for k in due})
    remember(set(), {**running, **dict.fromkeys(due, now.isoformat())}, tries)
    _print({"prematch": {"kickoffs": due, "now": now.isoformat()}})
    ok = cmd_watch(cfg, Namespace(days=args.days, max=args.max, once=True, news_minutes=None,
                                  lineup_wait=args.lineup_wait))
    given_up = {k for k in due if tries[k] >= PREMATCH_TRIES}
    if ok is False and set(due) - given_up:
        _print({"prematch": "这一轮没有跑成，下次触发再试：" + "，".join(sorted(set(due) - given_up))})
    remember(set(due) if ok is not False else given_up, running, tries)


def watch_interval_minutes(next_kickoff, now=None) -> int:
    """离开球越近越频繁：2 小时内（官方首发约开球前 1 小时公布）每 15 分钟；30 小时内（赛前发布会、大名单）
    每 60 分钟；其余每 3 小时。"""
    from datetime import datetime, timezone

    if next_kickoff is None:
        return 180
    now = now or datetime.now(timezone.utc)
    hours = (next_kickoff - now).total_seconds() / 3600
    return 15 if hours <= 2 else 60 if hours <= 30 else 180


def cmd_watch(cfg, args) -> bool | None:
    """一直运行：抓新闻（大模型只读新文章）→ 扫描 → 等待 → 再来。只出信号、不下单。
    once=True 时返回这一轮扫描有没有跑成（赛事列表和订单簿都取到了）。"""
    import time
    from datetime import datetime, timedelta, timezone

    from .runner import run_news, run_scan

    last_download = None
    while True:
        now = datetime.now(timezone.utc)
        download = last_download is None or now - last_download > timedelta(hours=12)
        next_ko = None
        ok = False
        try:
            budget = args.news_minutes
            if budget is None:  # 自动：2 小时内有比赛开球时只读 5 分钟新闻，保证扫描准时；否则 12 分钟
                from .pipeline import load_upcoming

                kos = [u.get("kickoff") for u in load_upcoming(Path(cfg["data_dir"]) / "upcoming.json")]
                soon = [k for k in kos if k and 0 <= (datetime.fromisoformat(str(k).replace("Z", "+00:00")) - now)
                        .total_seconds() <= 7200]
                budget = 5 if soon else 12
            nres = run_news(cfg, args.max, max_minutes=budget)
            res = run_scan(cfg, days=args.days, live=False, offline_history=not download)
            if download:
                last_download = now
            next_ko = res.get("next_kickoff")
            ok = not ({"gamma", "books"} & set(res.get("errors") or {}))
            _print({"time": now.isoformat(), "news": nres,
                    "scan": {k: res.get(k) for k in ("run_id", "matches", "signals", "report", "next_kickoff",
                                                      "signal_list", "ai_assess", "reference", "errors", "lineups")}})
            if getattr(args, "lineup_wait", 0):  # 扫描之后继续盯首发（首发快速通道），最多等 lineup_wait 分钟
                from .runner import run_lineups

                _print({"lineups": run_lineups(cfg, max_wait=float(args.lineup_wait))})
        except Exception:  # noqa: BLE001
            log.exception("watch：本轮失败，下轮再试")
        if args.once:
            return ok
        wait = watch_interval_minutes(next_ko)
        log.info("watch：下一场开球 %s，%d 分钟后再跑", next_ko, wait)
        time.sleep(wait * 60)


def cmd_backtest(cfg, args) -> None:
    from .backtest import evaluate, grid_search, walk_forward
    from .config import league_model_params
    from .pipeline import Engine

    eng = Engine(cfg)
    hist = eng.load_history(download=not args.offline)
    mc = cfg["model"]
    if args.grid:
        df = grid_search(hist, args.league, args.start, args.end)
        print(df.to_string(index=False))
        out = Path(cfg["data_dir"]) / f"grid_{args.league}.csv"
        df.to_csv(out, index=False)
        print(f"已保存 {out}")
        return
    lp = league_model_params(cfg, args.league)
    bt = walk_forward(hist, args.league, args.start, args.end, xi=lp["xi"], ridge=lp["ridge"], omega=lp["omega"],
                      sot_weight=lp["sot_proxy_weight"], window_days=lp["window_days"], use_red=mc["red_card"]["enabled"])
    out = Path(cfg["data_dir"]) / f"backtest_{args.league}.csv"
    bt.to_csv(out, index=False)
    _print(evaluate(bt))
    print(f"逐场预测已保存 {out}")


def cmd_train(cfg, args) -> None:
    """修正层训练：统计核心逐周前推（2013-08 起）+ 特征 + 梯度提升树，约 3–4 分钟。"""
    from .model.residual import model_path, train_from_history
    from .pipeline import Engine

    eng = Engine(cfg)
    offline = getattr(args, "offline", False)
    hist = eng.load_history(download=not offline, refresh_csv=None if offline else True)  # 不带 --offline 时刷新 CSV
    print(f"训练修正层：{hist['season'].min()}–{hist['season'].max()} 赛季，{len(hist)} 场（统计核心逐周前推，约 3–4 分钟）……")
    last = {}

    def progress(lg, d):
        if last.get(lg) != d.year:
            last[lg] = d.year
            print(f"  {lg} {d.date()}", flush=True)

    model, stats = train_from_history(cfg, hist, progress=progress)
    path = model_path(cfg)
    model.save(path)
    _print({"saved": str(path), **stats})


def maybe_train(cfg) -> None:
    rc = cfg["model"].get("residual") or {}
    if not rc.get("enabled") or str(cfg["model"].get("core", "split")) != "split":
        return
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("修正层需要 scikit-learn：pip install scikit-learn（没有也能用，只是不做修正）")
        return
    from .model.residual import TRAINER_VERSION, ResidualModel, core_fingerprint, model_path

    path = model_path(cfg)
    m = ResidualModel.load(path) if path.exists() else None
    # 训练方法换了（TRAINER_VERSION，如 WP-22 的确定性训练）也重训一次
    if m is None or m.age_days() > float(rc.get("max_age_days", 14)) * 0.5 or \
            m.meta.get("core") != core_fingerprint(cfg) or m.meta.get("trainer") != TRAINER_VERSION:
        cmd_train(cfg, argparse.Namespace(offline=True))


def cmd_research_players(cfg, args) -> None:
    from .pipeline import Engine
    from .research.player_layer import run_player_research

    eng = Engine(cfg)
    hist = eng.load_history(download=not args.offline)
    leagues = [args.league] if args.league else cfg["leagues"]
    print("用 ESPN 真实首发逐场前推检验阵容层（首次需下载上赛季数据，约 7 分钟）……")
    res = run_player_research(cfg, leagues, args.start, hist)
    _print(res)
    cur = cfg["model"]["lineup"].get("per_league") or {}
    for lg, r in res.items():
        print(f"{lg}：建议 κ = {r['suggested']}（当前 {cur.get(lg, {})}）。"
              f"写进 config.yaml 的 model.lineup.per_league.{lg} 即可。")


def cmd_calibrate(cfg, args) -> None:
    from .config import market_mode
    from .pipeline import Engine
    from .research.calibrate import summarize, with_closing_fair

    eng = Engine(cfg)
    # 收盘去水概率（close_ph 等）由原始赔率换算；以前没有这一步，生产里 CLV 恒为空
    hist = with_closing_fair(eng.load_history(download=not args.offline))
    res = summarize(eng.store.conn, hist, min_matches=args.min_matches, mode=market_mode(cfg),
                    policy=getattr(args, "policy", "last"))
    # 前向账本（ledger --settle 的同一流程）：记录 → 归档 Polymarket 收盘价（--offline 时跳过）→ 结算；汇总并进新键 ledger
    try:
        from .research import ledger

        upd = ledger.update(eng.store.conn, cfg, hist, offline=args.offline)
        res["ledger"] = {"update": upd, **ledger.calibrate_summary(ledger.report(eng.store.conn, n_boot=500))}
    except Exception as e:  # noqa: BLE001 — 账本失败不影响原有的打分输出
        log.warning("账本更新失败（calibrate 其余结果照常）：%s", e)
        res["ledger"] = {"error": str(e)[:300]}
    _print(res)


def cmd_ledger(cfg, args) -> None:
    """前向账本：--settle = 记录（三种入场口径）→ 归档 Polymarket 分钟价（--offline 时跳过）→ 结算；然后出报表。"""
    from .pipeline import Engine
    from .research import ledger

    eng = Engine(cfg)
    out = {}
    if args.settle:
        hist = eng.load_history(download=False)  # 只读本地数据（CSV + 已缓存的 ESPN 比分）：账本可以每天跑，不重新下载
        out["update"] = ledger.update(eng.store.conn, cfg, hist, offline=args.offline,
                                      max_requests=args.max_requests)
    rep = ledger.report(eng.store.conn, since=args.since, policy=args.policy,
                        sample=None if args.sample == "all" else args.sample)
    if args.json:
        from .research.harness import clean_json

        _print(clean_json({**out, "report": rep}))
        return
    if out:
        _print(out)
    ledger.print_report(rep)


def cmd_check(cfg) -> None:
    import requests

    res = {}
    try:
        from .polymarket.trade import geoblock_status

        res["polymarket_geoblock"] = geoblock_status()
    except Exception as e:  # noqa: BLE001
        res["polymarket_geoblock"] = f"失败：{e}"
    try:
        r = requests.get(f"{cfg['polymarket']['gamma_url']}/sports", timeout=20)
        res["gamma"] = f"HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        res["gamma"] = f"失败：{e}"
    pdc = cfg.get("player_data") or {}
    try:
        from .data.espn import LEAGUE_SLUGS, Espn, events_to_df

        es = Espn(pdc.get("espn_base_url") or "https://site.api.espn.com/apis/site/v2/sports/soccer")
        res["espn"] = {}
        for lg in cfg["leagues"]:
            sb = es.scoreboard(LEAGUE_SLUGS[lg])
            ev = events_to_df(sb, lg)
            res["espn"][lg] = {"league": ((sb.get("leagues") or [{}])[0]).get("name"), "events_today": len(ev),
                               "unmapped_teams": sorted(set(ev.loc[ev["home"].isna(), "home_espn"]) |
                                                        set(ev.loc[ev["away"].isna(), "away_espn"]))}
        res["espn"]["used_for_player_data"] = pdc.get("source", "espn") == "espn"
    except Exception as e:  # noqa: BLE001
        res["espn"] = f"失败：{e}（球员层数据将缺失，只用新闻）"
    afc = cfg["api_football"]
    if afc.get("key"):
        try:
            from .data.api_football import ApiFootball

            af = ApiFootball(afc["key"], afc["base_url"], state_file=Path(cfg["data_dir"]) / "api_football_budget.json")
            raw = af.status()
            st = raw.get("response") or {}
            res["api_football"] = {"enabled": bool(afc.get("enabled")), "errors": raw.get("errors") or None,
                                   "plan": (st.get("subscription") or {}).get("plan") if isinstance(st, dict) else None,
                                   "requests": st.get("requests") if isinstance(st, dict) else None,
                                   "note": "免费版不开放当前赛季（实测 2026-12），默认不用；球员层数据由 ESPN 提供"}
        except Exception as e:  # noqa: BLE001
            res["api_football"] = f"失败：{e}"
    else:
        res["api_football"] = "未配置（默认不用；球员层数据由 ESPN 提供）"
    oc = cfg["odds_api"]
    if oc.get("key"):
        try:  # /sports 接口不消耗额度
            r = requests.get(f"{oc['base_url']}/sports", params={"apiKey": oc["key"]}, timeout=20)
            r.raise_for_status()
            keys = {x.get("key") for x in r.json()}
            res["odds_api"] = {"ligue1": "soccer_france_ligue_one" in keys, "ligue2": "soccer_france_ligue_two" in keys,
                               "remaining_credits": r.headers.get("x-requests-remaining")}
        except Exception as e:  # noqa: BLE001
            res["odds_api"] = f"失败：{e}"
    fdo = cfg.get("football_data_org") or {}
    if fdo.get("token"):
        try:
            from .data.football_data_org import FootballDataOrg

            c = FootballDataOrg(fdo["token"], fdo["base_url"], cache_dir=Path(cfg["data_dir"]) / "cache" / "fdo_check")
            comp = c.competition("FL1")
            res["football_data_org"] = {"competition": comp.get("name"),
                                        "season_start": (comp.get("currentSeason") or {}).get("startDate")}
        except Exception as e:  # noqa: BLE001
            res["football_data_org"] = f"失败：{e}"
    lc = cfg["llm"]
    if lc.get("base_url") and lc.get("model"):
        try:
            from .runner import make_llm

            c = make_llm(cfg)
            c.max_retries = 1
            res["llm"] = {"model": lc["model"], "reply": c.chat_json("Return JSON only.", 'Reply with {"ok": true}'),
                          "tokens_in": c.tokens_in, "tokens_out": c.tokens_out}
        except Exception as e:  # noqa: BLE001
            res["llm"] = f"失败：{e}"
    from .data.news import bing_news_url, fetch_feed, google_news_url

    res["rss"] = {u: len(fetch_feed(u)) for u in cfg["news"]["rss_feeds"]}
    eng = cfg["news"].get("search_engine") or "bing"
    if eng in ("bing", "google"):
        test_url = bing_news_url('"Ligue 1" blessure') if eng == "bing" else google_news_url('"Ligue 1" blessure')
        res[f"news_search_{eng}"] = len(fetch_feed(test_url))
    _print(res)


def cmd_demo(args) -> None:
    from .demo import run_demo

    _print(run_demo(args.dir))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="ligue_poly", description="法甲/法乙 × Polymarket 预测与下注工具")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="生成 config.yaml")
    sub.add_parser("update", help="下载 football-data.co.uk 历史数据")
    sp = sub.add_parser("fit", help="拟合模型并打印球队评分")
    sp.add_argument("--offline", action="store_true", help="不下载，使用本地已有 CSV")
    sp = sub.add_parser("predict", help="给单场比赛定价")
    sp.add_argument("--league", default="F1", choices=["F1", "F2"])
    sp.add_argument("--home", required=True)
    sp.add_argument("--away", required=True)
    sp.add_argument("--odds", help="可选：主,平,客[,大2.5,小2.5] 小数赔率，用作市场锚点")
    sp.add_argument("--offline", action="store_true")
    sp = sub.add_parser("news", help="抓新闻并用大模型抽取事实")
    sp.add_argument("--max", type=int, default=None, help="本次最多处理多少篇")
    sp = sub.add_parser("scan", help="扫描 Polymarket 并输出下注建议（默认不下单）")
    sp.add_argument("--days", type=int, default=3)
    sp.add_argument("--live", action="store_true", help="真实下单（还需配置 polymarket.live_trading: true）")
    sp.add_argument("--yes", action="store_true", help="实盘时不逐笔确认（慎用）")
    sp.add_argument("--offline", action="store_true", help="历史数据不重新下载；博彩参考只用缓存")
    sp = sub.add_parser("watch", help="一直运行：抓新闻 + 扫描，离开球越近越频繁（只出信号、不下单）")
    sp.add_argument("--days", type=int, default=4)
    sp.add_argument("--max", type=int, default=None, help="每轮最多让大模型读多少篇新文章")
    sp.add_argument("--once", action="store_true", help="只跑一轮（给系统的定时任务用）")
    sp.add_argument("--news-minutes", type=float, default=None,
                    help="每轮读新闻的时间上限（分钟）；默认 2 小时内有开球时 5 分钟，否则 12 分钟")
    sp.add_argument("--lineup-wait", type=float, default=0,
                    help="每轮扫描后继续盯首发最多多少分钟（同 lineups 命令；默认 0 = 不盯）")
    sp = sub.add_parser("prematch", help="给定时任务用（每 10 分钟一次）：比赛进入开球前 50 分钟时跑一次 watch --once + 盯首发")
    sp.add_argument("--lead", type=float, default=50, help="开球前多少分钟开始（默认 50）")
    sp.add_argument("--min-lead", type=float, default=10, help="离开球不足多少分钟就不跑了（默认 10）")
    sp.add_argument("--days", type=int, default=3)
    sp.add_argument("--max", type=int, default=20, help="大模型最多读多少篇新文章（默认 20）")
    sp.add_argument("--lineup-wait", type=float, default=35, help="扫描后继续盯首发最多多少分钟（默认 35）")
    sp = sub.add_parser("lineups", help="首发快速通道：即将开球的比赛一出首发就快速重扫（不调大模型）")
    sp.add_argument("--within", type=float, default=75, help="只盯多少分钟内开球的比赛（默认 75）")
    sp.add_argument("--until", type=float, default=10, help="开球前多少分钟停止（默认 10）")
    sp.add_argument("--poll", type=float, default=120, help="每隔多少秒拉一次 ESPN 首发（默认 120）")
    sp.add_argument("--max-wait", type=float, default=55, help="最多等多少分钟（默认 55）")
    sp = sub.add_parser("backtest", help="滚动回测")
    sp.add_argument("--league", default="F1", choices=["F1", "F2"])
    sp.add_argument("--start", default="2024-08-01")
    sp.add_argument("--end", default=None)
    sp.add_argument("--grid", action="store_true", help="网格搜索 ξ、岭惩罚、ω")
    sp.add_argument("--offline", action="store_true")
    sp = sub.add_parser("train", help="训练修正层（统计核心逐周前推 + 梯度提升树，约 3–4 分钟）")
    sp.add_argument("--offline", action="store_true")
    sp = sub.add_parser("evaluate", help="纯模型回测：准确度对比博彩价 + 模拟在 Polymarket 下注（命中率、ROI、CLV）")
    sp.add_argument("--league", choices=["F1", "F2"])
    sp.add_argument("--start", default="2022-08-01")
    sp.add_argument("--offline", action="store_true")
    sp.add_argument("--full", action="store_true",
                    help="完整链路（统计核心逐周前推 + 修正层按赛季前推 + 风格校准 + 红牌混合），结果存 data/eval/<tag>.pkl；"
                         "两个联赛约 5 分钟（核心前推有缓存）")
    sp.add_argument("--tag", default=None, help="--full 的结果名（如 v8）；不给则按时间命名")
    sp.add_argument("--compare", default=None, help="与已保存的结果（tag）逐场配对比较：log loss 差与区间、下注 ROI/CLV 差")
    sp.add_argument("--jobs", type=int, default=1, help="--full 时统计核心前推的并行进程数（两个联赛最多 2）")
    sp.add_argument("--no-cache", action="store_true", help="--full 时不用统计核心前推的缓存（data/eval/cache/）")
    sp = sub.add_parser("research-players", help="用真实首发回测阵容层并给出 κ 建议")
    sp.add_argument("--league", choices=["F1", "F2"])
    sp.add_argument("--start", default="2025-09-20")
    sp.add_argument("--offline", action="store_true")
    sp = sub.add_parser("calibrate", help="前向测试打分：各版本预测与信号对比赛果和收盘赔率")
    sp.add_argument("--min-matches", type=int, default=60)
    sp.add_argument("--offline", action="store_true")
    sp.add_argument("--policy", choices=["last", "first", "all"], default="last",
                    help="信号入场口径：last = 开球前最后一次扫描（默认）；first = 首次通过；all = 每次扫描都算（旧口径）")
    sp = sub.add_parser("ledger", help="前向账本：三种入场口径、Polymarket 收盘价归档、结算、flag/tier 视图与挂单模拟")
    sp.add_argument("--settle", action="store_true",
                    help="先记录新开赛的入场、归档分钟价（--offline 时跳过）并结算，再出报表；不加 = 只出报表")
    sp.add_argument("--since", default=None, help="只看这一天（YYYY-MM-DD，巴黎时间开球日）以后的比赛")
    sp.add_argument("--policy", choices=["last", "first", "confirm2"], default=None, help="只看一种入场口径（默认三种都列）")
    sp.add_argument("--sample", default=SAMPLE_ID, help=f"只看哪份样本（默认当前的 {SAMPLE_ID}；all = 全部，含改版前的旧记录）")
    sp.add_argument("--json", action="store_true", help="输出 JSON")
    sp.add_argument("--offline", action="store_true", help="不请求 Polymarket：收盘价只用开球前最后一次扫描的中间价")
    sp.add_argument("--max-requests", type=int, default=None, help="本次最多请求多少个份额的价格历史（默认 ledger.max_requests）")
    sub.add_parser("check", help="检查网络、key、地区限制与 RSS")
    sp = sub.add_parser("demo", help="离线演示（合成数据）")
    sp.add_argument("--dir", default="./data_demo")
    args = p.parse_args(argv)

    from .logs import setup_logging

    cfg_path = Path(args.config)
    if args.cmd in ("init", "demo"):
        setup_logging(args.verbose, None, args.cmd)
        return cmd_init(args, cfg_path) if args.cmd == "init" else cmd_demo(args)
    from .config import load_config

    cfg = load_config(cfg_path)
    # stderr 按 -v；同时写 data/logs/ligue_poly_YYYYMMDD.log（INFO 级，每行带 run_id）
    setup_logging(args.verbose, cfg["data_dir"], args.cmd)
    handlers = {"update": lambda: cmd_update(cfg), "fit": lambda: cmd_fit(cfg, args),
                "predict": lambda: cmd_predict(cfg, args), "news": lambda: cmd_news(cfg, args),
                "scan": lambda: cmd_scan(cfg, args), "watch": lambda: cmd_watch(cfg, args),
                "backtest": lambda: cmd_backtest(cfg, args),
                "check": lambda: cmd_check(cfg), "research-players": lambda: cmd_research_players(cfg, args),
                "calibrate": lambda: cmd_calibrate(cfg, args), "train": lambda: cmd_train(cfg, args),
                "evaluate": lambda: cmd_evaluate(cfg, args), "ledger": lambda: cmd_ledger(cfg, args),
                "lineups": lambda: cmd_lineups(cfg, args), "prematch": lambda: cmd_prematch(cfg, args)}
    handlers[args.cmd]()


if __name__ == "__main__":
    main(sys.argv[1:])
