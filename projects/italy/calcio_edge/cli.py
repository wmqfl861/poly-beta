"""命令行入口。

  python -m calcio_edge.cli fetch    --seasons 1920-2627 --out data/raw
  python -m calcio_edge.cli backtest --data data/raw --start 2022-08-01 --calib-end 2023-08-01 --out reports/backtest
  python -m calcio_edge.cli tune     --data data/raw --start 2022-08-01 --end 2023-08-01 --out reports/tune.csv
  python -m calcio_edge.cli news     --days 3 --out data/availability.csv
  python -m calcio_edge.cli scan     --data data/raw --availability data/availability.csv --bankroll 1000
  python -m calcio_edge.cli scan     --market-only   # 不用历史数据，只拿 Pinnacle 给 Polymarket 定价

API key 放在环境变量或当前目录的 .env 文件里（ODDS_API_KEY、API_FOOTBALL_KEY、ZHIPU_API_KEY…）。
scan 只记录信号，不下单。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_dotenv(path: str | None = None) -> None:
    """读 .env：先当前目录，再项目根目录（不管从哪里运行都能找到包里的 .env）。已有的环境变量不覆盖，空值跳过。"""
    if os.getenv("CALCIO_EDGE_NO_DOTENV"):  # 测试时不读真实 key
        return
    paths = [Path(path)] if path else [Path.cwd() / ".env", Path(__file__).resolve().parents[1] / ".env"]
    for p in dict.fromkeys(q.resolve() for q in paths):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.split(" #")[0].strip().strip('"').strip("'")
                if v:
                    os.environ.setdefault(k.strip(), v)


def cmd_fetch(a) -> None:
    from .data.history import download_seasons, season_codes

    files = download_seasons(season_codes(a.seasons), a.out)
    print(f"已保存 {len(files)} 个文件到 {a.out}")


def _history(a, fit_until=None):
    from .data.history import add_market_implied, add_proxy_xg, load_history

    df = load_history(a.data)
    df, coefs = add_proxy_xg(df, fit_until=fit_until)
    df = add_market_implied(df, Path(getattr(a, "cache", "data/cache")) / "market_implied.csv")
    src = df["xg_src"].value_counts().to_dict()
    print(f"读入 {len(df)} 场比赛（{df.date.min().date()} 至 {df.date.max().date()}），xG 来源 {src}")
    return df


KIND_NAMES = ("1x2", "total", "btts", "spread", "team_total")


# 挑剔规则（2026-12-08 起的默认）：开赛前 2 小时左右、不做大小球、门槛 4%、只做模型胜率 30%–70% 的注、优势上限 12%、
# 加比分形状修正。两季回测 +503（上季 +148、本季 +355），统计上仍不显著，见 reports/param_search/report.md
POST_LINEUP_WINDOW = "0.15,0.95"  # 开球前 9–57 分钟：官方首发（开球前约 1 小时公布）出来之后
SELECTIVE = {"kinds": "1x2,btts,spread,team_total", "prob_band": "0.30,0.70", "edge": 0.04, "act_window": "1,3"}

# 规则代际开关（审核报告 reports/review/review_plan.md，启用方法见 reports/review/v2_activation.md）。
#   "v1"（默认）：和 2026-12-14 之前一样下单，规则名“挑剔规则”“挑剔规则+新闻”……
#   "v2"：单场 / 未结算合计上限跨轮次、按规则族共享预算，同一盘口及其反方向不重复下单；给用户的推荐只有挂单，
#         吃单改成每注 5 美元的内部对照；仓位降档（单盘口 1%、单场 2%、未结算合计 6%）；挂单也受优势上限约束、
#         不到最小下单量不下；AI 新闻只用主力模型、球员归队校验、单场调整截到 ±0.06、近 6 小时至多 3 次取中位数；
#         首发后那一轮没确认官方首发的比赛不下单；之前的挂单按新的公允价不够便宜了就撤单（只撤不改价）。
#         账本里的规则名都带“v2”（挑剔规则v2+新闻……），和旧记录分开统计。
# 启用 v2 只需要把这一行改成 "v2"。
RULE_GEN = "v2"
V2 = {"max_per_market": 0.01, "max_per_match": 0.02, "max_total_frac": 0.06, "taker_stake": 5.0,
      "news_clip": 0.06, "news_flag": 0.04, "median_hours": 6.0, "median_n": 3}
TAKER_CONTROL = "·吃单对照"


def _kinds(text: str | None) -> tuple | None:
    """'1x2,btts' → ('1x2', 'btts')：只做这些盘口；'all' = 全部。"""
    if not text or text.strip().lower() == "all":
        return None
    ks = tuple(k.strip() for k in text.split(",") if k.strip())
    bad = [k for k in ks if k not in KIND_NAMES]
    if bad:
        raise SystemExit(f"--kinds 只能是 {','.join(KIND_NAMES)} 里的，收到 {','.join(bad)}")
    return ks


def _window(text: str | None) -> tuple[float, float] | None:
    """'1,3' → (1.0, 3.0)：只对离开球 1–3 小时的比赛下单；'all' = 不限。"""
    if not text or text.strip().lower() == "all":
        return None
    lo, hi = (float(x) for x in text.split(","))
    if not 0.0 <= lo < hi:
        raise SystemExit(f"--act-window 要写成 下限,上限（小时），收到 {text}")
    return lo, hi


def _band(text: str | None) -> tuple[float, float] | None:
    """'0.35,0.65' → (0.35, 0.65)：只做模型算出的胜率在这个区间里的注。"""
    if not text or text.strip().lower() == "all":
        return None
    lo, hi = (float(x) for x in text.split(","))
    if not 0.0 <= lo < hi <= 1.0:
        raise SystemExit(f"--prob-band 要写成 下限,上限（0–1 之间），收到 {text}")
    return lo, hi


# scan / pm-backtest / calibrate 的模型默认参数（2026-12 诊断后）
MODEL_DEFAULTS = {"half_life": 60.0, "xg_weight": 0.7, "prior_sd": 1.2, "mkt_weight": 0.8,
                  "level_half_life": 45.0, "level_source": "goals"}


def _fit_params(a, stretch: dict | None = None):
    from .backtest.real import FitParams

    return FitParams(a.half_life, a.xg_weight, a.prior_sd, a.level_half_life, a.mkt_weight,
                     getattr(a, "level_source", "target") == "goals", stretch or None)


def cmd_backtest(a) -> None:
    from .backtest.real import FitParams, run_backtest, write_report

    df = _history(a, fit_until=a.start)
    fit = _fit_params(a)
    res = run_backtest(df, a.start, a.calib_end, a.end, fit, a.refit_days, a.edge_min, a.edge_max)
    path = write_report(res, a.out)
    print(res["eval_adj"].to_string(index=False))
    print(f"\n报告：{path}")


def cmd_tune(a) -> None:
    from .backtest.real import tune

    df = _history(a, fit_until=a.start)
    grid = {"half_life_days": [60, 120, 240], "xg_weight": [0.4, 0.7], "prior_sd": [0.6, 1.2],
            "mkt_weight": [0.0, 0.5, 0.8, 1.0]}
    res = tune(df, a.start, a.end, grid, a.refit_days)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    print(res.head(10).to_string(index=False))
    print(f"\n全部结果：{a.out}")


def cmd_scan(a) -> None:
    from .backtest import calibrate as calib_mod
    from .backtest import combo as combo_mod
    from .data import odds_api, polymarket
    from .live.scanner import LeagueRules, ScanConfig, append_log, scan

    pricing = "market" if a.market_only else ("model" if a.no_odds else a.pricing)
    # 模型后处理参数：默认读 calibrate / pm-backtest 写的滚动校准结果；命令行显式给了就用命令行的
    stretch, theta, tilt = {}, {"serie_a": 0.025, "serie_b": 0.045}, {}
    shrink = {"serie_a": 0.85, "serie_b": 0.45}
    cal = None if a.no_calib or pricing == "market" else calib_mod.load(a.calib)
    if cal:
        for lg, prm in cal.items():
            if prm:
                stretch[lg], theta[lg], shrink[lg] = prm["beta"], prm["theta"], prm["k"]
                if prm.get("tilt") and not a.no_tilt:
                    tilt[lg] = prm["tilt"]
        print("模型校准（" + a.calib + "）：" + "；".join(
            f"{lg} β {p_['beta']:+.2f} k {p_['k']:.2f} θ {p_['theta']:+.3f}"
            + (f"，比分形状 0-0 {p_['tilt']['c00']:+.2f} 平局 {p_['tilt']['cd']:+.2f}/{p_['tilt']['cdc']:+.2f} 一球差 {p_['tilt']['c1']:+.2f}"
               if p_.get("tilt") and not a.no_tilt else "")
            for lg, p_ in cal.items() if p_))
    elif pricing != "market":
        print(f"没有找到校准文件 {a.calib}（先运行 calibrate），用旧的固定 θ / k、不做强弱拉伸")
    for lg, v in (("serie_a", a.theta_a), ("serie_b", a.theta_b)):
        if v is not None:
            theta[lg] = v
    for lg, v in (("serie_a", a.shrink_a), ("serie_b", a.shrink_b)):
        if v is not None:
            shrink[lg] = v
    combo = None
    if pricing == "combo":
        combo = combo_mod.load(a.combo)
        if not combo:
            sys.exit(f"--pricing combo 需要融合系数 {a.combo}：先运行 pm-backtest（会顺便拟合并保存），或改用 --pricing model")
    edge_a = a.edge_a if a.edge_a is not None else (0.02 if pricing == "combo" else SELECTIVE["edge"])
    edge_b = a.edge_b if a.edge_b is not None else (0.02 if pricing == "combo" else SELECTIVE["edge"])
    df = None if pricing == "market" else _history(a)
    if df is not None:
        _print_freshness(df, a.calib if cal else None)
    # 两个时间：t_start 用来列赛事、算新闻范围；读完新闻和订单簿之后再取一次（now），当作扫描 / 记录时间，
    # 保证记录时间不早于订单簿快照（以前用开始时的时间，挂单成交窗口会开得过早）
    t_start = pd.Timestamp.now(tz="UTC").tz_convert(None)
    leagues = [lg for lg in ("serie_a", "serie_b") if lg in a.leagues]
    series = polymarket.series_ids()
    if a.series_a:
        series["serie_a"] = a.series_a
    if a.series_b:
        series["serie_b"] = a.series_b
    pm_events = {}
    for lg in leagues:
        if lg not in series:
            print(f"没找到 {lg} 的 Polymarket series id，可用 --series-a / --series-b 指定")
            continue
        pm_events[lg] = polymarket.list_events(series_id=series[lg], end_date_min=t_start,
                                               end_date_max=t_start + pd.Timedelta(days=a.days_ahead))
        print(f"{lg}: Polymarket 赛事 {len(pm_events[lg])} 个（含 More Markets 和附属赛事）")
    odds = {}
    if pricing in ("market", "blend"):
        key = os.getenv("ODDS_API_KEY")
        if not key:
            sys.exit(f"--pricing {pricing} 需要 ODDS_API_KEY")
        for lg in leagues:
            odds[lg], usage = odds_api.fetch_odds(lg, key)
            print(f"{lg}: The Odds API 赛事 {len(odds[lg])} 个，剩余额度 {usage.get('x-requests-remaining')}")
    elif pricing == "combo":
        print(f"定价：模型 × Polymarket 中间价融合（系数 {a.combo}，按盘口类型从历史 Polymarket 价格拟合）；不读博彩赔率")
    else:
        print("定价：只用自己的模型（+ 新闻调整），和 Polymarket 的卖价比较；不读博彩赔率")
    if not a.availability and not a.no_news and pricing != "market":
        # 默认先让 AI 读新闻量化，再定价推荐（2026-12-10 用户要求）：只量化可能下单的比赛
        kos = [polymarket.event_kickoff(e) for evs in pm_events.values() for e in evs]
        hrs, n_scope = _news_scope(kos, t_start, _window(a.act_window), a.days_ahead)
        if n_scope:
            print(f"\n—— 先让 AI 读新闻并量化（{n_scope} 场，{hrs:g} 小时内开球）——")
            st = _run_news(a.news_out, hrs, official=False)
            if st == NEWS_OK:
                a.availability = a.news_out
            else:
                print("这次没有新闻调整，只记内部对照（不带“+新闻”的规则）")
            print()
    adjust = None
    if a.availability:
        if pricing == "market":
            print("提示：market 模式不使用阵容调整（博彩价格已包含公开伤停）")
        else:
            adjust = _read_availability(a.availability, getattr(a, "availability_max_age_min", None))
    v2 = gen_of() == "v2"
    ma, mm, mb, mmb = 0.03, 0.06, 0.015, 0.03
    if v2:  # 仓位降档（P2-3）：单盘口 1%、单场 2%（两个联赛一样），未结算合计 6%
        ma = mb = V2["max_per_market"]
        mm = mmb = V2["max_per_match"]
    rules = {"serie_a": LeagueRules(edge_min=edge_a, max_per_market=ma, max_per_match=mm, allow_taker=not v2),
             "serie_b": LeagueRules(edge_min=edge_b, max_per_market=mb, max_per_match=mmb,
                                    allow_taker=not a.maker_only_b and not v2)}
    cfg = ScanConfig(bankroll=a.bankroll, w_model=a.w_model if pricing == "blend" else 0.0, days_ahead=a.days_ahead,
                     rules=rules, model_only_extra_edge=0.0 if pricing in ("model", "combo") else 0.02,
                     draw_theta=theta, total_shrink=shrink, combo=combo, edge_max=a.edge_max, tilt=tilt,
                     **({"fair_band": _band(a.prob_band)} if _band(a.prob_band) else {}),
                     kinds=_kinds(a.kinds), act_hours=_window(a.act_window),
                     **({"max_total_frac": V2["max_total_frac"], "maker_edge_cap": True, "min_shares": True,
                         "require_official": bool(getattr(a, "require_official", False))} if v2 else {}))
    book_fn = None
    if not a.gamma_quotes:
        evs = [e for ev in pm_events.values() for e in ev]
        only = _window_events(evs, t_start, _window(a.act_window)) if getattr(a, "books", "all") == "window" else None
        book_fn = polymarket.prefetched_book_fn(evs, only_events=only)
        if only is not None:
            print(f"订单簿：只读下单时段内 {len(only)} 个赛事的 CLOB 订单簿（{getattr(book_fn, 'n_clob', '?')} 个 token），"
                  "其余比赛用 Gamma 的买一卖一（只记录，不下单）")
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    news_label = _rule_label(a, pricing, edge_a, edge_b, tilt, news=True)
    plain_label = _rule_label(a, pricing, edge_a, edge_b, tilt, news=False)
    led0 = None
    if v2 and not a.no_ledger:
        from dataclasses import replace as _replace

        from .live import paper

        led0 = paper.load(a.ledger)

        def with_budget(c, label):  # 同一规则族已占用的单场金额、已持有的盘口、未结算合计（跨轮次）
            com, held, tot = paper.open_exposure(led0, paper.rule_family(label))
            return _replace(c, committed=com, held=held, open_total=tot)

        cfg = with_budget(cfg, news_label if adjust is not None else plain_label)
    sig = scan(df, pm_events, book_fn, odds, cfg, _fit_params(a, stretch), now=now, adjust=adjust)
    if sig.empty:
        print("没有可定价的盘口")
        return
    act = sig[sig["动作"] != "观望"]
    rule = []
    if _kinds(a.kinds):
        cn = {"1x2": "胜平负", "total": "大小球", "btts": "双方进球", "spread": "让球", "team_total": "单队进球"}
        rule.append("只做" + "、".join(cn.get(k, k) for k in _kinds(a.kinds)))
    if _band(a.prob_band):
        rule.append("模型胜率 {:.0%}–{:.0%}".format(*_band(a.prob_band)))
    rule.append(f"门槛 意甲 {edge_a:.0%} / 意乙 {edge_b:.0%}、优势上限 {a.edge_max:.0%}")
    win = _window(a.act_window)
    if win is not None:
        hrs = (pd.to_datetime(sig["开球"]) - pd.Timestamp(now)).dt.total_seconds() / 3600
        games = sig.assign(h=hrs).drop_duplicates(["主队", "客队"])
        inside = int(((games["h"] >= win[0]) & (games["h"] <= win[1])).sum())
        rule.append(f"只对开赛前 {win[0]:g}–{win[1]:g} 小时的比赛下单（这次 {inside} 场在时段内，另外 {len(games) - inside} 场只记录）")
    if v2:
        rule.append("第二代规则：只推荐挂单（吃单是每注 5 美元的内部对照），单盘口 1% / 单场 2% / 未结算合计 6%，跨轮次合并")
    print("规则：" + "；".join(rule) + ("；加比分形状修正" if tilt else ""))
    has_news = _has_news(sig) if adjust is not None else pd.Series(False, index=sig.index)
    if adjust is not None:
        _print_recommendations(act[has_news.loc[act.index]], pricing, True)
        other = act[~has_news.loc[act.index]]
        if len(other):
            print(f"\n（这些比赛没有新闻结果：下面 {len(other)} 个信号只记内部对照“{plain_label}”，不作推荐）")
            _print_recommendations(other, pricing, False, header=False)
    else:
        if pricing != "market":
            print(f"（这次没有加新闻：下面的信号只记内部对照“{plain_label}”，不作推荐）")
        _print_recommendations(act, pricing, False)
    print(f"\n信号已追加到 {append_log(sig, a.log)}（纸面交易，未下单）")
    if not a.no_ledger:
        from .live import paper

        fam = v2  # v2：同一规则族里同一盘口（任一方向）不重复记
        if adjust is not None:
            # 按场分：有新闻调整的比赛记“+新闻”规则；这一场没有新闻（AI 没量化到 / 量化失败）的记不带“+新闻”的规则
            n_new, n_skip = paper.record(sig[has_news], a.ledger, news_label, family_dedupe=fam)
            print(f"模拟交易账本（{news_label}）：新记 {n_new} 笔" + (f"，{n_skip} 笔之前已记过" if n_skip else "")
                  + f"；{a.ledger}，赛后运行 paper-settle 结算")
            if not v2 and (~has_news).any():
                m0, k0 = paper.record(sig[~has_news], a.ledger, plain_label)
                if m0 or k0:
                    print(f"没有新闻结果的比赛记成“{plain_label}”：新记 {m0} 笔" + (f"，{k0} 笔之前已记过" if k0 else ""))
        else:
            n_new, n_skip = paper.record(sig, a.ledger, plain_label, family_dedupe=fam)
            print(f"模拟交易账本（{plain_label}，没有新闻，只作内部对照）：新记 {n_new} 笔"
                  + (f"，{n_skip} 笔之前已记过" if n_skip else "") + f"；{a.ledger}，赛后运行 paper-settle 结算")
        sig0 = None
        if adjust is not None and (a.shadow_no_news or v2):
            # 对照组：同一时刻、同样的盘口报价，只是不加新闻调整，记成不带“+新闻”的规则，评估时看新闻到底有没有用
            cfg0 = with_budget(cfg, plain_label) if v2 else cfg
            sig0 = scan(df, pm_events, book_fn, odds, cfg0, _fit_params(a, stretch), now=now, adjust=None)
            n0, s0 = paper.record(sig0, a.ledger, plain_label, family_dedupe=fam) if not sig0.empty else (0, 0)
            act0 = sig0[sig0["动作"] != "观望"] if not sig0.empty else sig0
            print(f"内部对照（{plain_label}，不加新闻，只记账本、不作推荐）：{len(act0)} 个信号，新记 {n0} 笔"
                  + (f"，{s0} 笔之前已记过" if s0 else ""))
        if v2:
            # 撤单（P2-6）：同一规则族里之前挂的单，按这次扫描的公允价已经不够便宜（公允价 − 门槛 < 挂单价）就撤，
            # 成交只算到撤单为止。撤单前成交过的，这个盘口仍算持有；一份都没成交的释放占用，下一轮可以重新挂
            thr = {lg: r_.edge_min for lg, r_ in rules.items()}
            done_c = 0
            for lab, s_ in ((news_label if adjust is not None else plain_label, sig[has_news] if adjust is not None else sig),
                            (plain_label, sig0 if adjust is not None else None)):
                if s_ is None or s_.empty:
                    continue
                keys = paper.stale_makers(paper.load(a.ledger), s_, paper.rule_family(lab), thr, now)
                done_c += paper.mark_cancelled(a.ledger, keys, now)
            if done_c:
                print(f"撤单：{done_c} 张之前的挂单按这次的公允价已经不够便宜，记了撤单时间（成交只算到撤单为止）")
        if v2 and adjust is not None:
            # 吃单对照（P2-1）：同样的新闻调整，只吃单、每注固定 5 美元，单独一个规则族（继续攒吃单的收盘线价值样本）
            tlabel = _rule_label(a, pricing, edge_a, edge_b, tilt, news=True, taker_control=True)
            trules = {lg: LeagueRules(r_.edge_min, r_.max_per_market, r_.max_per_match, True) for lg, r_ in rules.items()}
            cfg_t = with_budget(_replace(cfg, rules=trules, makers=False, taker_fixed_stake=V2["taker_stake"]), tlabel)
            sig_t = scan(df, pm_events, book_fn, odds, cfg_t, _fit_params(a, stretch), now=now, adjust=adjust)
            sig_t = sig_t[_has_news(sig_t)] if not sig_t.empty else sig_t
            nt, st_ = paper.record(sig_t, a.ledger, tlabel, family_dedupe=True) if not sig_t.empty else (0, 0)
            print(f"吃单对照（{tlabel}，每注 {V2['taker_stake']:g} 美元，只记账本、不作推荐）：新记 {nt} 笔"
                  + (f"，{st_} 笔之前已记过" if st_ else ""))


def _has_news(sig: pd.DataFrame) -> pd.Series:
    """这一行的比赛用上了 AI 新闻调整（阵容调整一栏有值，且不是“市场已消化，未加”）。"""
    col = sig["阵容调整"].fillna("").astype(str) if "阵容调整" in sig else pd.Series("", index=sig.index)
    return (col.str.len() > 0) & ~col.str.contains("未加")


def _read_availability(path: str, max_age_min: float | None) -> pd.DataFrame | None:
    """读 news 写的阵容调整表。max_age_min 给了（paper-run 传 90）时，文件比这更旧就当作没有（不用上一轮留下的旧结果）。"""
    p = Path(path)
    if not p.exists():
        print(f"阵容调整文件 {path} 不存在，这次不加新闻")
        return None
    if max_age_min is not None:
        import time as _time

        age = (_time.time() - p.stat().st_mtime) / 60  # 不要用 pd.Timestamp.now().timestamp()：不带时区时按 UTC 算，差 8 小时
        if age > max_age_min:
            print(f"阵容调整文件 {path} 是 {age:.0f} 分钟前写的（超过 {max_age_min:g} 分钟），当作没有新闻")
            return None
    try:
        adjust = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        adjust = pd.DataFrame(columns=AVAIL_COLS)
    n_bad = int((adjust["news_ok"].astype(str).str.lower() == "false").sum()) if "news_ok" in adjust else 0
    print(f"阵容调整：{path}（{len(adjust)} 场" + (f"，其中 {n_bad} 场有一队量化失败、按没有新闻处理" if n_bad else "") + "）")
    return adjust


def _window_events(events: list[dict], t0: pd.Timestamp, win: tuple | None, margin_h: float = 0.25) -> list[dict]:
    """scan --books window：下单时段内（前后各放宽 15 分钟，读订单簿要几分钟）的赛事；不限时段时就是全部赛事。"""
    from .data import polymarket

    if win is None:
        return list(events)
    out = []
    for e in events:
        k = polymarket.event_kickoff(e)
        if k is None or polymarket.is_side_event(e):  # 角球、球员道具等附属赛事不定价，不用读它们的订单簿
            continue
        h = (k - t0).total_seconds() / 3600
        if win[0] - margin_h <= h <= win[1] + margin_h:
            out.append(e)
    return out


def _print_recommendations(act: pd.DataFrame, pricing: str, news: bool, header: bool = True) -> None:
    """打印推荐：加“每 1 美元预期回报”（= 优势 / 含费成本），按它从大到小排；队名用中文（只用于显示）。"""
    from .data.teams_cn import cn, cn_label

    if act.empty:
        if header:
            print("暂无达到门槛的机会")
        return
    t = act.copy()
    t["每1美元预期回报"] = t["优势"] / t["含费成本"]
    t = t.sort_values("每1美元预期回报", ascending=False, kind="stable")
    t["盘口"] = [cn_label(m, h, w) for m, h, w in zip(t["盘口"], t["主队"], t["客队"])]
    t["主队"], t["客队"] = t["主队"].map(cn), t["客队"].map(cn)
    t["联赛"] = t["联赛"].map({"serie_a": "意甲", "serie_b": "意乙"}).fillna(t["联赛"])
    cols = ["联赛", "主队", "客队", "盘口", "方向"] + (["模型价", "PM中间价"] if pricing == "combo" else []) + \
        ["公允价", "买一", "卖一", "优势", "每1美元预期回报", "动作", "挂单价", "建议金额"]
    if news:
        t["新闻调整"] = t["阵容调整"].fillna("").replace("", "无新闻")  # 主/客进球率的对数变化
        cols.append("新闻调整")
    if header:
        print("（“优势”“每1美元预期回报”是模型口径：回测里实际只兑现了约四分之一，而且区间包含 0；"
              "挂单的预期回报要成交了才有）")
    print(t[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def _print_freshness(df: pd.DataFrame, calib_path: str | None) -> None:
    """扫描开始时打印数据新鲜度：赛果截至哪天（分联赛）、校准是哪天的（P1-4）。"""
    try:
        last = df.groupby("league")["date"].max() if "league" in df else pd.Series({"全部": df["date"].max()})
        txt = "、".join(f"{ {'serie_a': '意甲', 'serie_b': '意乙'}.get(k, k)} {pd.Timestamp(v):%m-%d}" for k, v in last.items())
        cal_t = ""
        if calib_path and Path(calib_path).exists():
            import json as _json

            meta = _json.loads(Path(calib_path).read_text("utf-8"))
            cal_t = f"；校准 {str(meta.get('生成时间', ''))[:16] or '时间未知'}"
        print(f"数据：赛果截至 {txt}{cal_t}")
    except Exception:  # noqa: BLE001 —— 只是提示
        pass


def gen_of(gen: str | None = None) -> str:
    """当前规则代际（"v1" / "v2"）：参数给了用参数，否则读 RULE_GEN。"""
    return str(gen or RULE_GEN).lower()


def _rule_label(a, pricing: str, edge_a: float, edge_b: float, tilt, news: bool = False, gen: str | None = None,
                taker_control: bool = False) -> str:
    """账本里“规则”一栏：默认设置就是“挑剔规则”（加了 AI 新闻调整是“挑剔规则+新闻”，首发公布后那一轮再加“·首发后”），
    改过参数的写明改了什么，评估时可以分开统计。第二代规则（RULE_GEN = "v2"）统一在这里加“v2”：
    挑剔规则v2+新闻、挑剔规则v2、挑剔规则v2+新闻·首发后、挑剔规则v2+新闻·不限时段、挑剔规则v2+新闻·吃单对照……"""
    win = _window(a.act_window)
    selective = (pricing == "model" and _kinds(a.kinds) == _kinds(SELECTIVE["kinds"])
                 and _band(a.prob_band) == _band(SELECTIVE["prob_band"]) and abs(edge_a - SELECTIVE["edge"]) < 1e-9
                 and abs(edge_b - SELECTIVE["edge"]) < 1e-9 and abs(a.edge_max - 0.12) < 1e-9 and bool(tilt)
                 and not a.maker_only_b)
    when = ("不限时段" if win is None else "首发后" if win == _window(POST_LINEUP_WINDOW)
            else f"开赛前{win[0]:g}-{win[1]:g}小时")
    gen = "v2" if gen_of(gen) == "v2" else ""
    if selective:
        base = "挑剔规则" + gen + ("+新闻" if news else "") + (TAKER_CONTROL if taker_control else "")
        return base if win == _window(SELECTIVE["act_window"]) else base + "·" + when
    parts = [f"定价{pricing}", f"门槛{edge_a:.0%}/{edge_b:.0%}", f"上限{a.edge_max:.0%}"] + (["新闻"] if news else [])
    if gen:
        parts.insert(0, "v2")
    if taker_control:
        parts.append("吃单对照")
    if _band(a.prob_band):
        parts.append("胜率{:.0%}-{:.0%}".format(*_band(a.prob_band)))
    if _kinds(a.kinds):
        parts.append("+".join(_kinds(a.kinds)))
    parts.append(when)
    if not tilt:
        parts.append("无比分修正")
    if a.maker_only_b:
        parts.append("意乙只挂单")
    return "自定义：" + "，".join(parts)


def _refresh_data_step(a, history_names=None) -> str:
    """P1-4：结算前看看要不要自动更新赛果数据（受保护：失败只打印，不影响结算）。"""
    from .live.refresh import maybe_refresh_data

    try:
        kos = []
        fx = _load_fixtures(getattr(a, "fixtures", None))
        if fx is not None and not fx.empty:
            kos = list(pd.to_datetime(fx["开球"]))
        else:
            up = None
            try:
                from .live import paper

                up = paper.upcoming_windows(a.log)
            except Exception:  # noqa: BLE001
                up = None
            if up is not None and not up.empty:
                kos = list(up["开球"])
        calib = getattr(a, "calib", "data/calibration.json")
        return maybe_refresh_data(a.data, calib, kickoffs=kos,
                                  run_calibrate=lambda: main(["calibrate", "--data", a.data, "--out", calib]))
    except Exception as e:  # noqa: BLE001
        msg = f"数据自动更新出错（{type(e).__name__}: {mask_secrets(e)}），不影响结算"
        print(msg)
        return msg


def cmd_paper_settle(a) -> dict:
    from .live import paper

    info = {"结算笔数": 0}
    if not getattr(a, "no_refresh", False):
        info["数据更新"] = _refresh_data_step(a)
    history = None
    try:
        from .data.history import load_history

        history = load_history(a.data)
    except Exception:  # noqa: BLE001 —— 比分优先用 Polymarket 的，本地历史只是后备
        pass
    led = paper.settle(a.ledger, history=history, redo=getattr(a, "redo", False))
    info["结算笔数"] = int(led.attrs.get("n_settled", 0))
    audit = None
    try:
        # 按修正口径重算旧挂单（只写审计表，不改账本）；按比分结算的行等 Polymarket 正式结算后再核对一次
        audit = paper.audit_fills(led)
        paper.write_audit(audit, a.out)
        chk = paper.verify_results(led, a.out)
        if len(chk) and not chk["一致"].all():
            print(f"注意：{int((~chk['一致']).sum())} 笔按比分结算的记录和 Polymarket 正式结算不一致，见 {a.out}/result_check.csv")
    except Exception as e:  # noqa: BLE001 —— 审计出错不影响结算和报告
        print(f"成交口径审计 / 赛果复核出错（{type(e).__name__}: {mask_secrets(e)}），跳过")
    print(f"评估报告：{paper.report(led, a.out, audit=audit)}")
    done = led[led["状态"] == "已结算"]
    if len(done):
        main_rule = done[done["规则"].isin(paper.MAIN_RULES)]
        if len(main_rule):
            for rule, g in main_rule.groupby("规则"):
                stake = (g["份数"].astype(float) * g["成交比例"].astype(float) * g["单价"].astype(float)).sum()
                pnl = g["盈亏"].astype(float).sum()
                print(f"主线（{rule}）已结算 {len(g)} 笔：下注 {stake:.1f}，盈亏 {pnl:+.1f}（{100 * pnl / stake:+.1f}%）")
        print(f"全部规则共已结算 {len(done)} 笔（几套规则常买同一个盘口，不能相加；去重口径见报告）")
    pend = led[led["状态"].isin(paper.OPEN)]
    if len(pend):
        print(f"还没结算 {len(pend)} 笔（开球 2.5 小时后才结算）")
    up = paper.upcoming_windows(a.log, fixtures=_load_fixtures(getattr(a, "fixtures", None)))
    if not up.empty:
        bj = pd.Timedelta(hours=8)
        soon = up[up["开球"] <= pd.Timestamp.now(tz="UTC").tz_convert(None) + pd.Timedelta(hours=48)]
        print("接下来 48 小时的下单时段（北京时间，开赛前 1–3 小时内运行 scan 或 paper-run）：" if len(soon) else
              f"48 小时内没有比赛；下一场 {up['主队'].iloc[0]} vs {up['客队'].iloc[0]}，开球 {up['开球'].iloc[0] + bj:%m-%d %H:%M}")
        for r in soon.itertuples():
            print(f"  {r.主队} vs {r.客队}  开球 {r.开球 + bj:%m-%d %H:%M}  扫描 {r.时段开始 + bj:%m-%d %H:%M}–{r.时段结束 + bj:%H:%M}")
        if len(up) > len(soon):
            print(f"  （之后还有 {len(up) - len(soon)} 场）")
    return info


FIXTURES = "data/cache/fixtures.json"


def _load_fixtures(path: str | None) -> pd.DataFrame | None:
    """paper-run 每轮从 Gamma 取的未来赛程（data/cache/fixtures.json）；没有或太旧（超过 12 小时）返回 None。"""
    if not path or not Path(path).exists():
        return None
    try:
        import json as _json

        j = _json.loads(Path(path).read_text("utf-8"))
        if pd.Timestamp.now(tz="UTC").tz_convert(None) - pd.Timestamp(j["生成时间"]) > pd.Timedelta(hours=12):
            return None
        fx = pd.DataFrame(j["比赛"])
        if fx.empty:
            return fx
        fx["开球"] = pd.to_datetime(fx["开球"])
        return fx
    except Exception:  # noqa: BLE001
        return None


def fetch_fixtures(path: str, data_dir: str = "data/raw", days: int = 7, list_events=None) -> pd.DataFrame | None:
    """P1-5：用 Gamma 取未来 days 天的赛程（主赛事，不含 More Markets / 角球等附属赛事），存到 path。取不到返回 None。
    队名按历史数据的规范名映射（和信号日志一致），映射不上的保留 Polymarket 的写法。"""
    import json as _json

    from .data import polymarket
    from .data.teams import TeamMapper

    list_events = list_events or polymarket.list_events
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    try:
        from .data.history import load_history

        h = load_history(data_dir)
        mapper = TeamMapper(set(h["home"]) | set(h["away"]))
    except Exception:  # noqa: BLE001
        mapper = None
    rows, ok = [], False
    series = polymarket.series_ids(log=None)
    for lg in ("serie_a", "serie_b"):
        try:
            evs = list_events(series_id=series[lg], end_date_min=now, end_date_max=now + pd.Timedelta(days=days))
            ok = True
        except Exception as e:  # noqa: BLE001
            print(f"Gamma 赛程取不到（{lg}：{type(e).__name__}）")
            continue
        seen = set()
        for e in evs:
            title = e.get("title") or ""
            if polymarket.is_side_event(e) or "more markets" in title.lower():
                continue
            home, away, _ = polymarket.parse_event(e)
            ko = polymarket.event_kickoff(e)
            if not home or not away or ko is None or ko <= now:
                continue
            h_, a_ = (mapper.map(home) or home, mapper.map(away) or away) if mapper else (home, away)
            if (h_, a_) in seen:
                continue
            seen.add((h_, a_))
            rows.append({"联赛": lg, "主队": h_, "客队": a_, "开球": str(ko)})
    if not ok:
        return None
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    tmp.write_text(_json.dumps({"生成时间": str(now.floor("s")), "比赛": rows}, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)
    fx = pd.DataFrame(rows, columns=["联赛", "主队", "客队", "开球"])
    fx["开球"] = pd.to_datetime(fx["开球"])
    return fx


def _news_scope(kickoffs: list, now: pd.Timestamp, win: tuple | None, days_ahead: int) -> tuple[float, int]:
    """scan 默认先读新闻：要量化多少小时内开球的比赛、其中有几场可能下单（下单时段内；不限时段时就是 days_ahead 天内）。"""
    kos = {k for k in kickoffs if k is not None and k > now}
    if win:
        n = len({k for k in kos if win[0] <= (k - now).total_seconds() / 3600 <= win[1]})
        return win[1] + 0.2, n
    return float(days_ahead * 24), len(kos)


_SECRET_PATTERNS = (
    (r"(?i)(api[_-]?key=)[^&\s'\"]+", r"\1***"),
    (r"(?i)(apikey=)[^&\s'\"]+", r"\1***"),
    (r"(?i)(bearer\s+)[A-Za-z0-9._\-]+", r"\1***"),
    (r"(?i)(key=)[A-Za-z0-9._\-]{12,}", r"\1***"),
)


def mask_secrets(text: str) -> str:
    """报错文字里的 key 打码（requests 的报错会带完整网址，The Odds API 的 key 在网址参数里）。"""
    import re

    out = str(text)
    for pat, rep in _SECRET_PATTERNS:
        out = re.sub(pat, rep, out)
    for env in ("ODDS_API_KEY", "ZHIPU_API_KEY", "API_FOOTBALL_KEY", "FOOTBALL_DATA_ORG_KEY", "SILICONFLOW_API_KEY",
                "GEMINI_API_KEY", "GROQ_API_KEY"):
        v = os.getenv(env)
        if v and len(v) >= 6:
            out = out.replace(v, "***")
    return out


NEWS_OK, NEWS_ZERO, NEWS_FAIL = "成功", "0 场", "失败"


def _run_news(out: str, within_hours: float, official: bool, after_hours: float | None = None) -> str:
    """调用 news：只量化 within_hours 小时内（after_hours 给了时还要在这么多小时以后）开球的比赛（结果写到 out）；
    official=True 时找官方首发交给 AI。返回 NEWS_OK（out 里有这次量化的比赛）/ NEWS_ZERO（时段内一场都没有，
    out 已清空成只有表头）/ NEWS_FAIL（出错；out 不可用）。"""
    argv = ["news", "--within-hours", f"{within_hours:g}", "--out", out]
    if after_hours is not None:
        argv += ["--after-hours", f"{after_hours:g}"]
    if official:
        argv.append("--official-xi")
    try:
        status = main(argv)
    except SystemExit as e:  # 没有 LLM key、没有赛程来源等
        print(f"AI 新闻量化没跑成（{mask_secrets(e)}），这一轮不加新闻")
        return NEWS_FAIL
    except Exception as e:  # noqa: BLE001 —— 新闻出问题不能耽误扫描
        print(f"AI 新闻量化出错（{type(e).__name__}: {mask_secrets(e)}），这一轮不加新闻")
        return NEWS_FAIL
    if status == NEWS_ZERO:
        return NEWS_ZERO
    try:
        d = pd.read_csv(out)
    except Exception:  # noqa: BLE001 —— 文件没写出来、或只有表头
        return NEWS_ZERO
    if d.empty:
        return NEWS_ZERO
    if "news_ok" in d and not (d["news_ok"].astype(str).str.lower() == "true").any():
        print("AI 新闻量化每一场都有球队没量化成功，这一轮不加新闻")
        return NEWS_FAIL
    return NEWS_OK


RUN_LOCK = "data/.paper_run.lock"
RUN_LOG = "logs/paper_run.log"
NEWS_MAX_AGE_MIN = 90  # paper-run 给 scan 的 --availability-max-age-min：调整表比这更旧就当作没有新闻


def _try_lock(path: str):
    """非阻塞地拿 paper-run 的文件锁；拿不到（上一轮还在跑）返回 None。没有 fcntl 的系统不加锁。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")
    try:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:  # pragma: no cover
        return f
    except OSError:
        f.close()
        return None
    return f


def cmd_paper_run(a):
    """一条命令跑一轮：先结算；有比赛在开赛前 1–3 小时，就先让 AI 读这几场的新闻（伤停、预计首发）并量化，
    再按挑剔规则扫描记账（“挑剔规则+新闻”，同时记一份不加新闻的对照“挑剔规则”）；
    有比赛在开球前 9–57 分钟（官方首发已经公布），再让 AI 按官方首发量化一次，单独记成“挑剔规则+新闻·首发后”。
    最后更新报告。适合每 30 分钟跑一次（cron），两个时段都不会漏。

    2026-12-14 起：每一步（结算、首发后一轮、赛前一轮、报告）各自保护，一步出错不影响后面；结尾打印一行汇总并追加到
    logs/paper_run.log。退出状态默认总是 0（和以前一样）；--strict-exit 时有失败就以 1 退出。
    data/.paper_run.lock 被占用（上一轮还在跑）时立即退出，不写任何文件。"""
    lock = _try_lock(getattr(a, "lock", None) or RUN_LOCK)
    if lock is None:
        print("上一轮 paper-run 还在跑（data/.paper_run.lock 被占用），这一轮不做任何事")
        return {"跳过": "上一轮还在跑"}
    try:
        return _paper_run(a)
    finally:
        lock.close()


def _paper_run(a):
    import time as _time
    import traceback

    from .live import paper

    t_run = _time.time()
    started = pd.Timestamp.now(tz="UTC").tz_convert(None)
    v2 = gen_of() == "v2"
    steps: dict = {"结算": "没跑", "首发后": "不在时段", "赛前": "不在时段", "报告": "没写"}
    errors: list[str] = []
    notes: list[str] = []

    def fail(step, e):
        msg = f"{step}：{type(e).__name__}: {mask_secrets(e)}"
        errors.append(msg)
        steps[step] = "失败"
        print(f"\n!! {msg}（这一步失败，后面的照常）")
        print(mask_secrets("".join(traceback.format_exception(type(e), e, e.__traceback__)[-3:])))

    try:
        info = cmd_paper_settle(a) or {}
        steps["结算"] = f"成功（{info.get('结算笔数', 0)} 笔）"
    except BaseException as e:  # noqa: BLE001 —— SystemExit 也拦下：结算出错不能耽误扫描
        if isinstance(e, KeyboardInterrupt):
            raise
        fail("结算", e)
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    fx = None
    try:
        fx = fetch_fixtures(getattr(a, "fixtures", None) or FIXTURES, a.data)
    except Exception as e:  # noqa: BLE001
        print(f"Gamma 赛程取不到（{type(e).__name__}），用信号日志里最近一次扫描的比赛列表")
    if fx is None:
        notes.append("赛程来自信号日志")
    up = paper.upcoming_windows(a.log, now, fixtures=fx)
    hrs = (up["开球"] - now).dt.total_seconds() / 3600 if not up.empty else pd.Series(dtype=float)
    pre_w, post_w = _window(SELECTIVE["act_window"]), _window(POST_LINEUP_WINDOW)
    pre = up[(hrs >= pre_w[0]) & (hrs <= pre_w[1])] if not up.empty else up
    post = up[(hrs >= post_w[0]) & (hrs <= post_w[1])] if not up.empty else up
    last = None
    if Path(a.log).exists():
        try:
            last = pd.to_datetime(pd.read_csv(a.log, usecols=["扫描时间"])["扫描时间"]).max()
        except Exception:  # noqa: BLE001
            last = None
    stale = last is None or pd.isna(last) or now - last > pd.Timedelta(hours=6)
    names = lambda g: "、".join(f"{r.主队} vs {r.客队}" for r in g.itertuples())  # noqa: E731
    base = ["scan", "--log", a.log, "--ledger", a.ledger, "--books", "window"]
    ran = False
    # 首发后那一轮先跑：它的时段到开球前 9 分钟就截止；赛前那一轮离截止（开球前 1 小时）还早。
    # 两轮各要几分钟到十几分钟（AI 读新闻每队 1–3 分钟），先跑赛前的话首发后那一轮可能赶不上。
    if len(post):
        if a.no_news:
            steps["首发后"] = "跳过（--no-news：首发后那一轮只为新闻而跑）"
        else:
            try:
                print(f"\n—— 官方首发已公布：AI 按首发重新量化（{names(post)}）——")
                st = _run_news(a.availability, post_w[1] + 0.1, official=True, after_hours=post_w[0])
                if st == NEWS_OK:
                    print("\n—— 首发后扫描 ——")
                    main(base + ["--availability", a.availability, "--act-window", POST_LINEUP_WINDOW,
                                 "--availability-max-age-min", f"{NEWS_MAX_AGE_MIN}"] + (["--require-official"] if v2 else []))
                    ran = True
                    steps["首发后"] = "成功"
                else:
                    steps["首发后"] = f"跳过（新闻{st}）"
            except BaseException as e:  # noqa: BLE001
                if isinstance(e, KeyboardInterrupt):
                    raise
                fail("首发后", e)
    if a.force_scan or len(pre) or stale:
        why = ("强制扫描" if a.force_scan else f"{len(pre)} 场在开赛前 1–3 小时：{names(pre)}" if len(pre)
               else "上次扫描已超过 6 小时，刷新赛程")
        try:
            argv = list(base)
            if len(pre) and not a.no_news:
                print(f"\n—— AI 读新闻并量化（{names(pre)}）——")
                # 开球前不到 post_w[1] 小时的比赛归首发后那一轮（已经按首发量化过），这里不再让 AI 读一遍
                st = _run_news(a.availability, pre_w[1] + 0.2, official=False, after_hours=post_w[1])
                if st == NEWS_OK:
                    argv += ["--availability", a.availability, "--shadow-no-news",
                             "--availability-max-age-min", f"{NEWS_MAX_AGE_MIN}"]
                else:
                    argv.append("--no-news")  # 不让 scan 自己再读一遍新闻；记成不带“+新闻”的规则（内部对照）
                    notes.append(f"新闻{st}，本轮只记了内部对照")
            else:
                argv.append("--no-news")
                if len(pre):
                    notes.append("--no-news：本轮只记了内部对照")
            print(f"\n—— 扫描（{why}）——")
            main(argv)
            ran = True
            steps["赛前"] = "成功" if len(pre) else "成功（只刷新赛程）"
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            fail("赛前", e)
    try:
        if ran:
            print(f"评估报告：{paper.report(paper.load(a.ledger), a.out)}")
            steps["报告"] = "成功"
        else:
            steps["报告"] = "不需要（结算时已写）"
            nxt = up.iloc[0] if not up.empty else None
            print("\n现在没有比赛在下单时段内（开赛前 1–3 小时，或首发公布后开球前 9–57 分钟），这一轮不扫描"
                  + ("" if nxt is None else f"；下一场 {nxt['主队']} vs {nxt['客队']}，北京时间 "
                     f"{nxt['开球'] + pd.Timedelta(hours=8):%m-%d %H:%M} 开球"))
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        fail("报告", e)
    line = (f"{started:%Y-%m-%dT%H:%M:%SZ} paper-run{' v2' if v2 else ''}：" + "；".join(f"{k} {v}" for k, v in steps.items())
            + ("；" + "；".join(notes) if notes else "") + f"；错误 {len(errors)} 个" + ("（" + " | ".join(errors) + "）" if errors else "")
            + f"；用时 {_time.time() - t_run:.0f} 秒")
    print("\n== 本轮汇总：" + line)
    try:
        log_path = Path(getattr(a, "run_log", None) or RUN_LOG)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:  # noqa: BLE001
        pass
    if errors and getattr(a, "strict_exit", False):
        sys.exit(1)
    return {"steps": steps, "errors": errors, "notes": notes}


def cmd_paper_eval(a) -> None:
    """只读评估（P1-3）：含费收盘线价值、模型对比 Polymarket 中间价、新闻层、方向敞口、判定表 → reports/paper/eval.md。"""
    from .live import evaluate

    path = evaluate.run(a.ledger, a.log, a.out, results_cache=a.results, ai_dir=a.log_dir, fetch=not a.no_fetch)
    print(f"评估：{path}")


def cmd_paper_import(a) -> None:
    from .live import paper

    n_new, n_skip = paper.import_signals(a.log, a.ledger, a.rule, a.since, a.until)
    print(f"补记 {n_new} 笔（{a.rule}）" + (f"，{n_skip} 笔已在账本里" if n_skip else "") + f"：{a.ledger}")


def _canonical_names(data_dir: str):
    """历史数据里的球队名（football-data 写法，如 Inter、Milan、Verona），用来补全新闻检索词。"""
    from .data.teams import TeamMapper

    try:
        from .data.history import load_history

        h = load_history(data_dir)
        return TeamMapper(set(h["home"]) | set(h["away"]))
    except Exception:  # noqa: BLE001 —— 没有历史数据也能跑
        return None


AVAIL_COLS = ["fixture_id", "league", "kickoff", "home", "away", "dlog_home", "dlog_away", "newest_news_utc", "home_news",
              "away_news", "news_ok", "official_home", "official_away"]
AI_LOG_V2 = "ai_assessments_v2.csv"
# 2026-12-14 起的 AI 量化日志（旧的 ai_assessments.csv 不再写、原样保留）。进攻 / 防守效应是这次结果本身的 Δlog（乘了把握度、
# 没乘 κ）；采用进攻 / 防守效应是这一场实际用的（v2 可能是沿用或近几次的中位数）
AI_LOG_V2_COLS = ["抓取时间", "kickoff", "team", "assessment", "league", "主客", "对手", "provider", "model", "official",
                  "标题条数", "输入哈希", "缓存命中", "耗时秒", "进攻效应", "防守效应", "用法", "采用进攻效应", "采用防守效应",
                  "规则代", "去掉的球员", "截断人数"]


def _write_csv_atomic(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(p)


def _empty_availability(out: str | Path) -> None:
    """时段内一场都没有：写一个只有表头的调整表，不让 scan 读到上一轮留下的旧文件。"""
    _write_csv_atomic(pd.DataFrame(columns=AVAIL_COLS), out)


def _recent_primary(log: pd.DataFrame, team: str, kickoff, official: bool, now, primary: str, hours: float) -> pd.DataFrame:
    """同一“球队 × 比赛”、同一类输入（官方首发 / 预计首发分开）在 hours 小时内主力模型给出的结果，最新的在前，
    同样输入（输入哈希相同 = 缓存里同一个结果）只留一条。"""
    if log is None or log.empty:
        return pd.DataFrame()
    t = pd.to_datetime(log["抓取时间"], utc=True, errors="coerce").dt.tz_convert(None)
    ok = ((log["team"] == team) & (log["kickoff"].astype(str).str[:16] == str(pd.Timestamp(kickoff))[:16])
          & (log["provider"] == primary) & (log["official"].astype(str).str.lower() == str(bool(official)).lower())
          & (t >= pd.Timestamp(now) - pd.Timedelta(hours=hours)) & (t <= pd.Timestamp(now))
          & pd.to_numeric(log["进攻效应"], errors="coerce").notna())
    g = log[ok].assign(_t=t[ok]).sort_values("_t", ascending=False)
    return g.drop_duplicates("输入哈希") if "输入哈希" in g else g


def _news_team_mode(a, fx_all: pd.DataFrame, now, leagues: list[str]):
    """AI 量化（默认）：每队把最近的新闻标题 + 名单交给 LLM，直接给出缺阵概率和对进球 / 失球的百分比影响。
    v2（RULE_GEN）：只用主力模型；主力失败时沿用 6 小时内最近一次主力模型的结果，没有就当这场没有新闻；
    球员归队校验；近 6 小时至多 3 次结果取中位数；单场调整截到 ±0.06。"""
    import json as _json
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    from .data.teams import TeamMapper
    from .news.llm_client import LLMRouter
    from .news.team_assessment import (assess_team, collect_headlines, describe, match_effect, match_effect_from,
                                       raw_effect, roster_names, validate_players)

    v2 = gen_of() == "v2"
    if fx_all.empty:
        _empty_availability(a.out)
        print(f"没有要量化的比赛，{a.out} 已清空（只有表头）")
        return NEWS_ZERO
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    router = LLMRouter(cache_path=Path(a.cache) / "llm_cache.json")
    if not router.providers or router.providers[0].api_key_env is None:
        sys.exit("没有配置 LLM key（ZHIPU_API_KEY 等）")
    primary = router.providers[0].name
    models = {p_.name: p_.model for p_ in router.providers}
    print(f"LLM：{router.providers[0].model}（{(router.providers[0].extra or {}).get('reasoning_effort', '默认')}）"
          + ("；v2：只用主力模型，不换备用模型" if v2 else ""))
    squads, smap = {}, None
    if os.getenv("FOOTBALL_DATA_ORG_KEY") and "serie_a" in leagues:
        from .data.football_data_org import fetch_squads

        try:
            squads = fetch_squads(os.getenv("FOOTBALL_DATA_ORG_KEY"), "SA", cache_dir=a.cache)
            smap = TeamMapper(list(squads))
        except Exception as e:  # noqa: BLE001
            print(f"football-data.org 名单取不到：{mask_secrets(e)}")
    canon = _canonical_names(a.data)
    hist = None
    if not a.no_roster:
        try:
            from .data.history import load_history

            hist = load_history(a.data)
        except Exception:  # noqa: BLE001 —— 没有历史赛程就不建新闻名单
            hist = None
    lineup_cache = Path(a.cache) / "lineups"
    fx = fx_all.sort_values("kickoff").reset_index(drop=True)
    if hist is not None:
        from .news.lineup_news import ROSTER_LOOKBACK, prefetch_lineups

        for lg, g in fx.groupby("league"):
            if lg in ("serie_a", "serie_b"):
                fixtures = [((canon.map(h) if canon else None) or h, (canon.map(w) if canon else None) or w, k.date())
                            for h, w, k in zip(g["home"], g["away"], g["kickoff"])]
                prefetch_lineups(hist, lg, fixtures, lineup_cache, lookback=ROSTER_LOOKBACK, workers=6, log=print)
    jobs, n_roster, n_xi, n_official = [], 0, 0, 0
    info: dict = {}
    off_by_match: dict = {}
    now_n = pd.Timestamp(now).tz_convert(None)
    for i, r in fx.iterrows():
        lg = r.get("league")
        names = {t: (canon.map(t) if canon else None) or t for t in (r["home"], r["away"])}
        lu, official = None, False
        if hist is not None and lg in ("serie_a", "serie_b"):
            from .news.lineup_news import get_lineups, official_lineups

            # 即将开赛的这场：之前没搜到的再搜一次（预计首发一般赛前 1～2 天才出）
            lu = get_lineups(lg, names[r["home"]], names[r["away"]], r["kickoff"].date(), lineup_cache, retry_missing=True)
            if getattr(a, "official_xi", False) and r["kickoff"] - now_n <= pd.Timedelta(minutes=75):
                off = official_lineups(lg, names[r["home"]], names[r["away"]], r["kickoff"].date(), lineup_cache)
                if off:
                    lu, official = off, True
                    n_official += 1
        off_by_match[i] = official
        for team, opp, home in ((r["home"], r["away"], True), (r["away"], r["home"], False)):
            aliases = [n for n in (names[team], team) if n]
            hl = collect_headlines(aliases, None, None, live_hours=a.hours)
            sq = squads.get(smap.map(team)) if smap and lg == "serie_a" and smap.map(team) else None
            xi = None
            if hist is not None and lg in ("serie_a", "serie_b"):
                from .news.lineup_news import ROSTER_LOOKBACK, news_rosters, roster_text

                # 新闻名单：这支球队最近 6 场的预计 / 官方首发（sportal + 新闻搜索），意乙主要靠它
                roster = news_rosters(hist, lg, [names[team]], r["kickoff"].date(), lineup_cache, lookback=ROSTER_LOOKBACK).get(names[team])
                n_roster += roster is not None
                sq = roster_text(roster, sq) or sq
                if lu:
                    xi = ", ".join(f"{n} ({p})" for n, p in lu["home" if home else "away"]["players"])
                    n_xi += 1
            jobs.append((i, team, opp, home, r["kickoff"].date(), hl, sq, xi, official))
            info[(i, home)] = (sq, xi)
    print(f"{len(fx)} 场、{len(jobs)} 个队次的新闻已取好（新闻名单 {n_roster} 队、本场首发 {n_xi} 队，"
          f"其中官方首发 {n_official} 场），开始 AI 量化（{a.workers} 路并发，最深思考每次约 1–3 分钟）")

    def work(job):
        i, team, opp, home, day, hl, sq, xi, off = job
        meta: dict = {}
        t0 = _time.time()
        res, prov = assess_team(router, team, opp, home, day, hl, sq, probable_xi=xi, official=off, meta=meta,
                                primary_only=v2)
        return i, home, res, hl, prov, meta, _time.time() - t0

    out = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, home, res, hl, prov, meta, dt in ex.map(work, jobs):
            out[(i, home)] = (res, hl, prov, meta, dt)
    logs = Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    prev_log = pd.DataFrame()
    if v2 and (logs / AI_LOG_V2).exists():
        try:
            prev_log = pd.read_csv(logs / AI_LOG_V2)
        except Exception:  # noqa: BLE001
            prev_log = pd.DataFrame()
    rows, log_rows = [], []
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    for i, r in fx.iterrows():
        kappa = _kappa(a, r.get("league"))
        res_by, eff_by, how_by, notes = {}, {}, {}, {}
        for home in (True, False):
            res, hl, prov, meta, dt = out[(i, home)]
            removed, clipped = [], 0
            if v2 and res is not None:
                own = roster_names(*info[(i, home)])
                opp = roster_names(*info[(i, not home)])
                res, removed, clipped = validate_players(res, own, opp)
            team = r["home"] if home else r["away"]
            eff = raw_effect(res) if res is not None else None
            how, used = ("本次" if res is not None else "失败"), eff
            note = ""
            if v2:
                prev = _recent_primary(prev_log, team, r["kickoff"], off_by_match[i], now_n, primary, V2["median_hours"])
                if len(prev) and meta.get("输入哈希"):
                    prev = prev[prev["输入哈希"] != meta["输入哈希"]]  # 同样的输入 = 缓存里同一个结果，不重复计数
                prev_eff = [(float(x), float(y)) for x, y in zip(prev.get("进攻效应", []), prev.get("防守效应", []))]
                if eff is None and prov is None and prev_eff:
                    used, how = prev_eff[0], "沿用"
                    note = f"（主力模型这次没给结果，沿用 {str(prev['抓取时间'].iloc[0])[11:16]} UTC 的结果）"
                elif eff is not None:
                    vals = [eff] + prev_eff[: V2["median_n"] - 1]
                    if len(vals) > 1:
                        used = (float(np.median([v[0] for v in vals])), float(np.median([v[1] for v in vals])))
                        how = f"中位数({len(vals)})"
                        note = f"（近 {V2['median_hours']:g} 小时 {len(vals)} 次结果取中位数）"
                if removed:
                    note += f"（去掉对手球员：{'、'.join(removed)}）"
            res_by[home], eff_by[home], how_by[home], notes[home] = res, used, how, note
            log_rows.append({"抓取时间": stamp, "kickoff": str(r["kickoff"]), "team": team,
                             "assessment": _json.dumps(res.model_dump(mode="json"), ensure_ascii=False) if res else None,
                             "league": r.get("league"), "主客": "主" if home else "客", "对手": r["away"] if home else r["home"],
                             "provider": prov, "model": models.get(prov) if prov else None, "official": bool(off_by_match[i]),
                             "标题条数": meta.get("标题条数", len(hl)), "输入哈希": meta.get("输入哈希", ""),
                             "缓存命中": bool(meta.get("缓存命中", False)), "耗时秒": round(dt, 1),
                             "进攻效应": None if eff is None else round(eff[0], 6), "防守效应": None if eff is None else round(eff[1], 6),
                             "用法": how, "采用进攻效应": None if used is None else round(used[0], 6),
                             "采用防守效应": None if used is None else round(used[1], 6), "规则代": gen_of(),
                             "去掉的球员": "、".join(removed), "截断人数": clipped})
        ah, aa = res_by[True], res_by[False]
        if v2:
            ok = eff_by[True] is not None and eff_by[False] is not None
            dh, da = match_effect_from(eff_by[True], eff_by[False], kappa, a.news_mode) if ok else (0.0, 0.0)
            lim, flag = V2["news_clip"], V2["news_flag"]
            big = max(abs(dh), abs(da))
            if big > flag:
                notes[True] += f"（单场调整 {big:.3f} 超过 {flag:g}" + (f"，截到 ±{lim:g}）" if big > lim else "）")
            dh, da = min(max(dh, -lim), lim), min(max(da, -lim), lim)
        else:
            ok = ah is not None and aa is not None  # 有一队量化失败：这场按没有新闻处理（scan 跳过 news_ok=False 的行）
            dh, da = match_effect(ah, aa, kappa, a.news_mode)
        times = [h["time"] for h in out[(i, True)][1] + out[(i, False)][1] if h.get("time")]
        rows.append({"fixture_id": r["fixture_id"], "league": r.get("league"), "kickoff": r["kickoff"], "home": r["home"],
                     "away": r["away"], "dlog_home": dh, "dlog_away": da,
                     "newest_news_utc": max(times)[:19] if times else "",
                     "home_news": describe(ah) + notes[True], "away_news": describe(aa) + notes[False],
                     "news_ok": bool(ok), "official_home": bool(off_by_match[i]), "official_away": bool(off_by_match[i])})
    adj = pd.DataFrame(rows, columns=AVAIL_COLS)
    _write_csv_atomic(adj, a.out)
    pd.DataFrame(log_rows, columns=AI_LOG_V2_COLS).to_csv(logs / AI_LOG_V2, mode="a", header=not (logs / AI_LOG_V2).exists(),
                                                         index=False)
    lines = [f"AI 量化新闻（{stamp}，κ 意甲 {a.kappa}、意乙 {a.kappa_b}；Δ 是进球率的对数变化，+0.05 ≈ 多 5%）", ""]
    for r in adj.itertuples():
        lines += [f"{r.kickoff:%m-%d %H:%M} UTC  {r.home} vs {r.away}   Δ主 {r.dlog_home:+.3f}  Δ客 {r.dlog_away:+.3f}"
                  + ("" if r.news_ok else "   （有一队量化失败：这场按没有新闻处理）"),
                  f"    {r.home}：{r.home_news}", f"    {r.away}：{r.away_news}"]
    text = "\n".join(lines)
    (logs / "news_digest.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n已保存 {a.out}（scan --availability 使用）；AI 量化记录追加到 {logs}/{AI_LOG_V2}")
    return NEWS_OK


def _kappa(a, league) -> float:
    """按联赛取收缩系数（默认两个联赛都是 0.5；意乙在 2026 年 10–11 月 90 场回测里看不出新闻层的作用，2026-12-09 起按用户决定也加上）。"""
    return a.kappa_b if league == "serie_b" else a.kappa


def _ai_logs(log_dir: str | Path) -> pd.DataFrame:
    """AI 量化日志：旧的 ai_assessments.csv（2026-12-14 之前）+ 新的 ai_assessments_v2.csv，按时间排好。"""
    frames = []
    for name in ("ai_assessments.csv", AI_LOG_V2):
        f = Path(log_dir) / name
        if f.exists():
            frames.append(pd.read_csv(f))
    if not frames:
        return pd.DataFrame(columns=["抓取时间", "kickoff", "team", "assessment"])
    log = pd.concat(frames, ignore_index=True)
    return log.assign(_t=pd.to_datetime(log["抓取时间"], utc=True, errors="coerce")).sort_values("_t", kind="stable")


def _news_recompute(a) -> None:
    """不重新抓新闻、不调用 LLM：用 AI 量化日志（旧的 ai_assessments.csv 和新的 ai_assessments_v2.csv）里最近一次的结果，
    按新的 κ / 方式重算 --out。"""
    from .news.team_assessment import TeamAssessment, describe, match_effect

    prev = pd.read_csv(a.out)
    log = _ai_logs(a.log_dir).dropna(subset=["assessment"])
    last = {(str(r.kickoff)[:16], r.team): TeamAssessment.model_validate_json(r.assessment) for r in log.itertuples()}
    rows = []
    for r in prev.itertuples():
        ko = str(pd.Timestamp(r.kickoff))[:16]
        ah, aa = last.get((ko, r.home)), last.get((ko, r.away))
        dh, da = match_effect(ah, aa, _kappa(a, getattr(r, "league", None)), a.news_mode)
        rows.append({**r._asdict(), "dlog_home": dh, "dlog_away": da, "home_news": describe(ah), "away_news": describe(aa)})
    out = pd.DataFrame(rows).drop(columns=["Index"])
    _write_csv_atomic(out, a.out)
    lines = [f"AI 量化新闻（按 κ 意甲 {a.kappa}、意乙 {a.kappa_b}、{a.news_mode} 重算；Δ 是进球率的对数变化，+0.05 ≈ 多 5%）", ""]
    for r in out.itertuples():
        lines += [f"{pd.Timestamp(r.kickoff):%m-%d %H:%M} UTC  {r.home} vs {r.away}   Δ主 {r.dlog_home:+.3f}  Δ客 {r.dlog_away:+.3f}",
                  f"    {r.home}：{r.home_news}", f"    {r.away}：{r.away_news}"]
    Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.log_dir) / "news_digest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out[["kickoff", "home", "away", "dlog_home", "dlog_away"]].to_string(index=False))
    print(f"\n已按 κ 意甲 {a.kappa}、意乙 {a.kappa_b}、{a.news_mode} 重算 {a.out} 和 {a.log_dir}/news_digest.txt")


def cmd_news(a) -> None:
    """伤停（API-Football）+ 新闻（Google News RSS → 免费 LLM 抽取）+ 官方首发 → 每场阵容调整。"""
    from datetime import datetime, timezone

    from .data.api_football import ApiFootball, ApiFootballError, player_values, season_of
    from .live.availability import (AvailabilityInputs, build_tracker, collect_news, match_adjustments, news_digest,
                                    team_aliases)

    if a.recompute:
        return _news_recompute(a)
    key = os.getenv("API_FOOTBALL_KEY")
    now = pd.Timestamp.now(tz="UTC").to_pydatetime()  # 用 pandas 的时钟（测试里可以固定日期）
    now_n = pd.Timestamp(now).tz_convert(None)
    season = season_of(now_n)
    leagues = [lg for lg in ("serie_a", "serie_b") if lg in a.leagues]
    fixtures, injuries, rosters, lineups = [], [], {}, {}
    af = ApiFootball(key, budget=a.budget, min_interval=a.min_interval) if key else None
    try:
        for lg in leagues if af else []:
            fx = af.fixtures(lg, now_n, now_n + pd.Timedelta(days=a.days), season)
            fx = fx[fx["status"].isin(["NS", "TBD"]) & (fx["kickoff"] >= now_n)]
            print(f"{lg}: 未来 {a.days} 天 {len(fx)} 场")
            fixtures.append(fx)
            for d in sorted(set(fx["kickoff"].dt.date)):
                injuries.append(af.injuries(lg, d, season))
            for tid, team in set(zip(fx["home_id"], fx["home"])) | set(zip(fx["away_id"], fx["away"])):
                rosters[team] = player_values(af.player_stats(lg, tid, season, cache_dir=a.cache))
            if a.lineups:
                soon = fx[fx["kickoff"] <= now_n + pd.Timedelta(minutes=75)]
                for fid in soon["fixture_id"]:
                    for team_info in af.lineups(fid).values():
                        lineups[team_info["team"]] = {pid for pid, _, _ in team_info["starters"]}
    except ApiFootballError as e:
        print(f"API-Football 不可用：{e}")
    if not fixtures:
        from .data.odds_api import events_frame, fetch_events

        odds_key = os.getenv("ODDS_API_KEY")
        if not odds_key:
            sys.exit("没有可用的赛程来源：API-Football 不可用，也没有 ODDS_API_KEY")
        for lg in leagues:
            fx = events_frame(fetch_events(lg, odds_key), lg)
            fixtures.append(fx[(fx["kickoff"] >= now_n) & (fx["kickoff"] <= now_n + pd.Timedelta(days=a.days))])
        print("改用 The Odds API 的赛程（这个接口不耗额度）。"
              + ("没有球员数据：只出新闻摘要，不算阵容调整。" if a.mode == "article" else ""))
    fx_all = pd.concat(fixtures, ignore_index=True) if fixtures else pd.DataFrame()
    for c in ("fixture_id", "league", "kickoff", "home", "away"):  # 一场都没有时接口返回空表（连列都没有）
        if c not in fx_all:
            fx_all[c] = pd.Series(dtype="datetime64[ns]" if c == "kickoff" else object)
    if a.within_hours is not None or a.after_hours is not None:
        if a.within_hours is not None:
            fx_all = fx_all[fx_all["kickoff"] <= now_n + pd.Timedelta(hours=a.within_hours)]
        if a.after_hours is not None:
            fx_all = fx_all[fx_all["kickoff"] >= now_n + pd.Timedelta(hours=a.after_hours)]
        fx_all = fx_all.reset_index(drop=True)
        span = (f"{a.after_hours:g}–{a.within_hours:g} 小时内" if a.after_hours is not None and a.within_hours is not None
                else f"{a.within_hours:g} 小时内" if a.within_hours is not None else f"{a.after_hours:g} 小时以后")
        print(f"只量化 {span}开球的 {len(fx_all)} 场")
        if fx_all.empty:
            _empty_availability(a.out)  # 不留上一轮的旧文件给 scan
            return NEWS_ZERO
    if a.mode == "team":
        return _news_team_mode(a, fx_all, now, leagues)
    inj = pd.concat(injuries, ignore_index=True) if injuries else None
    news = []
    llm_keys = [k for k in ("ZHIPU_API_KEY", "SILICONFLOW_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY") if os.getenv(k)]
    if not a.no_llm and llm_keys:
        from .news.llm_client import LLMRouter

        Path(a.cache).mkdir(parents=True, exist_ok=True)
        router = LLMRouter(cache_path=Path(a.cache) / "llm_cache.json")
        canon = _canonical_names(a.data)
        teams = {t: list(dict.fromkeys(team_aliases(t) + ([canon.map(t)] if canon and canon.map(t) else [])))
                 for t in sorted(set(fx_all["home"]) | set(fx_all["away"]))}
        news = collect_news(teams, router, now, hours=a.hours, per_team=a.per_team)
        print(f"新闻：{len(news)} 篇被 LLM 判定为相关（{', '.join(llm_keys)}）")
    elif not a.no_llm:
        print("没有配置 LLM key，跳过新闻抽取（只用伤停名单）")
    opponents = {**dict(zip(fx_all["home"], fx_all["away"])), **dict(zip(fx_all["away"], fx_all["home"]))}
    squads = {}
    fdo_key = os.getenv("FOOTBALL_DATA_ORG_KEY")
    if fdo_key and "serie_a" in leagues:
        from .data.football_data_org import fetch_squads

        try:
            squads = fetch_squads(fdo_key, "SA", cache_dir=a.cache)
            print(f"football-data.org：意甲 {len(squads)} 队名单，用来核对新闻里的球员属于哪一队")
        except Exception as e:  # noqa: BLE001
            print(f"football-data.org 名单取不到：{e}")
    tr, evidence = build_tracker(AvailabilityInputs(rosters, inj, news, lineups, sorted(opponents), opponents, squads), now)
    adj = match_adjustments(fx_all, rosters, tr, now)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    adj.to_csv(a.out, index=False)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    logs = Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    for name, frame in (("availability_log.csv", adj), ("evidence_log.csv", pd.DataFrame(evidence)),
                        ("injuries_log.csv", inj if inj is not None else pd.DataFrame())):
        if not frame.empty:
            frame.assign(抓取时间=stamp).to_csv(logs / name, mode="a", header=not (logs / name).exists(), index=False)
    digest = news_digest(fx_all, evidence)
    (logs / "news_digest.txt").write_text(f"抓取时间 {stamp}\n\n{digest}\n", encoding="utf-8")
    print(digest)
    if rosters:
        show = adj.assign(**{"Δ主": adj["dlog_home"].map("{:+.3f}".format), "Δ客": adj["dlog_away"].map("{:+.3f}".format)})
        print(show[["league", "kickoff", "home", "away", "Δ主", "Δ客", "home_absent", "away_absent"]].to_string(index=False))
    used = f"API-Football 本次用了 {af.used} 次，今日剩余 {af.remaining}" if af else "未使用 API-Football"
    print(f"\n已保存 {a.out}；新闻摘要和日志在 {logs}/。{used}")


def cmd_news_backtest(a) -> None:
    from .backtest.news_eval import run_news_backtest, write_news_report
    from .data.history import load_history
    from .news.llm_client import LLMRouter

    df = load_history(a.data)
    squads = {}
    if a.league == "serie_a" and os.getenv("FOOTBALL_DATA_ORG_KEY"):
        from .data.football_data_org import fetch_squads

        squads = fetch_squads(os.getenv("FOOTBALL_DATA_ORG_KEY"), "SA", cache_dir=a.cache)
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    # 回测只用主力模型（限流时等着重试，不换备用模型），保证所有结果出自同一个模型
    router = LLMRouter(cache_path=Path(a.cache) / "llm_cache.json", strict=True)
    print(f"LLM：{router.providers[0].name}/{router.providers[0].model}（只用这一个，限流时退避重试）")
    res = run_news_backtest(df, a.league, a.start, a.end, router, squads, days_before=a.days, workers=a.workers,
                            rss_cache=Path(a.cache) / "rss", news_roster=not a.no_roster, replicate=a.replicate)
    res["tag"] = ("_无名单" if a.no_roster else "_新闻名单") + (f"_r{a.replicate}" if a.replicate > 1 else "")
    path = write_news_report(res, a.out)
    print(res["summary"].to_string(index=False))
    print(f"\n报告：{path}")


def cmd_pm_backtest(a) -> None:
    """自己的模型 vs Polymarket 当时的价格（不用博彩赔率）：抓已结束比赛的盘口、价格历史和成交记录，逐日回测。

    两种下注规则对照：model = 模型价直接和卖价比（旧规则）；combo = 模型 × PM 中间价融合（系数滚动拟合）。
    结束时用全部历史盘口拟合最终的融合系数（data/pm_combo.json）和最新的模型校准（data/calibration.json），scan 默认读取。
    """
    from dataclasses import replace

    from .backtest import calibrate as calib_mod
    from .backtest import combo as combo_mod
    from .backtest.pm_backtest import (PMBacktestConfig, diag_rows, mark_executable, run_pm_backtest, summarize,
                                       token_table, write_pm_report)
    from .backtest.pm_history import closed_events, fetch_histories, fetch_trades
    from .backtest.real import walk_forward_predict
    from .data import polymarket

    try:
        series = polymarket.series_ids_from_sports(polymarket.get_sports())
    except Exception:  # noqa: BLE001
        series = {}
    series = {"serie_a": "10203", "serie_b": "10676", **series}
    cache = Path(a.cache)
    a.end = a.end or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    train_start = min(a.combo_from or a.start, a.start)
    events = {}
    for lg in [x for x in ("serie_a", "serie_b") if x in a.leagues]:
        f = cache / f"pm_closed_{lg}_{train_start}_{a.end}.json"
        if a.refresh and f.exists():
            f.unlink()
        events[lg] = closed_events(series[lg], train_start, a.end, cache=f)
        print(f"{lg}: Polymarket 已结束赛事 {len(events[lg])} 个（{train_start} 至 {a.end}）")
    tokens = token_table(events)
    yes = {v["yes_token"]: v["kickoff"] for v in tokens.values()}
    print(f"可定价盘口 {len(yes)} 个，抓开赛前 72 小时的价格历史（已缓存的跳过）……")
    histories = fetch_histories(list(yes.items()), cache / "pm_history", workers=8)
    df = _history(a)
    fit = _fit_params(a)
    table = None
    if a.calib == "wf":
        p0 = pd.Timestamp(train_start) - pd.Timedelta(days=400)
        print(f"滚动校准 β / k / θ：{p0.date()} 起每周前推预测……")
        table = calib_mod.wf_calibration(walk_forward_predict(df, p0, a.end, 7, fit))
        if a.no_tilt:  # 不用比分形状修正（估计照样做，最新系数写进校准文件）
            full_table, table = table, table.drop(columns=[c for c in ("c00", "cd", "cdc", "c1") if c in table])
        else:
            full_table = table
    rules = [r for r in a.rules.split(",") if r]
    results, combo_tables = {}, {}
    if a.compare_old:  # 对照：诊断之前的版本（联赛进球水平用拟合目标、固定 θ / k、不拉伸、没有优势上限）
        from .backtest.real import FitParams

        old_fit = FitParams(60.0, 0.7, 1.2, None, 0.8)
        for hb in [float(x) for x in a.hours_before.split(",")]:
            cfg = PMBacktestConfig(hours_before=hb, edge_a=0.03, edge_b=0.05)
            b = run_pm_backtest(df, events, histories, old_fit, cfg, a.start, a.end, log=None, scan_cfg_extra={"edge_max": 1.0})
            if b.empty:
                continue
            b = mark_executable(b, fetch_trades(sorted(set(b["condition_id"].dropna())), cache / "pm_trades"), hb)
            b["赛季"] = [f"{y}/{str(y + 1)[2:]}" if m >= 7 else f"{y - 1}/{str(y)[2:]}"
                         for y, m in zip(pd.to_datetime(b["开球"]).dt.year, pd.to_datetime(b["开球"]).dt.month)]
            results[f"开赛前{hb:g}小时·旧版本"] = b
            ex = b[b["有真实成交"]]
            print(f"旧版本 开赛前 {hb:g} 小时：能买到 {len(ex)} 注，盈亏 {ex['盈亏'].sum():+.1f} / 下注 {ex['金额'].sum():.1f}")
    for hb in [float(x) for x in a.hours_before.split(",")]:
        base = PMBacktestConfig(hours_before=hb, edge_a=a.edge_a, edge_b=a.edge_b,
                                half_spread=None if a.half_spread is None else a.half_spread)
        if table is not None:  # θ / k / β 由校准表逐日给出；表里还没有参数的早期用“不调整”
            base = replace(base, theta=(0.0, 0.0), shrink=(1.0, 1.0))
        rows = diag_rows(df, events, histories, fit, base, train_start, a.end, table)
        combo_tables[f"{hb:g}"] = combo_mod.fit_table(rows)
        for rule in rules:
            cfg = base if rule == "model" else replace(base, edge_a=a.combo_edge, edge_b=a.combo_edge)
            b = run_pm_backtest(df, events, histories, fit, cfg, a.start, a.end, log=None, rule=rule,
                                calib_table=table, combo_rows=rows if rule == "combo" else None,
                                scan_cfg_extra={**({"fair_band": _band(a.prob_band)} if _band(a.prob_band) else {}),
                                                **({"kinds": _kinds(a.kinds)} if _kinds(a.kinds) else {})} or None)
            name = f"开赛前{hb:g}小时·{'融合规则' if rule == 'combo' else '模型规则'}"
            if b.empty:
                print(f"{name}：没有信号")
                continue
            trades = fetch_trades(sorted(set(b["condition_id"].dropna())), cache / "pm_trades")
            b = mark_executable(b, trades, hb)
            b["赛季"] = [f"{y}/{str(y + 1)[2:]}" if m >= 7 else f"{y - 1}/{str(y)[2:]}"
                         for y, m in zip(pd.to_datetime(b["开球"]).dt.year, pd.to_datetime(b["开球"]).dt.month)]
            results[name] = b
            ex = b[b["有真实成交"]]
            print(f"\n== {name}：信号 {len(b)} 注；有真实成交 {len(ex)} 注，盈亏 {ex['盈亏'].sum():+.1f} / 下注 {ex['金额'].sum():.1f}")
            if not ex.empty:
                print(summarize(ex, ["赛季", "联赛"])[["赛季", "联赛", "注数", "下注金额", "盈亏", "回报率%", "平注 t"]]
                      .round(2).to_string(index=False))
    meta = {"生成时间": str(pd.Timestamp.now().round("s")), "数据": f"{train_start} 至 {a.end} 的 Polymarket 已结束盘口",
            "模型": {"half_life": a.half_life, "xg_weight": a.xg_weight, "prior_sd": a.prior_sd, "mkt_weight": a.mkt_weight,
                   "level_half_life": a.level_half_life, "level_source": a.level_source}}
    combo_mod.save(combo_tables, a.combo_out, meta)
    print(f"\n融合系数（全部历史盘口拟合，scan --pricing combo 读取）：{a.combo_out}")
    if table is not None and not table.empty:
        calib_mod.save(calib_mod.latest(full_table), a.calib_out, meta)
        print(f"最新模型校准：{a.calib_out}")
    n = {lg: sum(1 for e in evs if not polymarket.is_side_event(e) and "more markets" not in (e.get("title") or "").lower()
                 and pd.Timestamp(a.start) <= (polymarket.event_kickoff(e) or pd.Timestamp(0)) <= pd.Timestamp(a.end) + pd.Timedelta(days=1))
         for lg, evs in events.items()}
    path = write_pm_report(results, a.out, {"period": f"{a.start} 至 {a.end}",
                                            "matches": "、".join(f"{'意甲' if k == 'serie_a' else '意乙'} {v} 场" for k, v in n.items()),
                                            "combo": combo_tables, "calib": None if table is None else calib_mod.latest(table),
                                            "edges": (a.edge_a, a.edge_b, a.combo_edge), "prob_band": _band(a.prob_band),
                                            "tilt": not a.no_tilt, "kinds": _kinds(a.kinds)})
    print(f"\n报告：{path}")


def cmd_calibrate(a) -> None:
    """每周用此前的滚动预测按联赛选 (β, k, θ)，把最新一周的写进 data/calibration.json。"""
    from .backtest import calibrate as calib_mod
    from .backtest.real import walk_forward_predict

    df = _history(a)
    end = pd.Timestamp(a.end) if a.end else df["date"].max().normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=a.days)
    print(f"滚动预测 {start.date()} 至 {end.date()}（每周重拟合）……")
    pred = walk_forward_predict(df, start, end, 7, _fit_params(a))
    table = calib_mod.wf_calibration(pred)
    if table.empty:
        sys.exit("预测场次不够（每个联赛至少 150 场），把 --days 调大")
    params = calib_mod.latest(table)
    calib_mod.save(params, a.out, {"生成时间": str(pd.Timestamp.now().round("s")), "预测区间": f"{start.date()} 至 {end.date()}",
                                   "预测场次": int(len(pred))})
    Path(a.table).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.table, index=False)
    for lg, prm in params.items():
        if prm:
            print(f"{lg}: 强弱拉伸 β {prm['beta']:+.2f}  总进球收缩 k {prm['k']:.2f}  平局膨胀 θ {prm['theta']:+.3f}"
                  f"（用了 {prm['n']} 场滚动预测）")
            if prm.get("tilt"):
                t_ = prm["tilt"]
                print(f"    比分形状修正：0-0 {t_['c00']:+.3f}  其他平局 {t_['cd']:+.3f}  平局×接近程度 {t_['cdc']:+.3f}  一球差 {t_['c1']:+.3f}")
    print(f"已写入 {a.out}；每周的选择记录：{a.table}")


def cmd_news_pool(a) -> None:
    from .backtest.news_eval import pooled_report

    kt = pooled_report(a.csv, a.out)
    print(kt.to_string(index=False))
    print(f"\n报告：{a.out}")


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    pd.set_option("display.width", 160)
    p = argparse.ArgumentParser(prog="calcio_edge")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="下载 football-data.co.uk 意甲 / 意乙数据")
    f.add_argument("--seasons", default="1920-2627")
    f.add_argument("--out", default="data/raw")
    f.set_defaults(func=cmd_fetch)

    def model_args(sp):
        sp.add_argument("--data", default="data/raw")
        sp.add_argument("--half-life", type=float, default=240.0)
        sp.add_argument("--xg-weight", type=float, default=0.5)
        sp.add_argument("--prior-sd", type=float, default=0.30)
        sp.add_argument("--level-half-life", type=float, default=None, help="联赛进球水平的半衰期（天），不填 = 同 --half-life")
        sp.add_argument("--mkt-weight", type=float, default=0.0, help="市场评分：拟合目标里收盘价反推预期进球的权重（0–1）")
        sp.add_argument("--level-source", default="target", choices=["target", "goals"],
                        help="联赛进球水平用什么估：target = 拟合目标（进球 / xG / 收盘价混合）；goals = 只用实际进球（跟得快）")

    b = sub.add_parser("backtest", help="滚动回测 + 与 Pinnacle 开盘前 / 收盘比较 + CLV 模拟")
    model_args(b)
    b.add_argument("--start", required=True)
    b.add_argument("--calib-end", required=True)
    b.add_argument("--end", default=None)
    b.add_argument("--refit-days", type=int, default=7)
    b.add_argument("--edge-min", type=float, default=0.03)
    b.add_argument("--edge-max", type=float, default=0.25)
    b.add_argument("--out", default="reports/backtest")
    b.set_defaults(func=cmd_backtest)

    t = sub.add_parser("tune", help="超参数网格搜索")
    t.add_argument("--data", default="data/raw")
    t.add_argument("--start", required=True)
    t.add_argument("--end", required=True)
    t.add_argument("--refit-days", type=int, default=14)
    t.add_argument("--out", default="reports/tune.csv")
    t.set_defaults(func=cmd_tune)

    s = sub.add_parser("scan", help="扫描 Polymarket 意甲 / 意乙盘口（纸面交易）")
    model_args(s)
    # 扫描默认用回测推荐的模型参数（2026-12-07）：不加参数直接跑就是“自己的模型 vs Polymarket 卖价”
    s.set_defaults(half_life=MODEL_DEFAULTS["half_life"], xg_weight=MODEL_DEFAULTS["xg_weight"],
                   prior_sd=MODEL_DEFAULTS["prior_sd"], mkt_weight=MODEL_DEFAULTS["mkt_weight"],
                   level_half_life=MODEL_DEFAULTS["level_half_life"], level_source=MODEL_DEFAULTS["level_source"])
    s.add_argument("--pricing", default="model", choices=["model", "combo", "market", "blend"],
                   help="model = 自己的模型（+ 校准、新闻调整）和 Polymarket 卖价比较，不读博彩赔率（默认）；"
                        "combo = 模型 × Polymarket 中间价融合（系数来自 pm-backtest；回测没有更好，只作对照）；"
                        "market = 只用 Pinnacle 价格；blend = 模型和 Pinnacle 按 --w-model 融合")
    s.add_argument("--combo", default="data/pm_combo.json", help="融合系数文件（pm-backtest 生成）")
    s.add_argument("--calib", default="data/calibration.json", help="模型校准文件（calibrate / pm-backtest 生成）")
    s.add_argument("--no-calib", action="store_true", help="不用校准文件（旧的固定 θ / k、不拉伸）")
    s.add_argument("--no-tilt", action="store_true",
                   help="不加意大利联赛的比分形状修正（0-0 更少、一球差和接近比赛的平局更多；挑剔规则默认加）")
    s.add_argument("--leagues", default="serie_a,serie_b")
    s.add_argument("--bankroll", type=float, default=1000.0)
    s.add_argument("--edge-a", type=float, default=None,
                   help="意甲：含手续费的买入成本至少比公允价低多少才下（概率点）；默认 0.04（挑剔规则），combo 0.02")
    s.add_argument("--edge-b", type=float, default=None, help="意乙的门槛；默认 0.04（挑剔规则），combo 0.02")
    s.add_argument("--edge-max", type=float, default=0.12, help="优势超过这个数不下（模型和市场差太多，多半是模型漏了信息）")
    s.add_argument("--prob-band", default=SELECTIVE["prob_band"],
                   help="只做模型算出的胜率在这个区间的注；默认 0.30,0.70（挑剔规则），all = 0.08,0.92 只去掉极端尾部")
    s.add_argument("--kinds", default=SELECTIVE["kinds"],
                   help="只做这些盘口（1x2、total、btts、spread、team_total）；默认不做大小球（挑剔规则），all = 全部")
    s.add_argument("--act-window", default=SELECTIVE["act_window"],
                   help="只对离开球这么多小时的比赛下单，默认 1,3（挑剔规则：开赛前 2 小时左右）；all = 不限。其余比赛照样定价记录")
    s.add_argument("--maker-only-b", action="store_true", help="意乙只挂限价单、不直接买卖一（默认两种都给）")
    s.add_argument("--w-model", type=float, default=0.5, help="blend 模式下模型的权重")
    s.add_argument("--theta-a", type=float, default=None, help="意甲平局膨胀 θ；默认读校准文件")
    s.add_argument("--theta-b", type=float, default=None, help="意乙平局膨胀 θ；默认读校准文件")
    s.add_argument("--shrink-a", type=float, default=None, help="意甲总进球收缩 k；默认读校准文件")
    s.add_argument("--shrink-b", type=float, default=None, help="意乙总进球收缩 k；默认读校准文件")
    s.add_argument("--series-a", default=None)
    s.add_argument("--series-b", default=None)
    s.add_argument("--days-ahead", type=int, default=7)
    s.add_argument("--no-odds", action="store_true", help=argparse.SUPPRESS)  # 旧参数，等同 --pricing model
    s.add_argument("--market-only", action="store_true", help=argparse.SUPPRESS)  # 旧参数，等同 --pricing market
    s.add_argument("--availability", default=None, help="cli news 产出的阵容调整表")
    s.add_argument("--gamma-quotes", action="store_true", help="用 Gamma 的最优买卖价代替 CLOB 订单簿（更快，但不知道挂单数量）")
    s.add_argument("--log", default="logs/signals.csv")
    s.add_argument("--ledger", default="data/paper_trades.csv", help="模拟交易账本：每次扫描给出的吃单 / 挂单都记进去")
    s.add_argument("--no-ledger", action="store_true", help="这次扫描不记账本（只看看）")
    s.add_argument("--no-news", action="store_true",
                   help="不让 AI 读新闻，只用模型定价（默认会先对可能下单的比赛跑 news，再推荐）")
    s.add_argument("--news-out", default="data/availability.csv", help="默认读新闻时，AI 量化结果写到哪里")
    s.add_argument("--shadow-no-news", action="store_true",
                   help="用了 --availability 时，同时按不加新闻的模型再算一遍，记成对照（规则名不带“+新闻”）")
    s.add_argument("--availability-max-age-min", type=float, default=None,
                   help="阵容调整表比这么多分钟更旧就当作没有新闻（默认不检查；paper-run 传 90）")
    s.add_argument("--books", default="all", choices=["window", "all"],
                   help="all = 全部比赛读 CLOB 订单簿（默认，和以前一样）；window = 只读下单时段内的比赛，其余用 Gamma 的买一卖一（paper-run 用）")
    s.add_argument("--require-official", action="store_true",
                   help="没确认官方首发（阵容调整表 official_home / official_away）的比赛这一轮不下单（v2 首发后那一轮用）")
    s.set_defaults(func=cmd_scan)

    ps = sub.add_parser("paper-settle", help="模拟交易赛后结算（Polymarket 结算结果 + 挂单是否真成交 + 开赛价）并写评估报告")
    ps.add_argument("--ledger", default="data/paper_trades.csv")
    ps.add_argument("--out", default="reports/paper")
    ps.add_argument("--data", default="data/raw", help="本地比赛数据（Polymarket 拿不到比分时的后备）")
    ps.add_argument("--log", default="logs/signals.csv", help="信号日志（用来列出接下来的下单时段）")
    ps.add_argument("--redo", action="store_true", help="已结算的也按现在的口径重算（改了结算口径之后用）")
    ps.add_argument("--no-refresh", action="store_true", help="这次不自动更新赛果数据")
    ps.add_argument("--fixtures", default=FIXTURES, help=argparse.SUPPRESS)
    ps.set_defaults(func=cmd_paper_settle)

    pr = sub.add_parser("paper-run", help="一轮模拟交易：结算 → 开赛前 1–3 小时的比赛按挑剔规则扫描记账 → 更新报告（适合每小时跑）")
    pr.add_argument("--ledger", default="data/paper_trades.csv")
    pr.add_argument("--out", default="reports/paper")
    pr.add_argument("--data", default="data/raw")
    pr.add_argument("--log", default="logs/signals.csv")
    pr.add_argument("--force-scan", action="store_true", help="不管有没有比赛在时段内都扫描")
    pr.add_argument("--availability", default="data/availability.csv", help="AI 新闻量化结果（news 写、scan 读）")
    pr.add_argument("--no-news", action="store_true", help="不让 AI 读新闻，只用模型（记成内部对照“挑剔规则”）")
    pr.add_argument("--strict-exit", action="store_true", help="有一步失败就以非零状态退出（默认总是 0，和以前一样）")
    pr.add_argument("--no-refresh", action="store_true", help="这一轮不自动更新赛果数据")
    pr.add_argument("--fixtures", default=FIXTURES, help=argparse.SUPPRESS)
    pr.add_argument("--lock", default=RUN_LOCK, help=argparse.SUPPRESS)
    pr.add_argument("--run-log", default=RUN_LOG, help=argparse.SUPPRESS)
    pr.set_defaults(func=cmd_paper_run)

    pe = sub.add_parser("paper-eval", help="只读评估：收盘线价值、模型对比 Polymarket 中间价、新闻层、方向敞口、判定表（reports/paper/eval.md）")
    pe.add_argument("--ledger", default="data/paper_trades.csv")
    pe.add_argument("--log", default="logs/signals.csv")
    pe.add_argument("--log-dir", default="logs", help="AI 量化日志所在目录")
    pe.add_argument("--results", default="data/results_pm.csv", help="赛果缓存（从 Polymarket 已结束赛事取）")
    pe.add_argument("--no-fetch", action="store_true", help="不联网取赛果，只用缓存")
    pe.add_argument("--out", default="reports/paper")
    pe.set_defaults(func=cmd_paper_eval)

    pi = sub.add_parser("paper-import", help="把信号日志里某段时间的吃单 / 挂单补记进模拟交易账本")
    pi.add_argument("--since", required=True, help="扫描时间下限（UTC，和日志里的扫描时间同一写法）")
    pi.add_argument("--until", default=None, help="扫描时间上限（UTC）")
    pi.add_argument("--rule", required=True, help="账本里“规则”一栏写什么，例如 挑剔规则·不限时段")
    pi.add_argument("--log", default="logs/signals.csv")
    pi.add_argument("--ledger", default="data/paper_trades.csv")
    pi.set_defaults(func=cmd_paper_import)

    cal = sub.add_parser("calibrate", help="模型后处理参数（强弱拉伸 β、总进球收缩 k、平局膨胀 θ）滚动校准，scan 默认读取")
    model_args(cal)
    cal.set_defaults(half_life=MODEL_DEFAULTS["half_life"], xg_weight=MODEL_DEFAULTS["xg_weight"],
                     prior_sd=MODEL_DEFAULTS["prior_sd"], mkt_weight=MODEL_DEFAULTS["mkt_weight"],
                     level_half_life=MODEL_DEFAULTS["level_half_life"], level_source=MODEL_DEFAULTS["level_source"])
    cal.add_argument("--days", type=int, default=900,
                     help="用最近多少天的滚动预测来选参数（目标函数在 k 方向很平，窗口太短选出来的参数会跳；默认和 pm-backtest 的窗口一致）")
    cal.add_argument("--end", default=None, help="默认最新一场比赛的次日")
    cal.add_argument("--cache", default="data/cache")
    cal.add_argument("--out", default="data/calibration.json")
    cal.add_argument("--table", default="reports/calibration_table.csv")
    cal.set_defaults(func=cmd_calibrate)

    nw = sub.add_parser("news", help="伤停 + 新闻 LLM 抽取 + 官方首发 → 每场阵容调整")
    nw.add_argument("--leagues", default="serie_a,serie_b")
    nw.add_argument("--days", type=int, default=3)
    nw.add_argument("--hours", type=float, default=72.0, help="只看最近多少小时的新闻")
    nw.add_argument("--mode", default="team", choices=["team", "article"],
                    help="team = AI 按队量化（默认，用 glm-5.3-flash）；article = 逐篇抽取 + 球员数据（需要 API-Football 付费档）")
    nw.add_argument("--kappa", type=float, default=0.5, help="意甲：AI 量化结果的收缩系数（news-backtest 标定）")
    nw.add_argument("--kappa-b", type=float, default=0.5,
                    help="意乙的收缩系数：默认 0.5，和意甲一样（2026-12-09 用户决定加入新闻；2026 年 10–11 月回测里意乙的新闻层"
                         "没有把价格推向收盘价，κ* 0.15、90%% 区间 0–0.70，证据弱，模拟账本里有不加新闻的对照）")
    nw.add_argument("--recompute", action="store_true", help="不抓新闻、不调 LLM，用上次的 AI 量化结果按新的 κ / 方式重算")
    nw.add_argument("--news-mode", default="supremacy", choices=["supremacy", "full"],
                    help="supremacy = 只调整两队相对强弱、总进球不变（回测更好）；full = 两队进球各自调整")
    nw.add_argument("--workers", type=int, default=3, help="LLM 并发数")
    nw.add_argument("--no-roster", action="store_true", help="不从新闻里的预计 / 官方首发建球员名单")
    nw.add_argument("--per-team", type=int, default=8, help="每队最多交给 LLM 的新闻条数")
    nw.add_argument("--lineups", action="store_true", help="读取 75 分钟内开球比赛的官方首发")
    nw.add_argument("--within-hours", type=float, default=None, help="只量化这么多小时内开球的比赛（paper-run 用）")
    nw.add_argument("--after-hours", type=float, default=None,
                    help="只量化这么多小时以后才开球的比赛（paper-run 赛前那一轮用：跳过首发后那一轮已经量化过的比赛）")
    nw.add_argument("--official-xi", action="store_true",
                    help="75 分钟内开球的比赛先找官方首发（新闻搜索 formazioni ufficiali），找到就按官方首发量化")
    nw.add_argument("--no-llm", action="store_true")
    nw.add_argument("--budget", type=int, default=90, help="本次最多调用 API-Football 多少次（免费档每天 100 次）")
    nw.add_argument("--min-interval", type=float, default=6.5, help="两次 API-Football 请求的最小间隔（秒）")
    nw.add_argument("--cache", default="data/cache")
    nw.add_argument("--data", default="data/raw", help="历史数据目录（只用来补全球队名，没有也能跑）")
    nw.add_argument("--out", default="data/availability.csv")
    nw.add_argument("--log-dir", default="logs")
    nw.set_defaults(func=cmd_news)

    nb = sub.add_parser("news-backtest", help="新闻层回测：AI 量化的新闻能否把开盘前价格推向收盘价")
    nb.add_argument("--data", default="data/raw")
    nb.add_argument("--league", default="serie_a", choices=["serie_a", "serie_b"])
    nb.add_argument("--start", required=True)
    nb.add_argument("--end", required=True)
    nb.add_argument("--days", type=int, default=4, help="取比赛日前几天的新闻")
    nb.add_argument("--workers", type=int, default=3, help="LLM 并发数")
    nb.add_argument("--no-roster", action="store_true", help="不给 AI 新闻名单（对照组，复现第一版结果）")
    nb.add_argument("--replicate", type=int, default=1, help="第几次重复：>1 时同样的输入重新问 AI，估计输出本身的随机性")
    nb.add_argument("--cache", default="data/cache")
    nb.add_argument("--out", default="reports/news")
    nb.set_defaults(func=cmd_news_backtest)

    pmb = sub.add_parser("pm-backtest", help="自己的模型 vs Polymarket 当时的价格：历史回测（不用博彩赔率）")
    model_args(pmb)
    pmb.set_defaults(half_life=MODEL_DEFAULTS["half_life"], xg_weight=MODEL_DEFAULTS["xg_weight"],
                     prior_sd=MODEL_DEFAULTS["prior_sd"], mkt_weight=MODEL_DEFAULTS["mkt_weight"],
                     level_half_life=MODEL_DEFAULTS["level_half_life"], level_source=MODEL_DEFAULTS["level_source"])
    pmb.add_argument("--start", default="2025-08-01", help="回测从哪天开始下注（Polymarket 意甲盘口 2025-08 起有历史价格）")
    pmb.add_argument("--rules", default="model", help="下注规则：model = 模型价直接比卖价（默认）；加上 combo = 模型 × PM 融合做对照")
    pmb.add_argument("--calib", default="wf", choices=["wf", "none"],
                     help="wf = β / k / θ 每周用此前的滚动预测重新选（默认）；none = 旧的固定 θ / k、不拉伸")
    pmb.add_argument("--combo-from", default=None, help="融合系数从哪天的盘口开始积累（可以早于 --start，只用来拟合）")
    pmb.add_argument("--combo-edge", type=float, default=0.02, help="融合规则的门槛（融合价已校准，门槛可以低一些）")
    pmb.add_argument("--combo-out", default="data/pm_combo.json")
    pmb.add_argument("--calib-out", default="data/calibration.json")
    pmb.add_argument("--compare-old", action="store_true", help="同时跑诊断之前的旧版本做对照")
    pmb.add_argument("--prob-band", default=SELECTIVE["prob_band"],
                     help="只做模型算出的胜率在这个区间的注；默认 0.30,0.70（挑剔规则），all = 不限（旧版本对照不受影响）")
    pmb.add_argument("--no-tilt", action="store_true", help="不加意大利联赛的比分形状修正（挑剔规则默认加）")
    pmb.add_argument("--kinds", default=SELECTIVE["kinds"],
                     help="只做这些盘口；默认不做大小球（挑剔规则），all = 全部（旧版本对照不受影响）")
    pmb.add_argument("--end", default=None, help="默认今天")
    pmb.add_argument("--leagues", default="serie_a,serie_b")
    pmb.add_argument("--hours-before", default="2", help="开赛前几小时做决定，逗号分隔，如 24,2；默认 2（挑剔规则）")
    pmb.add_argument("--edge-a", type=float, default=SELECTIVE["edge"])
    pmb.add_argument("--edge-b", type=float, default=SELECTIVE["edge"])
    pmb.add_argument("--half-spread", type=float, default=None, help="买入价比中间价高多少；默认按盘口类型用实盘价差中位数的一半")
    pmb.add_argument("--refresh", action="store_true", help="重新抓赛事列表")
    pmb.add_argument("--cache", default="data/cache")
    pmb.add_argument("--out", default="reports/pm_backtest")
    pmb.set_defaults(func=cmd_pm_backtest)

    npool = sub.add_parser("news-pool", help="把几次新闻层回测合起来标定 κ（细网格 + 自助区间）")
    npool.add_argument("csv", nargs="+", help="news-backtest 输出的 csv")
    npool.add_argument("--out", default="reports/news/news_pooled.md")
    npool.set_defaults(func=cmd_news_pool)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    main(sys.argv[1:])
