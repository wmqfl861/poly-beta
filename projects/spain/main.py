#!/usr/bin/env python3
"""西甲 / 西乙 × Polymarket 预测工具 —— 命令行入口。

常用流程：
  python main.py doctor            # 检查依赖、key、各数据源连通性
  python main.py update            # 下载历史赛果 + xG
  python main.py fit               # 拟合模型
  python main.py backtest --div SP1 --start 2024-08-01 --end 2026-06-30
  python main.py news --days 4     # 抓新闻 + AI 抽取伤停
  python main.py news --days 4 --collect-only   # 只采集和预筛（不调大模型、不写库），看各队采到哪些文章
  python main.py scan --days 4 --paper   # 预测 + 对比 Polymarket + 记录模拟单
  python main.py settle            # 结算模拟单，看收益与 CLV
  python main.py demo              # 离线演示（不联网）
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from lpoly.config import load_config, secret


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("urllib3", "pdfminer", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_doctor(cfg: dict, args) -> None:
    import importlib

    import requests

    print("== Python 依赖 ==")
    for m, need in [("numpy", 1), ("pandas", 1), ("scipy", 1), ("requests", 1), ("yaml", 1), ("lxml", 1),
                    ("bs4", 1), ("dateutil", 1), ("pypdf", 0), ("polymarket_client", 0), ("py_clob_client", 0)]:
        try:
            importlib.import_module(m)
            print(f"  ✓ {m}")
        except ImportError:
            print(f"  {'✗' if need else '·'} {m}{'（必需）' if need else '（可选）'}")
    print("== 密钥（只显示是否已设置）==")
    keys = [cfg["odds_api"]["key_env"], cfg["football_data_org"]["key_env"], cfg["apifootball"]["key_env"],
            "POLYMARKET_PRIVATE_KEY"]
    keys += [p.get("api_key_env") for p in cfg["llm"]["providers"] if p.get("api_key_env")]
    for k in dict.fromkeys(keys):
        print(f"  {'✓' if secret(k) else '·'} {k}")
    print("== 数据源连通性 ==")
    checks = [
        ("football-data.co.uk", "https://www.football-data.co.uk/fixtures.csv", {}),
        ("Understat", "https://understat.com/getLeagueData/La_liga/%d" % cfg["history"]["current_season"],
         {"X-Requested-With": "XMLHttpRequest", "Referer": "https://understat.com/league/La_liga"}),
        ("ESPN esp.1", cfg["espn"]["base"] + "/esp.1/scoreboard", {}),
        ("ESPN esp.2", cfg["espn"]["base"] + "/esp.2/scoreboard", {}),
        ("Polymarket Gamma", cfg["polymarket"]["gamma_url"] + "/sports", {}),
        ("Polymarket CLOB", cfg["polymarket"]["clob_url"] + "/time", {}),
        ("GDELT", "https://api.gdeltproject.org/api/v2/doc/doc?query=laliga&mode=ArtList&format=json&maxrecords=1", {}),
    ]
    if not cfg["understat"].get("enabled", False):     # P1-8：默认关闭，不再去试
        checks = [c for c in checks if c[0] != "Understat"]
        print("  · Understat：已关闭（understat.enabled: false）")
    for name, url, headers in checks:
        try:
            r = requests.get(url, headers={"User-Agent": cfg["http"]["user_agent"], **headers}, timeout=15)
            print(f"  {'✓' if r.status_code == 200 else '✗'} {name}: HTTP {r.status_code}")
        except requests.RequestException as e:
            print(f"  ✗ {name}: {type(e).__name__}")
    try:
        geo = requests.get(cfg["polymarket"]["geoblock_url"], timeout=15).json()
        print(f"  · Polymarket 地区检查：blocked={geo.get('blocked')} country={geo.get('country')}")
    except (requests.RequestException, ValueError) as e:
        print(f"  · Polymarket 地区检查失败：{type(e).__name__}")
    print("== 各 key 实测 ==")
    ua = {"User-Agent": cfg["http"]["user_agent"]}
    k = secret(cfg["odds_api"]["key_env"])
    if k:
        try:   # /sports 不消耗 credits
            r = requests.get("https://api.the-odds-api.com/v4/sports", params={"apiKey": k}, headers=ua, timeout=15)
            print(f"  {'✓' if r.status_code == 200 else '✗'} The Odds API: HTTP {r.status_code}，本月剩余 credits {r.headers.get('x-requests-remaining')}")
        except requests.RequestException as e:
            print(f"  ✗ The Odds API: {type(e).__name__}")
    k = secret(cfg["football_data_org"]["key_env"])
    if k:
        try:
            r = requests.get(cfg["football_data_org"]["base"] + "/competitions/PD", headers={**ua, "X-Auth-Token": k}, timeout=15)
            name = r.json().get("currentSeason", {}).get("startDate") if r.status_code == 200 else r.text[:120]
            print(f"  {'✓' if r.status_code == 200 else '✗'} football-data.org: HTTP {r.status_code}（当前赛季开始 {name}）")
        except (requests.RequestException, ValueError) as e:
            print(f"  ✗ football-data.org: {type(e).__name__}")
    k = secret(cfg["apifootball"]["key_env"])
    if k:
        try:
            r = requests.get(cfg["apifootball"]["base"] + "/status", headers={**ua, "x-apisports-key": k}, timeout=15)
            js = r.json() if r.status_code == 200 else {}
            resp = js.get("response") or {}
            resp = resp if isinstance(resp, dict) else {}
            plan = (resp.get("subscription") or {}).get("plan")
            req = resp.get("requests") or {}
            ok = r.status_code == 200 and not js.get("errors")
            print(f"  {'✓' if ok else '✗'} API-Football: 计划 {plan}，今日 {req.get('current')}/{req.get('limit_day')} {js.get('errors') or ''}")
        except (requests.RequestException, ValueError) as e:
            print(f"  ✗ API-Football: {type(e).__name__}")
    from lpoly.news.llm import LLMClient
    llm = LLMClient(cfg["llm"])
    if not llm.available():
        print("  · 未配置大模型 key：news 命令不可用")
        return
    for p in llm.providers:
        extra = "，".join(f"{k}={v}" for k, v in (p.get("extra_body") or {}).items())
        print(f"  · 大模型 {p['name']}：{p['base_url']}  模型 {p['model']}" + (f"  {extra}" if extra else ""))
    if not args.llm:
        print("    （加 --llm 实际调用一次；思考等级 max 时一次可能要几十秒）")
        return
    for row in llm.probe():
        if row["ok"]:
            think = row["reasoning_tokens"]
            think_s = f"，其中思考{'约' if row['reasoning_estimated'] else ''} {think}" if think else ""
            cost = f"，约 ¥{row['cost']:.4f}" if row.get("cost") else ""
            print(f"  ✓ 大模型 {row['name']}:{row['model']} 返回 {row['json']}，用时 {row['seconds']:.0f} 秒，"
                  f"输入 {row['prompt_tokens']} / 输出 {row['completion_tokens']} tokens{think_s}{cost}")
        else:
            print(f"  ✗ 大模型 {row['name']}:{row['model']}：{row['error']}")


def _pipeline(cfg):
    from lpoly.pipeline import Pipeline
    return Pipeline(cfg)


# P3-3：会写数据库的命令同一时间只能跑一个（夜间任务和手动命令同时写时，后来的直接退出，不会等到 database is locked）
WRITE_COMMANDS = {"news", "predict", "scan", "settle", "cancel"}
_LOCK_HANDLE = None


def acquire_lock(data_dir: str | Path, wait_sec: float = 5.0):
    """对 data/.lock 加非阻塞文件锁；拿不到返回 None。进程结束时操作系统自动释放。"""
    import time
    try:
        import fcntl
    except ImportError:           # Windows 没有 fcntl：不加锁
        return True
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    fh = open(Path(data_dir) / ".lock", "a+")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except OSError:
            if time.time() - t0 >= wait_sec:
                fh.close()
                return None
            time.sleep(0.5)


def _horizon(args) -> dict:
    """--days / --hours 二选一（P3-2）：days=N 表示 N×24 小时。"""
    hours = getattr(args, "hours", None)
    days = getattr(args, "days", None)
    if hours is not None and days is not None:
        raise SystemExit("--days 和 --hours 只能给一个")
    if hours is not None:
        return {"days": max(1, int(-(-float(hours) // 24))), "hours": float(hours)}
    return {"days": 4 if days is None else int(days)}


def cmd_update(cfg, args):
    pl = _pipeline(cfg)
    df = pl.update_results()
    print(df.groupby(["div", "season"]).size().unstack(0).fillna(0).astype(int).to_string())


def cmd_estimate_priors(cfg, args):
    from pathlib import Path

    from lpoly.data.football_data import memberships
    from lpoly.model.dixon_coles import estimate_newcomer_priors
    pl = _pipeline(cfg)
    res = pl.results()
    pri = estimate_newcomer_priors(res, memberships(res))
    p = Path(cfg["paths"]["models_dir"]) / "newcomer_priors.json"
    p.write_text(json.dumps(pri, indent=1))
    print(json.dumps(pri, indent=1, ensure_ascii=False))
    print(f"已保存到 {p}（之后 fit 会自动使用）")


def cmd_estimate_betas(cfg, args):
    from pathlib import Path

    from lpoly import backtest as bt
    from lpoly.data.apifootball import APIFootball, BudgetExhausted
    from lpoly.data.football_data import memberships
    from lpoly.model.lineup_betas import build_samples, fit_betas
    pl = _pipeline(cfg)
    af_cfg = cfg["apifootball"]
    af = APIFootball(pl.http, secret(af_cfg["key_env"]), af_cfg["base"], af_cfg["daily_budget"],
                     Path(cfg["paths"]["data_dir"]) / "apifootball_usage.json")
    if not af.available():
        print("未设置 APIFOOTBALL_KEY")
        return
    res = pl.results()
    adj = cfg["adjustments"]
    samples, preds = [], []
    try:
        for div in args.divs:
            league = cfg["leagues"][div]["apifootball_id"]
            for season in af_cfg["seasons"]:
                print(f"{div} {season}/{season + 1}：读取伤停与球员数据（今日已用 {af.used_today()} 次）……")
                smp = build_samples(af, pl.reg, league, season, adj["position_att_weight"], adj["position_def_weight"])
                if smp.empty:
                    continue
                samples.append(smp)
                start = pd.Timestamp(f"{season}-07-01")
                preds.append(bt.walk_forward(res, div, start, start + pd.Timedelta(days=365), cfg["model"],
                                             memberships(res), cfg["model"]["newcomer_priors"], refit_days=14))
    except BudgetExhausted as e:
        print(f"{e}。已下载的数据都已缓存，明天再运行本命令会接着下载。")
    if not samples:
        print("没有可用样本")
        return
    out = fit_betas(pd.concat(samples, ignore_index=True), pd.concat(preds, ignore_index=True))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if "beta_att" in out:
        path = Path(cfg["paths"]["models_dir"]) / "adjust_betas.json"
        path.write_text(json.dumps(out, indent=1))
        print(f"已保存到 {path}；之后 predict/scan 会自动使用（默认值 β_att={adj['beta_att']}, β_def={adj['beta_def']}）")


def cmd_fit(cfg, args):
    pl = _pipeline(cfg)
    fx = pl.fixtures(days=10)
    models = pl.fit(fixtures=fx)
    for div, m in models.items():
        r = pd.DataFrame({"攻": m.attack, "防": m.defence, "有效场次": m.eff_matches})
        r["净"] = r["攻"] + r["防"]
        print(f"\n== {div}（μ={m.mu:.3f}, 主场={m.home_adv:.3f}, ρ={m.rho:.3f}, δ={m.draw_infl:.3f}, "
              f"双方进球形状 θ={getattr(m, 'btts_tilt', 0.0):.3f}）==")
        print(r.sort_values("净", ascending=False).round(3).to_string())


def cmd_backtest(cfg, args):
    from lpoly import backtest as bt
    from lpoly.data.football_data import memberships
    pl = _pipeline(cfg)
    res = pl.results()
    pri = dict(cfg["model"]["newcomer_priors"])
    if args.grid:
        g = bt.grid_search(res, args.div, args.start, args.end, cfg["model"], memberships(res), pri)
        print(g.to_string(index=False))
        return
    if args.value:
        preds = bt.walk_forward(res, args.div, args.start, args.end, cfg["model"], memberships(res), pri, args.refit_days)
        ev = bt.evaluate(preds)
        rng = tuple(cfg["betting"].get("model_prob_range") or (0.0, 1.0))
        st = bt.value_study(preds, cfg["betting"]["min_edge_pts"], cfg["betting"]["min_ev"], rng)
        mk = ev.get("1x2_market_close") or {}
        print(f"{args.div} {args.start} ~ {args.end}：{len(preds)} 场。胜平负 RPS 模型 {ev['1x2_model']['rps']}，"
              f"收盘赔率 {mk.get('rps', '—')}（越小越准）；大小 2.5 对数损失 模型 "
              f"{ev.get('ou25_model_logloss_same_games', '—')}，收盘 {ev.get('ou25_market_logloss_same_games', '—')}")
        print(f"模型概率在 {rng[0]:.0%}–{rng[1]:.0%}、比去水收盘概率高 {cfg['betting']['min_edge_pts'] * 100:.1f} 个点以上、"
              f"按收盘价期望收益 ≥ {cfg['betting']['min_ev']:.0%} 的都下 1 注：共 {st.get('n_bets', 0)} 笔")
        for name, t in st.get("tables", {}).items():
            print(f"\n== {name} ==")
            print(t.to_string(index=False))
        if st.get("open"):
            print("\n按开盘价下注（只有胜平负）：", st["open"])
        print("\n“命中-收盘”= 实际命中率 − 收盘价隐含概率（± 为 95% 区间）。大于 0 且区间不跨 0，才说明模型看到了市场没看到的东西。"
              "\n收益(去水公平价) 接近在 Polymarket 按公平价挂单成交的情形；收益(Pinnacle收盘价) 含博彩公司利润。")
        return
    if args.disagree:
        preds = bt.walk_forward(res, args.div, args.start, args.end, cfg["model"], memberships(res), pri, args.refit_days)
        st = bt.disagreement_study(preds, args.threshold)
        print(f"{args.div} {args.start} ~ {args.end}：{st['matches']} 场比赛，模型比去水收盘赔率高出 "
              f"{args.threshold * 100:.0f} 个百分点以上的有 {st['n']} 条")
        for name, t in st.get("tables", {}).items():
            print(f"\n== {name} ==")
            print(t.to_string(index=False))
        print("\n收益按去水后的公平价计算（不含博彩利润和 Polymarket 手续费），只用来比较两个方向。"
              "“命中-市场”为实际命中率减市场平均概率，± 后为 95% 区间。")
        return
    preds = bt.walk_forward(res, args.div, args.start, args.end, cfg["model"], memberships(res), pri, args.refit_days)
    ev = bt.evaluate(preds)
    print(json.dumps(ev, indent=1, ensure_ascii=False))
    print("开盘下注 / 收盘 CLV 模拟：", bt.clv_simulation(preds, cfg["betting"]["min_ev"]))


def cmd_absence_study(cfg, args):
    """伤停信息值多少：滚动回测 + ESPN 比赛大名单，重估缺阵系数，并在 Polymarket 价格上按当前规则回测。"""
    from lpoly import absence_study as AS
    from lpoly import backtest as bt
    from lpoly.data.football_data import memberships
    pl = _pipeline(cfg)
    dd = Path(cfg["paths"]["data_dir"])
    if not (dd / "lineups.pkl").exists():
        print("没有历史名单：先运行 python main.py lineups")
        return
    L = pd.read_pickle(dd / "lineups.pkl")
    E = pd.read_pickle(dd / "lineups_events.pkl")
    res = pl.results()
    pri = dict(cfg["model"]["newcomer_priors"])
    print("滚动回测中（约半分钟）……")
    preds = pd.concat([bt.walk_forward(res, d, args.start, datetime.now().strftime("%Y-%m-%d"), cfg["model"],
                                       memberships(res), pri, 7).assign(div=d) for d in pl.divs], ignore_index=True)
    hist = pd.read_pickle(dd / "pm_hist.pkl") if (dd / "pm_hist.pkl").exists() else None
    bc = cfg["betting"]
    r = AS.run(preds, L, E, hist, {"min_gap": bc["min_edge_pts"], "min_ev": bc["min_ev"],
                                   "prob_range": bc.get("model_prob_range") or (0.0, 1.0), "sides": bc.get("sides", "both")})
    pd.set_option("display.width", 250)
    print(f"\n能对上 ESPN 比赛大名单的比赛 {r['n']} 场。")
    print(f"全样本系数：beta_att = {r['beta_att']:.3f} ± {r['se_att']:.3f}，beta_def = {r['beta_def']:.3f} ± {r['se_def']:.3f}"
          f"（现在用 {cfg['adjustments']['beta_att']} / {cfg['adjustments']['beta_def']}）")
    print("\n逐季（只用往季估计）的系数：")
    print(r["coefs"].to_string(index=False))
    print("\n样本外准确度变化（×10⁻³，负 = 更准）：")
    print(r["accuracy"].to_string(index=False))
    bn = r["bench"]
    print("\n常规首发进了大名单但没首发（坐替补席，多半是轮换），和“没进大名单”一起估计：")
    print(f"  每场每队坐替补的常规首发平均占 {bn['mean_share']:.1%}，有常规首发坐替补的场次占 {bn['share_any']:.0%}")
    print(f"  没进大名单：beta_att = {bn['absent_att']:.3f}，beta_def = {bn['absent_def']:.3f}")
    print(f"  坐替补：    beta_att = {bn['beta_att']:.3f} ± {bn['se_att']:.3f}，beta_def = {bn['beta_def']:.3f} ± {bn['se_def']:.3f}")
    print(f"  坐替补的影响 / 没进大名单的影响：进攻 {bn['ratio_att']:.0%} ± {bn['ratio_att_se']:.0%}，"
          f"防守 {bn['ratio_def']:.0%} ± {bn['ratio_def_se']:.0%}"
          f"（现在“可能被轮换”按 {cfg['adjustments']['status_p_out'].get('rotation_risk')} 计）")
    print("  在缺阵之外再加坐替补，样本外准确度变化（×10⁻³，负 = 更准；首发要开球前约 1 小时才公布）：")
    print(bn["accuracy"].to_string(index=False))
    if "polymarket" in r:
        print("\nPolymarket 真实成交价，当前下注规则（缺阵按“赛前一天全部读准”的上限）：")
        print(r["polymarket"].to_string(index=False))


def cmd_pm_backtest(cfg, args):
    from lpoly import backtest as bt
    from lpoly.data.football_data import memberships
    from lpoly.poly.history import in_bt_lines, update_history
    pl = _pipeline(cfg)
    path = Path(cfg["paths"]["data_dir"]) / "pm_hist.pkl"
    warn_missing = False
    if args.no_update and path.exists():
        hist = pd.read_pickle(path)
    else:
        hist = update_history(pl.gamma, pl.clob, path)
        n_new, n_miss = hist.attrs.get("n_new", 0), hist.attrs.get("n_missing", 0)
        print(f"价格历史：新增 {n_new} 个代币，取不到价格 {n_miss} 个（取不到的没有写入，下次再试）")
        if n_new and n_miss / n_new > 0.20:
            print(f"！！警告：{n_miss / n_new:.0%} 的新代币取不到价格，价格接口可能又改版了；这次的样本外复查不可信")
            warn_missing = True
    if hist.empty:
        print("没有取到 Polymarket 历史盘口")
        return 1 if warn_missing else None
    hist_all = hist
    hist = hist[in_bt_lines(hist)]          # 主结论只看回测覆盖的盘口线（和 s1208 定规则时一样）
    if args.since:
        hist = hist[pd.to_datetime(hist["kickoff"], utc=True) >= pd.Timestamp(args.since, tz="UTC")]
        if hist.empty:
            print(f"{args.since} 以后还没有已结束的 Polymarket 比赛")
            return
    res = pl.results()
    start = (pd.Timestamp(hist["kickoff"].min()).tz_convert(None) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    end = datetime.now().strftime("%Y-%m-%d")
    pri = dict(cfg["model"]["newcomer_priors"])
    preds = pd.concat([bt.walk_forward(res, d, start, end, cfg["model"], memberships(res), pri, 7).assign(div=d)
                       for d in pl.divs], ignore_index=True)
    bc = cfg["betting"]
    rng = tuple(bc.get("model_prob_range") or (0.0, 1.0))
    st = bt.polymarket_study(hist, preds, bc["min_edge_pts"], bc["min_ev"], rng, sides=bc.get("sides", "both"))
    if not st.get("n_markets"):
        print("历史盘口和模型预测没对上")
        return
    pd.set_option("display.width", 250)
    B = st["bets"]
    if not B.empty:
        win = bc.get("kickoff_window_hours")
        hz = "开球前24小时" if win and win[0] <= 24 <= win[1] else "开球前3小时"
        g = B[B["下单"] == hz]
        if not g.empty:
            n, p, hit = len(g), g["p"].mean(), g["y"].mean()
            se = (p * (1 - p) / n) ** 0.5
            coef = dict(zip(st["info"]["下单"], st["info"]["模型系数"])).get(hz, "—") if not st["info"].empty else "—"
            edge = (hit - p) - 1.96 * se > 0
            print(f"【结论】{hz.replace('开球前', '开球前 ').replace('小时', ' 小时')}：{n} 笔，买入价 {p:.1%}，实际命中 {hit:.1%}（{(hit - p) * 100:+.1f}±{196 * se:.1f} 个点），"
                  f"挂单收益 {g['pnl_maker'].mean():+.1%}，吃单收益 {g['pnl_taker'].mean():+.1%}，模型系数 {coef}。"
                  + ("命中率显著高于价格，值得进一步检验。" if edge else "还没有额外胜率。") + "\n")
    print(f"Polymarket 已结束比赛 {st['n_games']} 场、{st['n_markets']} 个盘口（{st['first']:%Y-%m-%d} ~ {st['last']:%Y-%m-%d}）。"
          f"规则：模型概率在 {rng[0]:.0%}–{rng[1]:.0%}、比价格高 {bc['min_edge_pts'] * 100:.1f} 个点以上、期望收益 ≥ {bc['min_ev']:.0%}"
          + ("、只买“是 / 大球 / 第一个队方向”" if bc.get("sides") == "first" else "") + "，每注 1 单位。")
    for name, t in st["tables"].items():
        print(f"\n== {name} ==")
        print(t.to_string(index=False))
    if "line" in hist_all and len(hist_all) > len(hist):     # P1-4：全部盘口线（含回测没覆盖的）按线看
        st_all = bt.polymarket_study(hist_all, preds, bc["min_edge_pts"], bc["min_ev"], rng, sides=bc.get("sides", "both"))
        if "按盘口线" in st_all.get("tables", {}):
            print("\n== 全部盘口线（含回测没覆盖的），开球前 24 小时，按盘口线 ==")
            print(st_all["tables"]["按盘口线"].to_string(index=False))
    print("\n== 模型相对价格有没有额外信息（命中 ~ 价格 + 模型 的逻辑回归）==")
    print(st["info"].to_string(index=False))
    print("\n== Polymarket 开球前 1 小时价格的校准（是 / 大球 / 主队方向那一边）==")
    print(st["calibration"].to_string())
    print("\n“命中-价格”大于 0 且区间不跨 0，才说明比 Polymarket 价格看得更准。挂单收益假设在成交价挂单并成交（偏乐观），"
          "吃单收益按成交价 +1 分再付手续费（偏保守）。模型系数接近 0 说明模型没有价格以外的信息。")
    return 1 if warn_missing else None


def cmd_lineups(cfg, args):
    from datetime import date as _date
    from lpoly.data.lineup_history import crawl
    pl = _pipeline(cfg)
    path = Path(cfg["paths"]["data_dir"]) / "lineups.pkl"
    df = crawl(pl.espn, pl.reg, path, start=_date.fromisoformat(args.start), workers=args.workers)
    if df.empty:
        print("没有取到阵容")
        return
    n = df.groupby("div")["event_id"].nunique().to_dict()
    print(f"阵容已保存到 {path}：{n}（场次），共 {len(df)} 行球员记录")


def _print_collect_summary(cfg, s: dict) -> None:
    """news --collect-only 的输出（中文队名、北京时间）。"""
    from lpoly.teams import zh
    tz = cfg.get("display_tz", "Asia/Shanghai")
    tot = sum(v["n"] for v in s["per_team"].values())
    off = sum(v["official"] for v in s["per_team"].values())
    kept = sum(v["kept"] for v in s["per_team"].values())
    new = sum(v["new"] for v in s["per_team"].values())
    print(f"只采集和预筛（--collect-only）：不调大模型、不写库。比赛 {s['matches']} 场、球队 {len(s['teams'])} 支；"
          f"采到（文章×球队）{tot} 篇，其中俱乐部官网 {off} 篇；预筛后 {kept} 篇，其中还没抽取过的 {new} 篇"
          + (f"；按 news.blocked_domains 丢掉 {s['n_blocked']} 篇" if s.get("n_blocked") else ""))
    if s.get("structured"):
        print("伤停名单（只统计、不写库）：" + "，".join(f"{k} {v} 条" for k, v in sorted(s["structured"].items())))
    if s.get("team_feeds"):
        print("\n俱乐部官网 RSS（本次有比赛的球队；“窗口内”= news.lookback_hours 以内）：")
        for t, st in s["team_feeds"].items():
            if st["items"] is None:
                print(f"  {zh(t)}：取不到（{st['url']}）")
            else:
                print(f"  {zh(t)}：共 {st['items']} 条，窗口内 {st['recent']} 条（一线队 {st['first_team']}、滤掉 {st['excluded']}）")
    if s.get("excluded"):
        print("\n窗口内被当成“非一线队”滤掉的条目（俱乐部官网和专写一队的媒体源）：")
        for t, title, why in s["excluded"]:
            print(f"  {zh(t)}：{title[:80]}（命中“{why}”）")
    others = {u: n for u, n in s.get("feed_counts", {}).items() if u not in {x["url"] for x in s.get("team_feeds", {}).values()}}
    if others:
        print("\n媒体 RSS（这次解析出的条数）：" + "，".join(f"{u.split('//')[-1][:60]} {'取不到' if n is None else n}"
                                                for u, n in others.items()))
    if s.get("per_domain"):
        print("\n按来源域名（文章×球队）：" + "，".join(f"{d} {n}" for d, n in s["per_domain"].items()))
    print("\n各队（[官网] = 俱乐部官网 RSS；“预筛掉” = 不会交给大模型；“已抽取” = 以前处理过、这次不再调用）：")
    for t in s["teams"]:
        v = s["per_team"][t]
        if not v["n"]:
            continue
        print(f"  {zh(t)}：{v['n']} 篇（官网 {v['official']}），预筛后 {v['kept']}，新 {v['new']}")
        for r in v["articles"]:
            when = pd.Timestamp(r["published"]).tz_convert(tz).strftime("%m-%d %H:%M") if r["published"] is not None else "时间不明"
            tag = "[官网]" if r["official"] else "      "
            note = "" if r["kept"] else "（预筛掉）"
            note += "（已抽取）" if r["done"] else ""
            print(f"     {tag} {when} {r['title'][:78]}（{r['domain']}）{note}")
    empty = [zh(t) for t in s["teams"] if not s["per_team"][t]["n"]]
    if empty:
        print("\n没有文章的球队：" + "、".join(empty))
    if s.get("health"):
        print("\n本次运行的数据情况：")
        for h in s["health"]:
            print(f"  - ！{h}")


def cmd_news(cfg, args):
    hz = _horizon(args)          # 先检查参数，再打开数据库
    pl = _pipeline(cfg)
    fx = pl.fixtures(**hz)
    collect_only = bool(getattr(args, "collect_only", False))
    if fx.empty:
        print("未来几天没有比赛" + ("（--collect-only：不调大模型、不写库）" if collect_only else ""))
        return
    from lpoly.teams import zh
    if collect_only:
        _print_collect_summary(cfg, pl.run_news(fx, collect_only=True))
        return
    stats = pl.run_news(fx)
    pf = getattr(pl, "news_prefilter", None)
    if pf and (pf.get("kept") or pf.get("skipped")):
        print(f"新闻预筛：交给大模型 {pf['kept']} 篇（文章×球队），跳过 {pf['skipped']} 篇（没提到本队球员、也没有名单类关键词）")
    for match, s in stats.items():
        name = " vs ".join(zh(x) for x in match.split(" vs "))
        print(f"{name:24s} {s}")
    hits = getattr(pl, "news_guard_hits", [])
    print(f"大名单保险：这次触发 {len(hits)} 次" + (f"，丢弃 {sum(h['n'] for h in hits)} 条“不在大名单”事实" if hits else ""))
    for h in hits:
        print(f"  {zh(h['team'])}：{h['title'][:80]}（{h['domain']}，{h['n']} 条）")
    llm = getattr(pl, "last_llm", None)
    if llm is not None:
        for line in llm.usage_lines():
            print("大模型用量：" + line)
        dead = llm.dead_reason()
        if dead:
            print(f"注意：大模型全部停用，新闻没有处理完 —— {dead}")
    health = list(dict.fromkeys(pl.health))
    if health:
        print("本次运行的数据情况：")
        for h in health:
            print(f"  - ！{h}")


def cmd_news_check(cfg, args):
    pl = _pipeline(cfg)
    r = pl.news_check(days=args.days)
    if not r.get("n"):
        print(r.get("note", "没有可核对的数据"))
        return
    print(f"核对 {r['matches']} 场、{r['n']} 人次常规首发（开球前约 24 小时的判断 vs ESPN 赛后大名单）")
    print(f"实际没进大名单 {r['absent_rate']:.1%}；判断的 Brier 分数 {r['brier']}（什么都不判断 {r['brier_no_info']}，越小越好）")
    print(f"真缺阵里判断为缺阵（p≥0.5）的比例（召回）{r['recall']}；判断为缺阵里真缺阵的比例（准确）{r['precision']}")
    print(f"按进攻重要度加权：实际缺 {r['weighted_att_absent']}，判断缺 {r['weighted_att_predicted']}")
    pd.set_option("display.width", 200)
    print("\n按来源：")
    print(r["calibration"].to_string(index=False))
    if not r["misses"].empty:
        from lpoly.teams import zh
        tz = cfg.get("display_tz", "Asia/Shanghai")
        m = r["misses"].copy()
        parts = m["match_key"].str.split("|")
        show = pd.DataFrame({
            "开球(北京时间)": pd.to_datetime(m["kickoff"], utc=True).dt.tz_convert(tz).dt.strftime("%m-%d %H:%M"),
            "比赛": [f"{zh(p[1])} vs {zh(p[2])}" for p in parts], "球队": m["team"].map(zh), "球员": m["player"],
            "赛前缺阵概率": m["p_out"].round(2), "来源": m["sources"]})
        print("\n漏判（实际没进名单、赛前判断 < 0.5），按重要度排序：")
        print(show.to_string(index=False))


def cmd_predict(cfg, args, scan_mode: str | None = None, confirm: bool = False):
    from lpoly.report import predictions_table, write_report
    hz = _horizon(args)          # 先检查参数，再打开数据库
    pl = _pipeline(cfg)
    fx = pl.fixtures(**hz)
    if fx.empty:
        print("未来几天没有比赛")
        return
    models = {} if args.refit else pl.load_models()
    if args.refit or not models:
        models = pl.fit(fixtures=fx)
    elif scan_mode in ("paper", "live") and not getattr(args, "allow_stale_model", False):
        age = pl.model_age_days(models)
        if age is not None and age > 3:     # P1-2：夜间 fit 失败时不能拿旧模型记模拟单
            raise RuntimeError(f"模型已 {age} 天没更新，先运行 fit（确实要用旧模型时加 --allow-stale-model）")
        stale = pl.stale_results()
        if stale:                           # 每晚都重拟合，模型日期是新的，但数据可能早就断了
            raise RuntimeError("；".join(stale) + "，先运行 update（确实要照旧数据算时加 --allow-stale-model）")
    preds = pl.predict(fx, models, use_adjustments=not args.no_adjust)
    scan = None
    if scan_mode is not None:
        scan = pl.scan(preds, mode=scan_mode, confirm=confirm)
    tz = cfg.get("display_tz", "Asia/Shanghai")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(predictions_table(preds, tz).drop(columns=["缺阵(概率·来源)"]).to_string(index=False))
    if scan is not None:
        from lpoly.report import candidates_table
        ct = candidates_table(scan["candidates"], tz)
        print(f"\n匹配到 Polymarket 比赛 {scan['n_games']} 场；下注建议 {len(ct)} 笔；资金 {scan['bankroll']:.2f}")
        if not ct.empty:
            print(ct.to_string(index=False))
        if scan.get("reviews"):
            from lpoly.report import reviews_table
            rt = reviews_table(scan["reviews"], tz)
            print(f"\n大分歧复核（模型比市场高出 {cfg['review']['threshold_pts'] * 100:.0f} 个百分点以上，共 {len(rt)} 条；详细检查见报告）")
            print(rt.to_string(index=False))
            llm = getattr(pl, "last_llm", None)
            for line in (llm.usage_lines() if llm is not None else []):
                print("大模型用量（新闻复核）：" + line)
        if scan["unmatched"]:
            print(f"未匹配到预测的 Polymarket 比赛：{len(scan['unmatched'])} 场（详见报告）")
        if scan.get("failed"):        # P3-3：记单失败不再只打日志
            print(f"\n！！没记上的单 {len(scan['failed'])} 笔：")
            for x in scan["failed"]:
                print(f"  {x['label']}（{x['match']}）：{x['error']}")
    path = write_report(preds, scan, cfg["paths"]["reports_dir"], tz, meta=pl.report_meta())
    print(f"\n报告：{path}")


def cmd_scan(cfg, args):
    if args.live and not args.confirm:
        print("实盘需要同时加 --confirm；并在 config.yaml 打开 polymarket.live.enabled")
        return
    mode = "live" if args.live else "paper" if args.paper else "none"
    cmd_predict(cfg, args, scan_mode=mode, confirm=args.confirm)


def cmd_settle(cfg, args):
    pl = _pipeline(cfg)
    print(json.dumps(pl.settle(), indent=1, ensure_ascii=False))


def cmd_cancel(cfg, args):
    """P1-9：作废还没开球的注单（先列清单，加 --yes 才执行）。"""
    from lpoly.report import zh_team_name
    if not args.not_started:
        print("只能作废还没开球的注单：请加 --not-started")
        return
    pl = _pipeline(cfg)
    rows = pl.cancel_candidates(args.strategy, args.match, args.mode)
    tz = cfg.get("display_tz", "Asia/Shanghai")
    if not rows:
        print("没有符合条件的未开球注单")
        return
    print(f"将作废 {len(rows)} 笔（策略 {args.strategy}{'，比赛 ' + args.match if args.match else ''}）：")
    for b in rows:
        ko = pd.Timestamp(b.get("kickoff_actual") or b["kickoff"]).tz_convert(tz).strftime("%m-%d %H:%M")
        print(f"  #{b['id']} 北京时间 {ko} {zh_team_name(b['home'])} vs {zh_team_name(b['away'])} {b['label']} "
              f"{b['status']} {b['stake']:.2f} USDC")
    if not args.yes:
        print("没有执行。确认无误后加 --yes 再运行一次。")
        return
    n = pl.cancel([b["id"] for b in rows], args.reason)
    print(f"已作废 {n} 笔（status=cancelled，pnl=0）")


def cmd_cache_prune(cfg, args):
    from lpoly.util.http import cache_prune
    r = cache_prune(cfg["paths"]["cache_dir"], args.days, dry_run=args.dry_run)
    print(("（只统计，没删）" if args.dry_run else "") +
          f"超过 {args.days:g} 天的缓存：删除 {r['deleted']} 个（{r['deleted_mb']} MB），"
          f"挪进 permanent/ {r['moved_permanent']} 个（RFEF 公告、已完赛 ESPN 摘要）；保留 {r['kept']} 个较新的")


def cmd_perf(cfg, args):
    pl = _pipeline(cfg)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    for title, tag in (("普通注单", None), ("大分歧模拟单（复核通过、固定小额）", "disagree")):
        tables = pl.performance_tables(args.mode, tag, args.strategy)
        print(f"\n######## {title}{'（策略 ' + args.strategy + '）' if args.strategy else ''} ########")
        if not tables:
            print("还没有已结算的注单" + (f"；未结算 {pl.open_bets(args.strategy)} 笔" if tag is None else ""))
            continue
        for name, t in tables.items():
            print(f"\n== {name} ==")
            print(t.to_string(index=False))
    fb = pl.fill_basis_table(args.mode, args.strategy)          # P0-4
    if not fb.empty:
        print("\n== 挂单成交口径对比（普通注单；三种口径并排，s1208 的原记录不改写）==")
        print(fb.to_string(index=False))
    clv = pl.decision_clv_table(args.strategy)                  # P1-10
    if not clv.empty:
        print("\n== 决策时点 CLV（收盘中间价 − 决策时中间价；全部候选，不只是成交的）==")
        print(clv.to_string(index=False))
    for line in pl.evidence_summary(args.strategy, args.mode):  # P2-1
        print(line)
    mm = pl.mismatch_bets(args.strategy)                        # P1-6
    if not mm.empty:
        print(f"\n！！和 Polymarket 结算价对不上的注单 {len(mm)} 笔（不计入上面的统计，请人工核对）：")
        print(mm.to_string(index=False))
    print("\n命中率要和“盈亏平衡命中率”（平均含费买入价）比，不是和 50% 比；“命中-平衡”± 后为 95% 区间，"
          "区间跨过 0 说明还看不出真假。CLV = 开球前最后价格 − 买入价，正数说明买得比市场最后的看法便宜。"
          "作废的单（status=cancelled，用 cancel 命令）和早先版本记为无法结算的单（void）不计入任何统计。")


def cmd_shadow_eval(cfg, args):
    """P2-2：对照组记账（只记账、不下注）。"""
    pl = _pipeline(cfg)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    t = pl.shadow_eval(args.strategy, (args.lo, args.hi), args.since)
    print(f"对照组（策略 {args.strategy or '全部'}{'，' + args.since + ' 以后' if args.since else ''}；每笔 1 单位，按决策时卖价加手续费）")
    print(t.to_string(index=False))
    print("\nA 组不看模型、不下注、不进资金，只用来衡量模型在这套规则里有没有用：B 组比 A 组好，才说明模型挑单有价值；"
          "C 组和 B 组的差别来自成交口径（挂单能不能成交）。样本少于几百笔时区间很宽，只看方向。")


def cmd_review_stats(cfg, args):
    pl = _pipeline(cfg)
    st = pl.review_stats()
    if not st.get("n"):
        print("还没有大分歧记录：scan 加 --paper 运行后才会记录")
        return
    print(f"大分歧记录 {st['n']} 条，已结算 {st['settled']} 条；复核结论：{st['status']}")
    for x in st.get("excluded") or []:
        why = x.get("invalid_reason") or "和 Polymarket 结算价对不上"
        print(f"  不计入：#{x['id']} {x['match_key']} {x['label']}（{why}）")
    for name, t in st.get("tables", {}).items():
        print(f"\n== {name} ==")
        print(t.to_string(index=False))
    if st["settled"]:
        print("\n“按模型下注收益”与“反着下注收益”都按首次发现时的最优卖价（含吃单费）计算，每 1 USDC 的平均收益；"
              "CLV = 开球前最后价格 − 首次发现时中间价。样本少于 100 条时结论很不稳定。")


def cmd_dump_sports(cfg, args):
    pl = _pipeline(cfg)
    for s in pl.gamma.sports():
        code = str(s.get("sport", "")).lower()
        if args.all or code in cfg["polymarket"]["sport_codes"].values() or "liga" in json.dumps(s).lower():
            print(json.dumps({k: s.get(k) for k in ("sport", "tags", "series", "resolution")}, ensure_ascii=False))


def cmd_dump_markets(cfg, args):
    from lpoly.poly.mapping import map_market
    pl = _pipeline(cfg)
    pmc = cfg["polymarket"]
    for div in ([args.div] if args.div else pl.divs):
        games = pl.gamma.games(div, pmc["sport_codes"][div], pmc["tag_ids"].get(div), pmc["lookahead_days"])
        print(f"\n===== {div}: {len(games)} 场 =====")
        for g in games:
            print(f"\n{g.title} | 主={g.home} 客={g.away} | {g.kickoff} | {len(g.markets)} 个盘口")
            if not (g.home and g.away):
                print("  !! 队名未匹配，请补 team_aliases.yaml")
                continue
            for m in g.markets:
                outs, why = map_market(m, g.home, g.away, pl.reg, 0.05, g.home_raw, g.away_raw, g.home_abbr, g.away_abbr)
                desc = "; ".join(f"{o.outcome_name}→{o.outcome.label(g.home, g.away)}" for o in outs) or f"跳过：{why}"
                print(f"  [{m.get('sportsMarketType')}] {m.get('question')} line={m.get('line')} :: {desc}")


def cmd_demo(cfg, args):
    from lpoly.demo import run_demo
    run_demo(cfg, cfg["paths"]["reports_dir"])


def main(argv=None, chdir: bool = False):
    ap = argparse.ArgumentParser(description="西甲 / 西乙 × Polymarket 预测工具")
    ap.add_argument("--config", default=None, help="配置文件（默认 ./config.yaml）")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("doctor", help="检查依赖、key、连通性")
    d.add_argument("--llm", action="store_true", help="实际调用一次大模型")
    sub.add_parser("update", help="下载/更新历史赛果与 xG")
    sub.add_parser("estimate-priors", help="用历史数据估计升降级球队先验")
    eb = sub.add_parser("estimate-betas", help="用 API-Football 历史伤停估计缺阵影响系数")
    eb.add_argument("--divs", nargs="+", default=["SP2", "SP1"], choices=["SP1", "SP2"])
    sub.add_parser("fit", help="拟合模型并打印球队评分")
    b = sub.add_parser("backtest", help="滚动前推回测")
    b.add_argument("--div", default="SP1", choices=["SP1", "SP2"])
    b.add_argument("--start", default="2024-08-01")
    b.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    b.add_argument("--refit-days", type=int, default=7)
    b.add_argument("--grid", action="store_true", help="网格搜索半衰期/收缩/xG 权重")
    b.add_argument("--disagree", action="store_true", help="模型与收盘赔率大分歧时谁更准（能否当反向信号）")
    b.add_argument("--value", action="store_true", help="价值回测：模型看好的单子历史上赚不赚（命中率 vs 收盘概率）")
    b.add_argument("--threshold", type=float, default=0.10, help="大分歧门槛（概率差，默认 0.10）")
    pb = sub.add_parser("pm-backtest", help="用 Polymarket 已结束比赛的真实价格回测（开球前 24/3/1 小时）")
    pb.add_argument("--no-update", action="store_true", help="不联网，只用已保存的价格历史")
    pb.add_argument("--since", default=None, help="只看这天以后开球的比赛（例如 2026-12-08：模型定型之后的新比赛）")
    ab = sub.add_parser("absence-study", help="伤停信息值多少：用 ESPN 比赛大名单重估缺阵系数并回测")
    ab.add_argument("--start", default="2019-08-01")
    lu = sub.add_parser("lineups", help="抓历史首发名单（ESPN，按场，只补新比赛）")
    lu.add_argument("--start", default="2019-07-01")
    lu.add_argument("--workers", type=int, default=4)
    n = sub.add_parser("news", help="抓伤停名单和新闻，用大模型抽取伤停")
    n.add_argument("--days", type=int, default=None, help="未来 N×24 小时内开球的比赛（默认 4）")
    n.add_argument("--hours", type=float, default=None, help="未来 N 小时内开球的比赛（和 --days 二选一）")
    n.add_argument("--collect-only", action="store_true",
                   help="只采集和预筛：不调大模型、不写库（不加锁），按球队和来源域名打印篇数和标题")
    nc = sub.add_parser("news-check", help="赛前缺阵判断 vs ESPN 赛后大名单（先跑 lineups 更新名单）")
    nc.add_argument("--days", type=int, default=30)
    for name, helptext in (("predict", "预测未来比赛"), ("scan", "预测并对比 Polymarket")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--days", type=int, default=None, help="未来 N×24 小时内开球的比赛（默认 4）")
        p.add_argument("--hours", type=float, default=None, help="未来 N 小时内开球的比赛（和 --days 二选一）")
        p.add_argument("--refit", action="store_true")
        p.add_argument("--no-adjust", action="store_true", help="不使用调整层（只看基础模型）")
        if name == "scan":
            p.add_argument("--allow-stale-model", action="store_true", help="模型超过 3 天没更新也照样记模拟单（默认报错退出）")
            p.add_argument("--paper", action="store_true", help="把建议记为模拟单")
            p.add_argument("--live", action="store_true", help="实盘下单（危险）")
            p.add_argument("--confirm", action="store_true", help="确认实盘下单")
    sub.add_parser("settle", help="结算已完赛的注单")
    cc = sub.add_parser("cancel", help="作废还没开球的注单（先列清单，加 --yes 才执行）")
    cc.add_argument("--strategy", required=True, help="只作废这一版规则的注单（例如 s1214；all = 不限）")
    cc.add_argument("--not-started", action="store_true", help="只作废还没开球的（必须加）")
    cc.add_argument("--match", default=None, help="只作废这场比赛（match_key，例如 \"2026-12-14|Real Madrid|Osasuna\"）")
    cc.add_argument("--reason", required=True, help="作废原因（写进备注）")
    cc.add_argument("--mode", choices=["paper", "live"], default="paper")
    cc.add_argument("--yes", action="store_true", help="确认执行")
    cp = sub.add_parser("cache-prune", help="清理过期的 HTTP 缓存（永久缓存不动）")
    cp.add_argument("--days", type=float, default=14)
    cp.add_argument("--dry-run", action="store_true", help="只统计，不删")
    sub.add_parser("review-stats", help="大分歧记录的结算统计：顺模型 vs 反着下注")
    pf = sub.add_parser("perf", help="查看收益与 CLV")
    pf.add_argument("--mode", choices=["paper", "live"], default=None)
    pf.add_argument("--strategy", default=None, help="只看某一版下注规则的注单（config betting.strategy，例如 s1208；可逗号分隔多个）")
    se = sub.add_parser("shadow-eval", help="对照组记账（不看模型全买 / 规则选中全吃单 / 实际注单），只记账不下注")
    se.add_argument("--strategy", default=None, help="只看这一版规则（例如 s1214；可逗号分隔）")
    se.add_argument("--since", default=None, help="只看这个时间以后的决策（UTC ISO，例如 2026-12-14T00:00:00+00:00）")
    se.add_argument("--lo", type=float, default=0.415, help="A 组中间价下限（s1208 历史选单的价格区间）")
    se.add_argument("--hi", type=float, default=0.595, help="A 组中间价上限")
    ds = sub.add_parser("dump-sports", help="列出 Polymarket 联赛代码与 tag")
    ds.add_argument("--all", action="store_true")
    dm = sub.add_parser("dump-markets", help="列出 Polymarket 盘口及映射结果（人工核对）")
    dm.add_argument("--div", choices=["SP1", "SP2"])
    sub.add_parser("demo", help="离线演示（模拟数据）")
    args = ap.parse_args(argv)
    if args.cmd in ("news", "predict", "scan"):
        _horizon(args)              # --days / --hours 冲突时在打开任何文件之前就退出
    setup_logging(args.verbose)
    if args.config:
        args.config = str(Path(args.config).resolve())
    if chdir:   # 从任何目录运行都以项目目录为准：.env、config.yaml、data/、reports/ 都在这里
        os.chdir(Path(__file__).resolve().parent)
    cfg = load_config(args.config)
    global _LOCK_HANDLE
    if args.cmd in WRITE_COMMANDS and not getattr(args, "collect_only", False):   # news --collect-only 不写库，不加锁
        _LOCK_HANDLE = acquire_lock(cfg["paths"]["data_dir"])
        if _LOCK_HANDLE is None:
            print("另一个任务正在运行（data/.lock 被占用），这次不执行。等它结束后再试。")
            return 2
    handlers = {"doctor": cmd_doctor, "update": cmd_update, "estimate-priors": cmd_estimate_priors,
                "estimate-betas": cmd_estimate_betas, "lineups": cmd_lineups, "pm-backtest": cmd_pm_backtest,
                "fit": cmd_fit, "backtest": cmd_backtest, "news": cmd_news, "news-check": cmd_news_check, "absence-study": cmd_absence_study, "predict": cmd_predict,
                "scan": cmd_scan, "settle": cmd_settle, "cancel": cmd_cancel, "cache-prune": cmd_cache_prune,
                "perf": cmd_perf, "shadow-eval": cmd_shadow_eval, "review-stats": cmd_review_stats, "dump-sports": cmd_dump_sports,
                "dump-markets": cmd_dump_markets, "demo": cmd_demo}
    from lpoly.util.http import HttpError
    try:
        rc = handlers[args.cmd](cfg, args)
        from lpoly.util.robots import all_skipped
        skipped = all_skipped()
        if skipped:                       # P1-8：运行结束时汇总
            print("因 robots.txt 跳过：" + "，".join(f"{d} × {n}" for d, n in skipped.items()))
        if isinstance(rc, int) and not isinstance(rc, bool) and rc:
            return rc
    except HttpError as e:
        print(f"网络请求失败：{e}\n先运行 `python main.py doctor` 检查各数据源是否可访问。")
        return 1
    except RuntimeError as e:
        print(f"错误：{e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(chdir=True))
