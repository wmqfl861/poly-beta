"""命令行入口：engpoly <命令>。运行 `engpoly --help` 查看全部命令。"""
from __future__ import annotations

import json
from datetime import datetime
import logging
import sys

import click
import pandas as pd

from engpoly import runner


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("urllib3").setLevel(logging.ERROR)


def _leagues(opt: str | None) -> list[str] | None:
    return [x.strip().upper() for x in opt.split(",")] if opt else None


@click.group()
@click.option("--config", default=None, help="配置文件路径（默认 config/config.yaml）")
@click.option("-v", "--verbose", is_flag=True)
@click.pass_context
def main(cx: click.Context, config: str | None, verbose: bool) -> None:
    """英超 / 英冠 Polymarket 预测与下注工具。"""
    _setup_logging(verbose)
    cx.obj = {"config": config}


def _ctx(cx: click.Context) -> runner.Context:
    return runner.Context.create(cx.obj.get("config"))


@main.command()
@click.option("--leagues", default=None, help="EPL,ELC")
@click.pass_context
def update(cx, leagues):
    """下载 football-data.co.uk 数据与 FPL 数据。"""
    out = runner.update_data(_ctx(cx), _leagues(leagues))
    click.echo(json.dumps(out, ensure_ascii=False))


@main.command()
@click.option("--leagues", default=None)
@click.pass_context
def fit(cx, leagues):
    """拟合 Dixon–Coles 与红牌模型，保存到 data/models/。"""
    ctx = _ctx(cx)
    for lg in ctx.leagues(_leagues(leagues)):
        dc, cards = runner.fit_models(ctx, lg)
        click.echo(f"\n{lg}: μ={dc.mu:.3f} 主场={dc.home_adv:.3f} ρ={dc.rho:.3f} 比赛数={dc.n_matches} "
                   f"红牌率={cards.red_rate:.3f}/队/场")
        click.echo(dc.ratings_table().head(24).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


@main.command()
@click.option("--leagues", default=None)
@click.pass_context
def odds(cx, leagues):
    """The Odds API 庄家赔率快照（Pinnacle）。"""
    n = runner.snapshot_odds(_ctx(cx), _leagues(leagues))
    click.echo(f"写入 {n} 行")


@main.command()
@click.option("--hours", default=72.0, help="只看未来多少小时内的比赛")
@click.option("--leagues", default=None)
@click.pass_context
def news(cx, hours, leagues):
    """采集新闻并用大模型抽取伤病、停赛、轮换等事实。"""
    click.echo(json.dumps(runner.run_news(_ctx(cx), hours, _leagues(leagues)), ensure_ascii=False))


@main.command()
@click.option("--minutes", default=65.0, help="开球前多少分钟内的比赛（首发约赛前 60 分钟公布）")
@click.option("--leagues", default=None)
@click.pass_context
def lineups(cx, minutes, leagues):
    """读取已公布的首发（ESPN 公开接口，免费、无需 key）。"""
    click.echo(f"新读取 {runner.run_lineups(_ctx(cx), minutes, _leagues(leagues))} 场首发")


@main.command()
@click.option("--hours", default=None, type=float)
@click.option("--leagues", default=None)
@click.option("--bet", is_flag=True, help="按计划下单（默认只出报告）")
@click.option("--mode", type=click.Choice(["dry", "paper", "live"]), default="paper", help="--bet 时的模式")
@click.pass_context
def scan(cx, hours, leagues, bet, mode):
    """扫描 Polymarket 盘口，计算概率与边际，生成报告（可选下单）。"""
    paths = runner.scan(_ctx(cx), hours, mode, bet, _leagues(leagues))
    click.echo(f"报告：{paths['html']}" if paths else "另一个交易任务正在运行，本次跳过")


@main.command()
@click.option("--all", "all_", is_flag=True, help="撤销本程序下的全部挂单")
@click.option("--unknown", is_flag=True, help="撤销交易所里有、数据库里没有的挂单（live）")
@click.option("--everything", is_flag=True, help="急停：撤销账户里全部挂单，包括手动下的单（live）")
@click.option("--minutes", default=None, type=float, help="撤销开球前 N 分钟内的挂单（默认用配置）")
@click.option("--mode", type=click.Choice(["paper", "live"]), default="paper")
@click.pass_context
def cancel(cx, all_, unknown, everything, minutes, mode):
    """撤单：默认撤掉即将开球的比赛上的未成交挂单。"""
    if (unknown or everything) and mode != "live":
        raise click.UsageError("--unknown / --everything 只用于 --mode live")
    if everything and not click.confirm("将撤销账户里全部挂单（包括你手动下的单），继续？"):
        return
    res = runner.cancel_orders(_ctx(cx), mode, minutes=minutes, all_=all_, unknown=unknown, everything=everything)
    click.echo(json.dumps(res, ensure_ascii=False, default=str))


@main.command("paper-session")
@click.option("--minutes", default=30.0, help="这个时段跑多久（分钟）")
@click.option("--interval", default=5.0, help="每隔多少分钟扫描一次")
@click.option("--leagues", default=None)
@click.option("--odds-every", default=0.0, help="每隔多少分钟重取一次赔率（0 = 只在开始时取一次）")
@click.option("--no-odds", is_flag=True, help="不取赔率（用库里的快照）")
@click.option("--no-lineups", is_flag=True)
@click.option("--keep-orders", is_flag=True, help="结束时不撤纸面挂单")
@click.option("--no-shadow", is_flag=True, help="不做影子记录")
@click.option("--odds-min-age", default=None, type=float,
              help="联赛最新赔率快照不到这么多分钟就不取（默认 config 的 ops.odds_min_age_min）")
@click.option("--lineups-ahead", default=65.0, help="读开球前多少分钟内的首发（默认 65，和以前一样）")
@click.option("--lineup-poll", default=0.0,
              help="两次扫描之间每隔多少秒读一次首发（0 = 关闭，默认；打开时另记 lineup_window、lineups_audit）")
@click.pass_context
def paper_session(cx, minutes, interval, leagues, odds_every, no_odds, no_lineups, keep_orders, no_shadow,
                  odds_min_age, lineups_ahead, lineup_poll):
    """纸面交易时段：取赔率 → 每隔几分钟（首发 + 扫描下单 / 复核）→ 结束时撤掉全部纸面挂单。
    同时做影子记录：首发公布后、开球前 5 分钟各记一次。"""
    res = runner.paper_session(_ctx(cx), minutes, interval, _leagues(leagues), odds=not no_odds,
                               odds_every_min=odds_every, lineups=not no_lineups, keep_orders=keep_orders,
                               shadow=not no_shadow, odds_min_age_min=odds_min_age,
                               lineups_ahead_min=lineups_ahead, lineup_poll_sec=lineup_poll)
    click.echo(json.dumps(res, ensure_ascii=False, default=str))
    if int(res.get("errors") or 0) > 0:      # A8：时段里出过错，退出码 2，调度能发现
        cx.exit(2)


@main.command()
@click.pass_context
def settle(cx):
    """结算已结束比赛的订单，记录 CLV 与盈亏。"""
    df = runner.settle(_ctx(cx))
    click.echo(df.to_string(index=False) if len(df) else "没有可结算的订单")


@main.command()
@click.option("--league", default="EPL")
@click.option("--start", required=True, help="回测开始日期，如 2023-08-01")
@click.option("--end", default=None, help="结束日期，默认今天")
@click.option("--refit-days", default=7)
@click.option("--save-calibration", is_flag=True,
              help="把校准表写入 data/models/calibration_<联赛>.json（只进报告的“校准概率”列，不参与下单）")
@click.option("--min-edge", default=0.03, help="下注模拟的边际门槛")
@click.pass_context
def backtest(cx, league, start, end, refit_days, save_calibration, min_edge):
    """滚动回测，并与 Pinnacle 收盘价比较。"""
    from engpoly.backtest.backtest import betting_simulation, evaluate, fit_blend_weight, fit_calibration, walk_forward
    ctx = _ctx(cx)
    m = runner.load_matches(ctx, league)
    upper = runner.load_matches(ctx, "EPL") if league == "ELC" else None
    end = end or pd.Timestamp.now().strftime("%Y-%m-%d")
    preds = walk_forward(m, league, start, end, ctx.cfg.get("model", {}), ctx.cfg.get(f"model.priors.{league}", {}),
                         upper, refit_days)
    out_csv = ctx.cfg.report_dir / f"backtest_{league}_{start}_{end}.csv"
    preds.to_csv(out_csv, index=False, encoding="utf-8-sig")
    click.echo(f"\n预测 {len(preds)} 场，明细：{out_csv}\n")
    click.echo(evaluate(preds).table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    bw = fit_blend_weight(preds)
    if bw.get("w") is not None:
        click.echo(f"\n最优模型权重 w = {bw['w']}（样本 {bw['n']}）；把它写进 config 的 market.blend_weight_model.{league}")
    click.echo("\n按 Pinnacle 收盘赔率的固定注码模拟：")
    click.echo(betting_simulation(preds, min_edge).to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    if save_calibration:
        cal = fit_calibration(preds)
        cal.save(ctx.models_dir / f"calibration_{league}.json")
        click.echo(f"\n校准表已保存（{', '.join(cal.maps) or '样本不足，未生成'}）")


@main.command()
@click.pass_context
def keys(cx):
    """逐个检查 .env 里的 key 能不能用（尽量不消耗额度）。"""
    rows = runner.check_keys(_ctx(cx))
    click.echo(pd.DataFrame(rows).to_string(index=False))


@main.command()
@click.pass_context
def geoblock(cx):
    """检查当前 IP 能否在 Polymarket 下单。"""
    from engpoly.data.polymarket import geoblock as gb
    click.echo(json.dumps(gb(), ensure_ascii=False))


@main.command()
@click.option("--mode", type=click.Choice(["paper", "live"]), default="paper")
@click.pass_context
def perf(cx, mode):
    """绩效报告：注数、ROI、CLV 及按比赛聚类的置信区间；同时显示实盘闸门状态。"""
    from engpoly.reports.perf import perf_report
    ctx = _ctx(cx)
    text, path = perf_report(ctx.db, mode, ctx.cfg.report_dir, datetime.now().strftime("%Y%m%d_%H%M"))
    click.echo(text)
    if path:
        click.echo(f"\n报告：{path}")
    gate = runner.live_gate_status(ctx)
    click.echo(f"\n实盘闸门：{'通过' if gate['ok'] else '未通过'}  {gate.get('reason', '')}")
    if not gate["ok"]:
        from engpoly.reports.perf import GATE_NOTE
        click.echo(GATE_NOTE)


@main.command("live-check")
@click.option("--token", "tokens", multiple=True, help="指定测试代币（默认自动选一个普通代币和一个胜平负代币）")
@click.pass_context
def live_check(cx, tokens):
    """实盘冒烟测试：远离市场价挂最小 post-only 单 → 查询 → 撤单。上 live 前必须先跑通。"""
    if not click.confirm("将用你的钱包在 Polymarket 挂远离市场价的小额测试单并立即撤销，继续？"):
        return
    steps = runner.live_check(_ctx(cx), list(tokens) or None)
    click.echo(pd.DataFrame(steps).to_string(index=False))


@main.command()
@click.option("--leagues", default=None)
@click.pass_context
def doctor(cx, leagues):
    """真实数据自检：数据源、队名、盘口映射、订单簿、价格历史、结算、赔率匹配、新闻、首发、key。"""
    from engpoly.doctor import run_doctor
    rows, out_dir = run_doctor(_ctx(cx), _leagues(leagues))
    click.echo(pd.DataFrame(rows).to_string(index=False))
    click.echo(f"\n原始样本（已去掉 key）：{out_dir}")


@main.command("export-research")
@click.option("--since", default="2025-08-01", help="只导出这个日期之后开球的已结束比赛")
@click.option("--leagues", default=None)
@click.option("--fidelity", default=60, help="价格历史的时间间隔（分钟）")
@click.option("--days-before", default=5.0, help="每场比赛导出开球前多少天的价格")
@click.option("--max-games", default=None, type=int, help="每个联赛最多导出最近多少场（试跑用）")
@click.pass_context
def export_research(cx, since, leagues, fidelity, days_before, max_games):
    """导出研究用的历史数据（football-data.co.uk + Polymarket 已结束比赛的价格历史），打包成一个 zip 上传。"""
    from engpoly.research.export import export_research as run
    path = run(_ctx(cx), since, _leagues(leagues), fidelity, days_before, max_games)
    click.echo(f"已生成：{path}（不含任何 key，可以直接上传）")


@main.command()
@click.option("--hours", default=72.0, help="未来多少小时内的比赛")
@click.option("--leagues", default=None)
@click.option("--all-players", is_flag=True, help="也列出没有调整的球员")
@click.pass_context
def injuries(cx, hours, leagues, all_players):
    """未来比赛的伤停一览：新闻 / 首发给出的出场概率，以及对两队 λ 的调整（只读库里已抽取的新闻）。"""
    df = runner.injury_report(_ctx(cx), hours, _leagues(leagues))
    if df.empty:
        click.echo("（没有数据：先运行 engpoly news）")
        return
    if not all_players:
        df = df[(df["own_attack_pct"] != 0) | (df["opp_attack_pct"] != 0)]
    cols = ["match", "team", "player", "position", "source", "play_prob", "returning", "share", "ga90", "own_attack_pct",
            "opp_attack_pct", "team_own_pct", "team_opp_pct"]
    click.echo(df[cols].to_string(index=False))


@main.command()
@click.argument("action", type=click.Choice(["decision", "results", "status"]))
@click.option("--leagues", default=None)
@click.option("--no-refit", is_flag=True, help="决策时点不重新拟合（只用于测试）")
@click.pass_context
def shadow(cx, action, leagues, no_refit):
    """影子记录（D 段前向检验，只追加）：decision = 决策时点记录（英国时间周五 / 周二 16:00 运行）；
    results = 给已结束的比赛补赛果；status = 各联赛、时点、方案的记录场数。"""
    from engpoly.research import shadow as sh
    ctx = _ctx(cx)
    if action == "decision":
        now = pd.Timestamp.now(tz="UTC")
        click.echo(json.dumps(sh.decision_batch(ctx, _leagues(leagues), now=now, refit=not no_refit),
                              ensure_ascii=False))
        # A8：赛程里有这一批的比赛、却一场都没记上 → 退出码 2（记录之后再查，不推迟决策时点）
        try:
            cov = runner.decision_coverage(ctx, _leagues(leagues), now)
        except Exception as exc:
            click.echo(f"（无法核对这一批的覆盖情况：{exc}）")
            cx.exit(2)
        click.echo(json.dumps({"覆盖": cov}, ensure_ascii=False))
        if any(v["eligible"] > 0 and v["recorded"] == 0 for v in cov.values()):
            cx.exit(2)
    elif action == "results":
        click.echo(f"补了 {sh.backfill_results(ctx)} 场赛果")
    else:
        df = sh.status(ctx)
        click.echo(df.to_string(index=False) if len(df) else "（还没有影子记录）")


@main.command()
@click.option("--json", "as_json", is_flag=True, help="输出 JSON")
@click.option("--strict", is_flag=True, help="有任何一项异常时退出码为 1（给调度用）")
@click.pass_context
def status(cx, as_json, strict):
    """运行状态（只读库和文件）：额度、football-data 文件、模型拟合时点、锁、新闻、D 段记录条数。"""
    from engpoly.reports.status import collect_status, format_status
    st = collect_status(_ctx(cx))
    click.echo(json.dumps(st, ensure_ascii=False, default=str, indent=1) if as_json else format_status(st))
    if strict and not st["ok"]:
        cx.exit(1)


@main.command("sessions-plan")
@click.option("--hours", default=48.0, help="未来多少小时")
@click.option("--leagues", default=None)
@click.option("--lead", default=85.0, help="每场比赛从开球前多少分钟开始覆盖")
@click.option("--tail", default=3.0, help="到开球前多少分钟结束")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def sessions_plan(cx, hours, leagues, lead, tail, as_json):
    """时段计划（只读赛程）：每场比赛要覆盖的窗口，合并相邻的，给出 UTC 起止和 paper-session --minutes；
    以及下一个决策时点（英国时间周二 / 周五 16:00 换算成 UTC）。"""
    from engpoly.reports.status import format_plan, sessions_plan as plan_fn
    ctx = _ctx(cx)
    fx = {lg: runner.upcoming_fixtures(ctx, lg, hours) for lg in ctx.leagues(_leagues(leagues))}
    plan = plan_fn(fx, pd.Timestamp.now(tz="UTC"), hours, lead, tail)
    click.echo(json.dumps(plan, ensure_ascii=False, indent=1) if as_json else format_plan(plan))


@main.command("prune-reports")
@click.option("--days", default=7.0, help="删掉多少天以前的扫描报告")
@click.option("--dry-run", is_flag=True, help="只统计，不删")
@click.pass_context
def prune_reports(cx, days, dry_run):
    """清理扫描报告：删 N 天前的 reports/scan_*.html 和 .md，CSV 保留。"""
    from engpoly.reports.report import prune_scan_reports
    ctx = _ctx(cx)
    click.echo(json.dumps(prune_scan_reports(ctx.cfg.report_dir, days, dry_run=dry_run), ensure_ascii=False))


@main.command("e1")
@click.option("--since", default="2025-08-01")
@click.option("--leagues", default=None)
@click.option("--fidelity", default=30, help="价格历史的时间间隔（分钟）")
@click.option("--refresh-tokens", is_flag=True, help="重新拉取已结束比赛的代币清单")
@click.pass_context
def e1(cx, since, leagues, fidelity, refresh_tokens):
    """E1：Polymarket 价格 vs 庄家公平价（偏差、准确度、信息量、收敛、按偏差下注的回报和 CLV）。"""
    from engpoly.research.e1 import run_e1
    res = run_e1(_ctx(cx), since, _leagues(leagues), fidelity, refresh_tokens=refresh_tokens)
    click.echo(json.dumps(res["summary"], ensure_ascii=False))
    for k in ("gaps", "accuracy", "info", "convergence", "strategy"):
        click.echo(f"\n== {k}\n" + (res[k].round(4).to_string(index=False) if len(res[k]) else "（无数据）"))


@main.command()
def demo():
    """离线演示：模拟联赛 → 拟合 → 一场比赛的五类盘口定价 → 联合凯利。无需任何 key。"""
    from engpoly.demo import run_demo
    run_demo()


if __name__ == "__main__":
    sys.exit(main())
