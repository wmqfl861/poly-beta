"""Command line.

python -m nbapoly scan                   # price every line, list what qualifies as a bet
python -m nbapoly scan --bankroll 2000 --db data/nbapoly.sqlite
python -m nbapoly lines                  # main lines of games in the next 48 hours
python -m nbapoly lines --all --hours 72
python -m nbapoly snapshot               # archive current markets and order books
python -m nbapoly ingest                 # update results, box scores, lines and closing prices
python -m nbapoly ingest --season 2027   # a whole season
python -m nbapoly backtest               # the team model, and line-ups, against the sportsbook line
python -m nbapoly review                 # what past scans said, against closing prices and results
python -m nbapoly history fetch          # every game's ESPN summary since 2015-16, saved raw
python -m nbapoly history load           # those summaries into data/history.sqlite
python -m nbapoly gate0                  # can Polymarket's early price be bought (gate 0)
python -m nbapoly gate1 audit            # gate 1, step 1: check the old seasons' lines
python -m nbapoly gate1 tune             # step 2: choose the settings on 2016-17 alone
python -m nbapoly gate1 run              # gate 1 in full: lines, tuning, the score against v1
python -m nbapoly players stints         # cut every game into stints of one five against another
python -m nbapoly players ratings        # every player's rating now (net points per 100 possessions)
python -m nbapoly players test           # the player model's registered test, on the scans' records
python -m nbapoly players totals         # the same for its game totals (over/under)
python -m nbapoly morale collect         # keep the latest news of all 30 teams
python -m nbapoly morale score           # have GLM score the news not yet scored (needs the key)
python -m nbapoly morale test            # the morale index's registered tests
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, TextIO
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .backtest import run_backtest
from .changes import GameChange, compare
from .espn import EspnClient, EspnGame, Injury, NewsItem, PlayerBox
from .history import FIRST_SEASON, fetch, season_of
from .http import BlockedHost, HttpError, JsonClient
from .ingest import (
    CLOSE_WORKERS,
    KEPT_SEASON_TYPES,
    PriceSource,
    ingest_closes,
    ingest_payouts,
    ingest_scoreboards,
    ingest_summaries,
    season_months,
)
from .news import REPORTING, headlines
from .players import Rotations
from .polymarket_client import PolymarketClient
from .recommend import Settings
from .report import backtest_markdown, lines_markdown, review_markdown, scan_markdown
from .review import review
from .scan import Scan, scan
from .snapshot import MarketSource, take_snapshot
from .store import Anchor, Store

DEFAULT_DB = "data/nbapoly.sqlite"
DEFAULT_HISTORY_DB = "data/history.sqlite"
DEFAULT_RAW = "data/espn_raw"
DEFAULT_INJURY_DB = "data/injuries.sqlite"
DEFAULT_STINTS_DB = "data/stints.sqlite"


class Sportsbook(Protocol):
    """Where games, sportsbook lines and injuries come from; ``EspnClient`` provides it."""

    def scoreboard(self, dates: str) -> tuple[list[EspnGame], list[str]]: ...

    def injuries(self) -> tuple[list[Injury], list[str]]: ...

    def news(self, team: str | None = None) -> tuple[list[NewsItem], list[str]]: ...

    def summary(self, espn_id: str) -> dict[str, Any]: ...


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nbapoly", description="Polymarket NBA 盘口工具")
    commands = parser.add_subparsers(dest="command", required=True)

    def window(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--hours", type=float, default=48.0, help="只看多少小时内开赛的比赛（默认 48）"
        )

    lines = commands.add_parser("lines", help="列出当前盘口")
    window(lines)
    lines.add_argument("--all", action="store_true", help="列出所有盘口线，而不只是主盘")
    lines.add_argument("--tz", default="UTC", help="开赛时间用的时区，如 Asia/Shanghai（默认 UTC）")

    snapshot = commands.add_parser("snapshot", help="把当前盘口和订单簿存进数据库")
    window(snapshot)
    snapshot.add_argument("--db", default=DEFAULT_DB, help="数据库文件路径")

    scan_cmd = commands.add_parser(
        "scan", help="给所有盘口定价，按各条规则记模拟盘（不是下注建议）"
    )
    window(scan_cmd)
    scan_cmd.add_argument("--tz", default="UTC", help="开赛时间用的时区（默认 UTC）")
    scan_cmd.add_argument("--bankroll", type=float, default=1000.0, help="本金，USDC（默认 1000）")
    scan_cmd.add_argument(
        "--db",
        default=None,
        help="把这次看到的盘口、基准和伤病存进这个数据库；"
        "球员分值和相对上次扫描的变化也从它读，不给就没有这两项",
    )
    scan_cmd.add_argument("--history", default=DEFAULT_HISTORY_DB, help="总分新模型用的历史数据库")
    scan_cmd.add_argument(
        "--injuries", default=DEFAULT_INJURY_DB, help="总分新模型用的官方伤病报告数据库"
    )
    scan_cmd.add_argument(
        "--totals-ladders",
        default="data/early_totals",
        help="Polymarket 总分的价格记录（scripts/early_totals.py fetch），走势模型从中拟合",
    )
    scan_cmd.add_argument(
        "--totals-b",
        action="store_true",
        help="同时记总分新模型的模拟盘（要用历史数据库、伤病报告库和 Polymarket 总分价格记录，"
        "还会下载最新一份官方伤病报告）",
    )
    scan_cmd.add_argument(
        "--spreads-paper",
        action="store_true",
        help="同时记让分模拟盘：Polymarket 让分主盘和 DraftKings 差 1 分以上就跟 DraftKings"
        "（每场只记一次，要带 --db）",
    )
    scan_cmd.add_argument(
        "--players",
        action="store_true",
        help="同时算球员模型：每场的净胜分、胜率、总分和每名球员缺阵的影响，记录并记模拟盘"
        "（让分差 3 分以上、大小球差 4 分以上就跟模型；要用历史数据库和伤病报告库）",
    )
    scan_cmd.add_argument(
        "--no-player-news",
        action="store_true",
        help="球员模型不读伤病新闻（默认读：AI 把伤病和复出新闻读成这场打不打，有新消息时先按新闻；"
        "要连得上智谱，读过的同样内容存进 --db 不再读）",
    )
    scan_cmd.add_argument(
        "--with-players",
        action="store_true",
        help="同时记之前三条规则（第一版、总分新模型、让分跟 DraftKings）加入球员模型的并行版本："
        "各自的线先往球员模型挪（净胜分 13%%、总分 10%%），原规则照旧另记"
        "（要用历史数据库和伤病报告库，要带 --db 才记）",
    )
    scan_cmd.add_argument(
        "--stints",
        default=DEFAULT_STINTS_DB,
        help="球员模型用的上场五人段数据库（不存在或缺比赛时从历史数据库补切）",
    )
    scan_cmd.add_argument(
        "--morale",
        action="store_true",
        help="同时算新闻士气指数（要带 --db；新闻和打分由 morale collect / morale score 准备）；"
        "和 --own 一起用时，另记一条把它加进让分公平值的模拟盘（docs/preregistration/own-spread-news.md）",
    )
    scan_cmd.add_argument(
        "--morale-scorer",
        default=None,
        help="士气指数用谁打的分（默认智谱 glm-5.3-flash 和当前打分细则）",
    )
    scan_cmd.add_argument(
        "--no-first",
        action="store_true",
        help="第一版不记模拟盘（它按 DraftKings 的盘口定价，2026-12-08 起应 Ak 要求停用；"
        "报告里的价格只作参考）",
    )
    scan_cmd.add_argument(
        "--own",
        action="store_true",
        help="按自建模型定价，不用 DraftKings：净胜分和总分来自球员模型，往 Polymarket 主盘收缩后给每个结果"
        "算公平概率，并记自建模型模拟盘（2026-12-08 起；要用历史数据库和伤病报告库，第一版不再记）；"
        "两队的单队大小分也各记一次，和 --players 一起用时球员模型也记",
    )

    ingest = commands.add_parser(
        "ingest", help="更新比赛结果、技术统计和博彩公司盘口，补上已开赛盘口的收盘价"
    )
    ingest.add_argument("--db", default=DEFAULT_DB, help="数据库文件路径")
    ingest.add_argument(
        "--season",
        type=int,
        default=None,
        help="整个赛季，如 2027 表示 2026-27；不给则只更新本月和上月",
    )
    ingest.add_argument("--no-boxes", action="store_true", help="不取每场比赛的技术统计")

    backtest = commands.add_parser(
        "backtest", help="回测球队基线模型和阵容调整，和博彩公司盘口比较"
    )
    backtest.add_argument("--db", default=DEFAULT_DB, help="数据库文件路径")
    backtest.add_argument(
        "--season", type=int, default=None, help="和盘口比较用的赛季（默认最近一个有盘口的）"
    )
    backtest.add_argument(
        "--warmup", type=int, default=60, help="该赛季开头不计分的场次（默认 60）"
    )
    review_cmd = commands.add_parser(
        "review", help="复盘：把存档的扫描和后来的收盘价、赛果对比，并结算模拟盘"
    )
    review_cmd.add_argument("--db", default=DEFAULT_DB, help="数据库文件路径")
    review_cmd.add_argument("--tz", default="UTC", help="报告里时间用的时区（默认 UTC）")
    review_cmd.add_argument(
        "--since", default=None, help="只看这一天（UTC，如 2026-12-06）以后的扫描；不给则全部"
    )

    ledger_cmd = commands.add_parser(
        "ledger", help="模拟盘账本：所有规则记下的每一笔模拟下注和结算结果，一张表"
    )
    ledger_cmd.add_argument("--db", default=DEFAULT_DB, help="扫描数据库文件路径")
    ledger_cmd.add_argument("--tz", default="UTC", help="账本里时间用的时区（默认 UTC）")
    ledger_cmd.add_argument(
        "--csv",
        default=None,
        help="另存每一条记录（下没下注都有）的 CSV 文件，回测用；Excel 可以直接打开",
    )

    gate0_cmd = commands.add_parser("gate0", help="关卡 0：早盘买不买得到（按事先登记的规则）")
    gate0_cmd.add_argument("--db", default=DEFAULT_DB, help="数据库文件路径")

    gate1_cmd = commands.add_parser(
        "gate1", help="关卡 1：比赛模型离收盘线多远（按事先登记的规则）"
    )
    gate1_cmd.add_argument(
        "step",
        choices=("audit", "tune", "run"),
        help="audit 只核对盘口；tune 再只用 2016-17 调参；run 核对、调参、评分",
    )
    gate1_cmd.add_argument("--db", default=DEFAULT_HISTORY_DB, help="历史数据库文件路径")

    history_cmd = commands.add_parser(
        "history", help="第二版的数据：2015-16 赛季以来每场比赛的 ESPN 比赛摘要"
    )
    history_cmd.add_argument(
        "action", choices=("fetch", "load"), help="fetch 下载原始摘要；load 读进数据库"
    )
    history_cmd.add_argument("--raw", default=DEFAULT_RAW, help="原始摘要存放的目录")
    history_cmd.add_argument("--db", default=DEFAULT_HISTORY_DB, help="历史数据库文件路径")
    history_cmd.add_argument(
        "--first-season",
        type=int,
        default=FIRST_SEASON,
        help="从哪个赛季起（默认 2016，即 2015-16）",
    )
    history_cmd.add_argument(
        "--last-season", type=int, default=None, help="到哪个赛季为止（默认当前赛季）"
    )
    history_cmd.add_argument(
        "--pause", type=float, default=0.3, help="两次请求之间停多少秒（默认 0.3）"
    )
    history_cmd.add_argument(
        "--skip-loaded",
        metavar="HISTORY_DB",
        default=None,
        help="fetch 时不再下载这个历史数据库里已有的比赛（即使原始摘要的目录里没有它的文件）",
    )
    gate2_cmd = commands.add_parser(
        "gate2", help="关卡 2（让分）：模型能不能预见 Polymarket 早盘往哪走（按事先登记的规则）"
    )
    gate2_cmd.add_argument("--db", default=DEFAULT_HISTORY_DB, help="历史数据库文件路径")
    gate2_cmd.add_argument("--injuries", default=DEFAULT_INJURY_DB, help="伤病报告数据库")
    gate2_cmd.add_argument(
        "--ladders",
        default="data/early_spreads",
        help="Polymarket 让分盘口和价格记录的目录（listed.json 和 history.jsonl）",
    )
    gate2_cmd.add_argument(
        "--bet-at",
        choices=("first", "lists"),
        default="first",
        help="first：第一次读得出主盘就下注（第一次登记）；"
        "lists：两队伤病名单都交了之后再下注（第二次尝试，docs/preregistration/gate2-lists.md）",
    )

    totals_cmd = commands.add_parser(
        "totals-b",
        help="总分模型 B（球队节奏和效率为底）的关卡 1 和关卡 2，按事先登记的规则（docs/preregistration/totals-b.md）",
    )
    totals_cmd.add_argument("--db", default=DEFAULT_HISTORY_DB, help="历史数据库文件路径")
    totals_cmd.add_argument("--injuries", default=DEFAULT_INJURY_DB, help="伤病报告数据库")
    totals_cmd.add_argument(
        "--ladders",
        default="data/early_totals",
        help="Polymarket 总分盘口和价格记录的目录（scripts/early_totals.py fetch 下载的 listed.json 和 history.jsonl）",
    )
    totals_cmd.add_argument(
        "--from", dest="first", type=date.fromisoformat, help="评分的第一个比赛日"
    )
    totals_cmd.add_argument(
        "--to", dest="last", type=date.fromisoformat, help="评分的最后一个比赛日"
    )
    totals_cmd.add_argument(
        "--bets",
        action="store_true",
        help="再算这条规则在这些比赛上下注的输赢（按当时 Polymarket 的价格，含手续费）",
    )
    totals_cmd.add_argument(
        "--development",
        action="store_true",
        help="开发期试跑：在建模时看过的比赛上（默认 2025-11-25 到 2026-12-06），只作参考，不是检验",
    )

    players_cmd = commands.add_parser(
        "players", help="球员模型：上场五人段、每名球员的评分、事先登记的检验（只记录）"
    )
    players_cmd.add_argument(
        "action",
        choices=("stints", "ratings", "test", "totals", "versions"),
        help="stints 把比赛切成上场五人段（只切新比赛）；ratings 列出现在的球员评分；"
        "test 按 docs/preregistration/players.md 检验扫描记下的比赛；"
        "totals 按 docs/preregistration/players-total.md 检验球员模型的大小球；"
        "versions 按 docs/preregistration/with-players.md 比较之前三条规则和它们加入球员模型的版本",
    )
    players_cmd.add_argument("--history", default=DEFAULT_HISTORY_DB, help="历史数据库文件路径")
    players_cmd.add_argument("--stints", default=DEFAULT_STINTS_DB, help="上场五人段数据库")
    players_cmd.add_argument(
        "--db", default=DEFAULT_DB, help="扫描数据库（test、totals、versions 用）"
    )
    players_cmd.add_argument("--team", default=None, help="ratings 只列这支球队，如 lal")
    players_cmd.add_argument("--top", type=int, default=30, help="ratings 列几名（默认 30）")
    players_cmd.add_argument("--rebuild", action="store_true", help="stints 全部重切")
    players_cmd.add_argument(
        "--from",
        dest="first",
        type=date.fromisoformat,
        default=None,
        help="test、totals、versions 的第一个比赛日",
    )
    players_cmd.add_argument(
        "--to",
        dest="last",
        type=date.fromisoformat,
        default=None,
        help="test、totals、versions 的最后一个比赛日",
    )

    morale_cmd = commands.add_parser(
        "morale", help="新闻士气：收集 30 支球队的新闻、让 AI 打分、事先登记的检验（只记录）"
    )
    morale_cmd.add_argument(
        "action",
        choices=("collect", "score", "pending", "import", "test"),
        help="collect 收集新闻；score 用智谱 GLM 给没打分的新闻打分（要云环境里 open.bigmodel.cn 的"
        "网络密钥，或 NBAPOLY_GLM_API_KEY）；"
        "pending 输出待打分的新闻（给别处打分用）；import 读入别处打的分；"
        "test 按 docs/preregistration/news-morale.md 检验",
    )
    morale_cmd.add_argument("file", nargs="?", default=None, help="import 读的答案文件（JSON）")
    morale_cmd.add_argument("--db", default=DEFAULT_DB, help="扫描数据库文件路径")
    morale_cmd.add_argument(
        "--model", default=None, help="score 用的模型（默认 glm-5.3-flash；claude-... 改用 Claude）"
    )
    morale_cmd.add_argument(
        "--scorer", default=None, help="分数记在谁名下（默认 模型名/rubric-版本）"
    )
    morale_cmd.add_argument(
        "--limit", type=int, default=40, help="score 一次最多读几篇（默认 40，积压的下次接着读）"
    )
    morale_cmd.add_argument(
        "--from", dest="first", type=date.fromisoformat, default=None, help="test 的第一个比赛日"
    )
    morale_cmd.add_argument(
        "--to", dest="last", type=date.fromisoformat, default=None, help="test 的最后一个比赛日"
    )

    own_cmd = commands.add_parser(
        "own", help="自建模型（scan --own）：事先登记的检验（docs/preregistration/own-model.md）"
    )
    own_cmd.add_argument(
        "action",
        choices=("test",),
        help="test 按 docs/preregistration/own-model.md 检验扫描记下的比赛",
    )
    own_cmd.add_argument("--db", default=DEFAULT_DB, help="扫描数据库文件路径")
    own_cmd.add_argument(
        "--from",
        dest="first",
        type=date.fromisoformat,
        default=None,
        help="第一个比赛日（默认第一场有记录的比赛那天）",
    )
    own_cmd.add_argument(
        "--to",
        dest="last",
        type=date.fromisoformat,
        default=None,
        help="最后一个比赛日（默认第一次检验的最后一天；常规赛结束后的第二次用 --to 2027-04-12）",
    )

    injuries_cmd = commands.add_parser("injuries", help="NBA 官方伤病报告的历史存档")
    injuries_cmd.add_argument(
        "action", choices=("fetch",), help="fetch 下载并读入每次扫描时能看到的最新一份报告"
    )
    injuries_cmd.add_argument("--archive", default=DEFAULT_INJURY_DB, help="伤病报告数据库")
    injuries_cmd.add_argument("--db", default=DEFAULT_HISTORY_DB, help="历史数据库（取开赛时间）")
    injuries_cmd.add_argument(
        "--from", dest="first", type=date.fromisoformat, required=True, help="比赛日期起（UTC）"
    )
    injuries_cmd.add_argument(
        "--to", dest="last", type=date.fromisoformat, required=True, help="比赛日期止（UTC）"
    )
    injuries_cmd.add_argument(
        "--hours-before", type=float, default=48.0, help="开赛前多少小时内的扫描（默认 48）"
    )
    injuries_cmd.add_argument("--keep-pdfs", default=None, help="把 PDF 留在这个目录")
    injuries_cmd.add_argument(
        "--pause", type=float, default=0.05, help="两次请求之间停多少秒（默认 0.05）"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    source: MarketSource | None = None,
    sportsbook: Sportsbook | None = None,
    prices: PriceSource | None = None,
    out: TextIO | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: datetime | None = None,
) -> int:
    """Run a command; returns the process exit status.

    ``source``, ``sportsbook``, ``prices``, ``sleep`` and ``now`` stand in for
    the network and the clock in tests.
    """
    out = out if out is not None else sys.stdout
    now = now if now is not None else datetime.now(timezone.utc)
    args = _parser().parse_args(argv)
    problem = _bad_option(args)
    if problem is not None:
        print(problem, file=out)
        return 2
    try:
        if args.command == "backtest":
            return _backtest(args, out)
        if args.command == "review":
            return _review(args, out)
        if args.command == "ledger":
            return _ledger(args, out, now)
        if args.command == "history":
            return _history(args, out, sleep, now)
        if args.command == "gate1":
            return _gate1(args, out, now)
        if args.command == "injuries":
            return _injuries(args, out)
        if args.command == "gate2":
            return _gate2(args, out, now)
        if args.command == "totals-b":
            return _totals_b(args, out, now)
        if args.command == "players":
            return _players(args, out, now)
        if args.command == "own":
            return _own(args, out, now)
        if args.command == "morale":
            espn = sportsbook if sportsbook is not None else EspnClient()
            return _morale(args, espn, out, now)
        if args.command == "gate0":
            from .gates import early_looks, gate0_markdown, lag_markdown, lag_points

            with Store(args.db) as store:
                looks, late = early_looks(store)
                points = lag_points(store, looks, simulations=50_000)
            print(gate0_markdown(looks, late, now), file=out)
            print("\n" + lag_markdown(points), file=out)
            return 0
        if args.command == "ingest":
            espn = sportsbook if sportsbook is not None else EspnClient()
            return _ingest(args, espn, prices, out, sleep, now)
        source = source if source is not None else PolymarketClient()
        within = timedelta(hours=args.hours)
        if args.command == "scan":
            sportsbook = sportsbook if sportsbook is not None else EspnClient()
            snap = _scan(args, source, sportsbook, within, out, now)
        elif args.command == "lines":
            tz = ZoneInfo(args.tz)
            snap = take_snapshot(source, now=now, within=within)
            print(lines_markdown(snap, tz=tz, every_line=args.all), file=out)
            print(
                f"\n{len(snap.games)} 场比赛，{len(snap.markets)} 个盘口；"
                f"时间为 {args.tz}，抓取于 {snap.taken_at.astimezone(tz):%Y-%m-%d %H:%M}。",
                file=out,
            )
        else:
            with Store(args.db) as store:
                snap = take_snapshot(source, now=now, within=within, store=store)
                counts = store.counts()
            print(
                f"已存入 {args.db}：本次 {len(snap.games)} 场比赛、{len(snap.markets)} 个盘口、"
                f"{len(snap.books)} 份订单簿；库内累计 {counts['markets']} 个盘口、"
                f"{counts['books']} 份订单簿。",
                file=out,
            )
        if snap.skipped:
            print(
                f"跳过 {len(snap.skipped)} 项（不支持的盘口、已开赛的比赛或取不到的订单簿）。",
                file=out,
            )
    except BlockedHost as exc:
        print(f"网络策略拦截了请求：{exc}。需要先把该域名加入允许列表。", file=out)
        return 3
    except HttpError as exc:
        print(f"请求失败：{exc}", file=out)
        return 1
    return 0


def _totals_b(args: argparse.Namespace, out: TextIO, now: datetime) -> int:
    from . import gate1, gate2, gatetotals
    from .gamemodel import HistoryData
    from .minutes import Knowledge, load_names, load_reports

    if args.development:
        first = args.first or date(2025, 11, 25)
        last = args.last or gate1.LAST_DAY
    else:
        first = args.first or gatetotals.TEST_FIRST
        last = args.last or gatetotals.TEST_LAST
    data = HistoryData.load(args.db)
    closing = gate1.closing_lines(data, gate1.audit_lines(data))
    boxes = gate1.v1_boxes(args.db)
    v1 = gate1.v1_forecasts(data, boxes)
    knowledge = Knowledge(data, load_names(args.db), load_reports([args.injuries]))
    ladders = gate2.load_ladders(
        Path(args.ladders) / "listed.json", Path(args.ladders) / "history.jsonl"
    )
    result = gatetotals.run_gates(data, closing, boxes, v1, knowledge, ladders, first, last)
    kind = "开发期试跑" if args.development else "登记的检验"
    print(f"# 总分模型 B：{kind}（{now:%Y-%m-%d %H:%M} UTC）\n", file=out)
    print(gatetotals.markdown(result, development=args.development), file=out)
    if args.bets:
        from .livetotals import THRESHOLD, past_bets, past_bets_markdown

        print(f"\n## 按现在的建议规则（{THRESHOLD:g} 分门槛、小注）下注的输赢\n", file=out)
        print(past_bets_markdown(past_bets(result.scored, ladders, data)), file=out)
    return 0


def _gate2(args: argparse.Namespace, out: TextIO, now: datetime) -> int:
    from . import gate1, gate2
    from .gamemodel import HistoryData
    from .minutes import Knowledge, load_names, load_reports

    data = HistoryData.load(args.db)
    closing = gate1.closing_lines(data, gate1.audit_lines(data))
    knowledge = Knowledge(data, load_names(args.db), load_reports([args.injuries]))
    ladders = gate2.load_ladders(
        Path(args.ladders) / "listed.json", Path(args.ladders) / "history.jsonl"
    )

    def progress(line: str) -> None:
        print(f"<!-- {line} -->", file=out, flush=True)

    result = gate2.run_gate2(
        data, closing, knowledge, ladders, bet_at=args.bet_at, progress=progress
    )
    title = "让分，名单出来后再下注" if args.bet_at == "lists" else "让分"
    print(f"# 关卡 2：{title}（{now:%Y-%m-%d %H:%M} UTC）\n", file=out)
    print(gate2.gate2_markdown(result), file=out)
    return 0


def _injuries(args: argparse.Namespace, out: TextIO) -> int:
    """Fetch the official injury reports a scan before each game would have seen."""
    import sqlite3

    from .injuryreport import InjuryArchive, fetch_slots, known_slot
    from .schedule import scans_between

    db = sqlite3.connect(args.db)
    starts = [
        datetime.fromisoformat(start)
        for (start,) in db.execute(
            "SELECT start FROM games WHERE substr(start, 1, 10) BETWEEN ? AND ?",
            (args.first.isoformat(), args.last.isoformat()),
        )
    ]
    db.close()
    slots = set()
    for tip in starts:
        for moment in scans_between(
            tip - timedelta(hours=args.hours_before), tip - timedelta(hours=1)
        ):
            slots.add(known_slot(moment))
        slots.add(known_slot(tip - timedelta(minutes=5)))  # the last before the game
    print(f"{len(starts)} 场比赛，需要 {len(slots)} 份报告", file=out, flush=True)

    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    keep = Path(args.keep_pdfs) if args.keep_pdfs else None
    scratch = Path(args.archive).with_suffix(".scratch.pdf")
    with InjuryArchive(args.archive) as archive:
        result = fetch_slots(
            archive, slots, keep_pdfs=keep, pause=args.pause, progress=progress, scratch=scratch
        )
    print(
        f"读入 {result.fetched} 份，未发布 {result.missing} 份，读不了 {result.failed} 份，"
        f"已有 {result.skipped} 份；读不出的行共 {result.unread_lines} 行",
        file=out,
    )
    return 0 if result.failed == 0 else 1


def _gate1(args: argparse.Namespace, out: TextIO, now: datetime) -> int:
    from . import gate1
    from .gamemodel import HistoryData

    data = HistoryData.load(args.db)
    audit = gate1.audit_lines(data)
    print(f"# 关卡 1（{now:%Y-%m-%d %H:%M} UTC，{len(data.games)} 场比赛）\n", file=out)
    print("## 盘口核对\n", file=out)
    print(gate1.audit_markdown(audit), file=out)
    if args.step == "audit":
        return 0
    closing = gate1.closing_lines(data, audit)

    def progress(trial: gate1.Trial, done: int, count: int) -> None:
        print(f"  调参 {done}/{count}：{gate1.settings_text(trial.settings)}", file=sys.stderr)

    trials = gate1.tune(data, closing, progress=progress)
    print("\n## 调参（只用 2016-17 赛季，去掉开头 60 场）\n", file=out)
    print(gate1.trials_markdown(trials), file=out)
    if args.step == "tune":
        return 0
    best = trials[0].settings
    v1 = gate1.v1_forecasts(data, gate1.v1_boxes(args.db))
    result = gate1.evaluate(data, closing, audit, best, v1)
    print(f"\n## 评分（2017-18 起，选定的设置：{gate1.settings_text(best)}）\n", file=out)
    print(gate1.evaluation_markdown(result), file=out)
    print("\n## 判定\n", file=out)
    print(gate1.verdict_markdown(result), file=out)
    return 0


def _history(
    args: argparse.Namespace, out: TextIO, sleep: Callable[[float], None], now: datetime
) -> int:
    current = season_of(now)
    last = args.last_season if args.last_season is not None else current
    if args.action == "fetch":
        from .historydb import loaded_ids

        result = fetch(
            JsonClient(timeout=60.0, attempts=4, backoff=2.0),
            Path(args.raw),
            range(args.first_season, last + 1),
            current=current,
            pause=args.pause,
            sleep=sleep,
            out=out,
            skip=loaded_ids(args.skip_loaded) if args.skip_loaded else (),
        )
        listed = sum(result.seasons.values())
        print(
            f"已列出 {len(result.seasons)} 个赛季 {listed} 场已结束的比赛：本次下载 {result.saved} 场，"
            f"之前已有 {result.already} 场，失败 {len(result.failed)} 场。",
            file=out,
        )
        for problem in result.failed[:20]:
            print(f"  失败：{problem}", file=out)
        return 0 if not result.failed else 1
    from .historydb import load

    summary = load(Path(args.raw), Path(args.db), range(args.first_season, last + 1), out=out)
    print(summary, file=out)
    return 0


def _bad_option(args: argparse.Namespace) -> str | None:
    """What is wrong with the options, in words; None when nothing is."""
    if getattr(args, "hours", 1.0) <= 0:
        return "--hours 必须大于 0"
    if hasattr(args, "tz"):
        try:
            ZoneInfo(args.tz)
        except (ZoneInfoNotFoundError, ValueError):
            return f"不认识的时区：{args.tz}"
    if getattr(args, "bankroll", 1.0) <= 0:
        return "--bankroll 必须大于 0"
    if getattr(args, "warmup", 0) < 0:
        return "--warmup 不能小于 0"
    season = getattr(args, "season", None)
    if season is not None and not 2003 <= season <= 2100:
        return "--season 是赛季结束的年份，例如 2027 表示 2026-27 赛季"
    since = getattr(args, "since", None)
    if since is not None:
        try:
            date.fromisoformat(since)
        except ValueError:
            return f"--since 要写成 2026-12-06 这样的日期，不认识：{since}"
    if getattr(args, "own", False):
        with_book = [
            flag
            for flag, on in (
                ("--totals-b", args.totals_b),
                ("--spreads-paper", args.spreads_paper),
                ("--with-players", args.with_players),
            )
            if on
        ]
        if with_book:
            return f"{'、'.join(with_book)} 要用 DraftKings，不能和 --own 一起用"
    return None


def _scan(
    args: argparse.Namespace,
    source: MarketSource,
    sportsbook: Sportsbook,
    within: timedelta,
    out: TextIO,
    now: datetime,
):
    """Take a snapshot, price it, print the report; archive it all when a database is given."""
    store = Store(args.db) if args.db else None
    schedule_problems: list[str] = []
    try:
        snap = take_snapshot(source, now=now, within=within, store=store)
        book_games: list[EspnGame] = []
        from_espn: list[EspnGame] = []
        for day in sorted({m.game.date.replace("-", "") for m in snap.markets}):
            try:
                games, _ = sportsbook.scoreboard(day)
            except BlockedHost:
                raise
            except HttpError as exc:
                # The day's games are in the scan database, which ingest has just brought up
                # to date; without one the scan cannot go on.
                if store is None:
                    raise
                games = _stored_scoreboard(store, day)
                schedule_problems.append(f"{day[:4]}-{day[4:6]}-{day[6:]}（{exc}）")
            else:
                from_espn += games
            book_games += games
        injuries: list[Injury] | None
        injury_problem = None
        try:
            injuries, _ = sportsbook.injuries()
        except BlockedHost:
            raise
        except HttpError as exc:
            # The scan is still worth having without the injury list.
            injuries, injury_problem = None, str(exc)

        usage = rotations = None
        seasons = {game.season for game in book_games}
        if store is not None and seasons:
            season = max(seasons)
            usage = store.player_usage(season) or None
            rotations = _rotations(store, season)

        # The news is read before the games are priced (every game of the snapshot is
        # scanned, so its teams are the snapshot's), for a model that goes by it.
        reporting, news_problems = _news(
            sportsbook, sorted({team for m in snap.markets for team in (m.game.away, m.game.home)})
        )
        own_run = None
        if args.own:
            own_run, result = _own_scan(
                args,
                snap,
                book_games,
                injuries=injuries,
                reporting=reporting,
                store=store,
                sportsbook=sportsbook,
            )
        else:
            result = scan(
                snap,
                book_games,
                Settings(bankroll=args.bankroll),
                rotations=rotations,
                injuries=injuries,
            )
        relevant = None
        if reporting is not None:
            relevant = headlines(result, reporting, injuries=injuries, usage=usage)
        totals_section = None
        if args.totals_b:
            totals_section = _totals_b_section(args, snap, book_games, store, ZoneInfo(args.tz))
        spreads_section = None
        if args.spreads_paper:
            spreads_section = _spreads_section(
                result, snap, store, Settings(bankroll=args.bankroll), ZoneInfo(args.tz)
            )
        own_section = None
        if args.own:
            own_section = _own_section(result, snap, store, args.bankroll)
            spread_form_section = _spread_form_section(args, own_run, result, snap, store)
            text, count = _form_section(own_run, snap, store, args.bankroll)
            own_section = (f"{own_section[0]}\n\n{text}", own_section[1] + count)
        news_margin_section = None
        if args.own and args.morale:
            news_margin_section = _news_margin_section(args, result, snap, store)
        players_section = None
        with_players: list[tuple[str, str, int]] = []
        players_run = own_run  # the player model's run at this scan, if it ran
        if args.players or args.with_players:
            # With --own the player model already ran (_own_scan); give both the same options.
            run = own_run
            if run is None:
                run = _player_model(
                    args,
                    result,
                    snap,
                    book_games,
                    injuries=injuries,
                    reporting=reporting,
                    store=store,
                    sportsbook=sportsbook,
                )
                players_run = run
            if store is not None:
                margins = []
                for slug, (_, v) in run.views.items():
                    plain = run.plain.get(slug, v)
                    margins.append(
                        (
                            slug,
                            v.game.start,
                            v.margin,
                            v.sd,
                            v.home_win,
                            plain.margin,
                            plain.home_win,
                        )
                    )
                store.record_player_margins(snap.taken_at, margins)
                if run.news is not None:
                    store.record_player_news(snap.taken_at, _news_rows(run))
            if args.players:
                players_section = _players_section(
                    args,
                    result,
                    snap,
                    store,
                    ZoneInfo(args.tz),
                    run.views,
                    run.problem,
                    context=run.context,
                    news=run.news,
                    rosters=run.rosters,
                    unloaded=run.unloaded,
                    schedule_problem=run.schedule_problem,
                    report_used=run.report_used,
                )
            if args.with_players:
                with_players = _with_players_sections(
                    args, result, snap, book_games, store, ZoneInfo(args.tz), run
                )
        team_totals_section = None
        if own_run is not None:
            team_totals_section = _team_totals_section(
                args, own_run, result, snap, store, ZoneInfo(args.tz)
            )
        morale_section = None
        if args.morale:
            morale_section = _morale_section(args, result, store, ZoneInfo(args.tz))
        # The models' bets of the games this scan recorded, as one recommendation per
        # game (nbapoly.combined); read from what the rules have just recorded.
        combined_section = None
        if args.own and args.players and store is not None:
            from . import combined

            combined_section = combined.section(store, snap.taken_at, ZoneInfo(args.tz))
        changes = unseen = None
        if store is not None:
            changes = _changes(store, result, injuries, rotations, own=args.own)
            for game in from_espn:
                if game.season_type in KEPT_SEASON_TYPES:
                    store.record_game(game, snap.taken_at)
            if players_run is not None and players_run.read_rosters:
                store.record_rosters(snap.taken_at, players_run.read_rosters)
            _archive(store, result, injuries, first=not args.no_first and not args.own)
            if reporting is not None:
                unseen = {item.id for item in store.record_news(reporting, snap.taken_at)}
    finally:
        if store is not None:
            store.close()
    text = scan_markdown(
        result,
        tz=ZoneInfo(args.tz),
        injuries=injuries,
        usage=usage,
        changes=changes,
        news=relevant,
        unseen_news=unseen,
        first=not args.no_first and not args.own,
        own=args.own,
    )
    if own_section is not None:
        from .ownmodel import NAME
        from .report import add_paper_section

        text = add_paper_section(text, own_section[0], NAME, own_section[1])
        from .spreadform import NAME as FORM_NAME

        text = add_paper_section(text, spread_form_section[0], FORM_NAME, spread_form_section[1])
    if news_margin_section is not None:
        from .newsmargin import NAME as NEWS_NAME
        from .report import add_paper_section

        text = add_paper_section(text, news_margin_section[0], NEWS_NAME, news_margin_section[1])
    if totals_section is not None:
        from .livetotals import add_to_report

        text = add_to_report(text, *totals_section)
    if spreads_section is not None:
        from .livespreads import add_to_report as add_spreads

        text = add_spreads(text, *spreads_section)
    if players_section is not None:
        from .liveplayers import add_to_report as add_players

        text = add_players(text, *players_section)
    if with_players:
        from .report import add_paper_section

        for section, name, count in with_players:
            text = add_paper_section(text, section, name, count)
    if team_totals_section is not None:
        from .report import add_paper_section
        from .teamtotals import NAME as TEAM_TOTALS

        text = add_paper_section(text, team_totals_section[0], TEAM_TOTALS, team_totals_section[1])
    if combined_section is not None:
        from .combined import add_to_report as add_combined

        text = add_combined(text, combined_section)
    if morale_section is not None:
        text = text.rstrip("\n") + "\n\n" + morale_section + "\n"
    print(text, file=out)
    if injury_problem is not None:
        print(f"\n伤病名单这次没取到：{injury_problem}", file=out)
    if news_problems:
        print(f"\n有 {len(news_problems)} 个新闻源这次没取到：{'；'.join(news_problems)}", file=out)
    if schedule_problems:
        print(
            f"\nESPN 的赛程这次没取到，这些日子按扫描数据库里存的比赛算：{'；'.join(schedule_problems)}",
            file=out,
        )
    if snap.unreadable:
        shown = "；".join(snap.unreadable[:UNREADABLE_SHOWN])
        more = "等" if len(snap.unreadable) > UNREADABLE_SHOWN else ""
        print(
            f"\n有 {len(snap.unreadable)} 本订单簿这次读不了（这些结果当作没有报价）：{shown}{more}",
            file=out,
        )
    return snap


#: The report names this many of the order books that could not be read, and counts the rest.
UNREADABLE_SHOWN = 5


def _stored_scoreboard(store: Store, day: str) -> list[EspnGame]:
    """The games on record for ESPN's scoreboard of ``day`` (``YYYYMMDD``, a US Eastern date)."""
    wanted = datetime.strptime(day, "%Y%m%d").date()
    eastern = ZoneInfo("America/New_York")
    return [game for game in store.games() if game.start.astimezone(eastern).date() == wanted]


def _totals_b_section(
    args: argparse.Namespace,
    snap: Any,
    book_games: Sequence[EspnGame],
    store: Store | None,
    tz: Any,
    *,
    rule: str | None = None,
    players: Any = None,
    render: Callable[..., str] | None = None,
) -> tuple[str, int]:
    """Totals model B's calls at this scan, as a report section, and how many new bets.

    Games are called once: those called before (kept in the scan database)
    are shown again with the price now, not called again. With ``players``
    (``livetotals.PlayerTotal``) this is the version with the player model,
    called under ``rule`` and shown by ``render``.
    """
    from . import gate1, gate2, livetotals
    from .gamemodel import HistoryData
    from .injuryreport import InjuryArchive
    from .minutes import Knowledge, load_names, load_reports

    rule = livetotals.RULE if rule is None else rule
    render = livetotals.markdown if render is None else render
    now = snap.taken_at
    earlier = store.totals_b_calls(rule) if store is not None else {}
    due = livetotals.due(snap.markets, now, earlier)
    ladders_dir = Path(args.totals_ladders)
    needed = [Path(args.history), ladders_dir / "listed.json", ladders_dir / "history.jsonl"]
    schedule = [(team, g.start) for g in book_games for team in (g.home, g.away)] + [
        (team, m.start) for m in snap.markets if m.start for team in (m.game.home, m.game.away)
    ]

    def model(games: Sequence[tuple[Any, datetime]]) -> Any:
        with InjuryArchive(args.injuries) as archive:
            livetotals.fetch_latest_report(archive, now)
        data = HistoryData.load(args.history)
        closing = gate1.closing_lines(data, gate1.audit_lines(data))
        boxes = gate1.v1_boxes(args.history)
        knowledge = Knowledge(data, load_names(args.history), load_reports([args.injuries]))
        ladders = gate2.load_ladders(ladders_dir / "listed.json", ladders_dir / "history.jsonl")
        return livetotals.forecast(
            data, closing, boxes, knowledge, ladders, games, now, schedule, players=players
        )

    calls: list[Any] = []
    skipped: list[Any] = []
    problem = None
    missing = [str(path) for path in needed if not path.exists()]
    if due and missing:
        problem = "缺数据文件 " + "、".join(missing)
    elif due:
        try:
            calls, skipped = livetotals.make_calls(
                due, snap.books, model, now, Settings(bankroll=args.bankroll)
            )
        except BlockedHost:
            raise
        except Exception as exc:  # noqa: BLE001 - the first version's scan must still come out
            problem = f"{type(exc).__name__}: {exc}"
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, rule)
    section = render(calls, skipped, earlier, snap.books, now, tz, problem=problem)
    return section, sum(1 for call in calls if call.bet is not None)


def _spreads_section(
    result: Scan,
    snap: Any,
    store: Store | None,
    settings: Settings,
    tz: Any,
) -> tuple[str, int]:
    """The spreads rule's calls at this scan, as a report section, and how many new bets.

    Games are called once: those called before (kept in the scan database)
    are shown again with the price now, not called again.
    """
    from . import livespreads

    now = snap.taken_at
    earlier = store.totals_b_calls(livespreads.RULE) if store is not None else {}
    calls: list[Any] = []
    unclaimed = livespreads.Unclaimed()
    problem = None
    try:
        calls, unclaimed = livespreads.make_calls(
            result.games, snap.markets, snap.books, now, earlier, settings
        )
    except Exception as exc:  # noqa: BLE001 - the first version's scan must still come out
        problem = f"{type(exc).__name__}: {exc}"
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, livespreads.RULE)
    section = livespreads.markdown(calls, unclaimed, earlier, snap.books, now, tz, problem=problem)
    return section, sum(1 for call in calls if call.bet is not None)


def _book_margins(games: Sequence[Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Polymarket's and DraftKings' home margins, by game slug, where the scan read them."""
    polymarket: dict[str, float] = {}
    draftkings: dict[str, float] = {}
    for scanned in games:
        if scanned.model is None:
            continue
        slug = scanned.game.slug
        if scanned.line is not None and scanned.line.home_spread is not None:
            book = -scanned.line.home_spread
            draftkings[slug] = book
        else:
            book = scanned.model.mu_home - scanned.model.mu_away
        if scanned.margin_gap is not None:
            polymarket[slug] = book + scanned.margin_gap
    return polymarket, draftkings


@dataclass
class _PlayerRun:
    """The player model at a scan: its views of the games by slug, or why there are none."""

    views: dict[str, tuple[Any, Any]]
    problem: str | None = None
    #: What the views were worked out from (``liveplayers.Context``, days played), for more.
    context: Any = None
    days: Any = None
    #: The views without the injury news, by slug (where the news changed something).
    plain: dict[str, Any] = field(default_factory=dict)
    #: The injury news read at the scan (``newsplay.Readings``); None when not read.
    news: Any = None
    #: What the rosters read at the scan did (``liveplayers.Rosters``); None when not read.
    rosters: Any = None
    #: Games of the schedule that started three hours before the scan, were not called off,
    #: and are not in the history database: the model could not learn from them (``EspnGame``).
    unloaded: tuple[Any, ...] = ()
    #: Why the day before the scan's games could not be read for the back-to-backs, if so.
    schedule_problem: str | None = None
    #: Which official injury report the model went by (``liveplayers.ReportUsed``).
    report_used: Any = None
    #: The rosters read at the scan, as read (team -> athlete id -> name), for the archive.
    read_rosters: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    #: The new algorithm for spreads by season, once worked out (``spreadform.Margins``).
    margins: dict[int, Any] = field(default_factory=dict)
    #: What the own model has been missing lately (:func:`_recent_misses`), once worked out.
    misses: list[Any] | None = None


def _news_rows(run: _PlayerRun) -> list[tuple[str, Any, float | None]]:
    """(game slug, decision, chance by the report alone) of every player the news was read for."""
    rows = []
    for slug, decisions in run.news.decisions.items():
        found = run.views.get(slug)
        players = {}
        if found is not None:
            players = {p.athlete: p for side in found[1].sides for p in side.players}
        for athlete, decision in decisions.items():
            player = players.get(athlete)
            if player is None:
                chance = None
            elif player.report_chance is not None:
                chance = player.report_chance
            else:
                chance = player.chance
            rows.append((slug, decision, chance))
    return rows


def _news_readings(
    context: Any,
    rows: Mapping[str, Any],
    days: Any,
    now: datetime,
    injuries: Sequence[Injury] | None,
    reporting: Sequence[NewsItem] | None,
    store: Store | None,
) -> Any:
    """What the AI reads in the injury news of the games in the calling window."""
    from . import newsplay

    articles: dict[str, NewsItem] = {}
    if store is not None:
        for item, first_seen in store.news(now - newsplay.LOOK_BACK):
            if first_seen <= now:
                articles[item.id] = item
    for item in reporting or []:
        articles[item.id] = item
    evidence = newsplay.gather(context, rows, days, now, injuries or [], articles.values())
    return newsplay.read_news(
        evidence,
        reader=lambda: newsplay.make_reader(),
        kept=store.news_read if store is not None else None,
        keep=store.record_news_read if store is not None else None,
    )


def _live_rows(games: Sequence[Any], book_games: Sequence[EspnGame]) -> dict[str, Any]:
    """Each scanned game in the shape the player model takes, by slug.

    A game ESPN lists at a neutral site (the NBA Cup final, games abroad) is
    marked so, and its "home" team gets no home edge, as in the fits.
    """
    from . import livetotals
    from .scan import _match

    rows: dict[str, Any] = {}
    for g in games:
        espn = _match(g.game, g.start, list(book_games))
        neutral = espn is not None and espn.neutral
        rows[g.game.slug] = livetotals.live_game(g.game, g.start, neutral=neutral)
    return rows


#: How far before and after a scan the schedule is read for the player model's back-to-backs.
AROUND = timedelta(days=3)
#: ESPN's marks of games that will not be played when they were to be.
CALLED_OFF = ("STATUS_POSTPONED", "STATUS_CANCELED")


def _schedule_around(
    store: Store | None, sportsbook: Any, snap: Any
) -> tuple[list[EspnGame], str | None]:
    """ESPN's games from :data:`AROUND` before the scan to as long after, as far as known.

    From the scan database's games, which ``ingest`` brings up to date (this
    month's and last month's) before every scheduled scan. Without a database,
    or with no game on record in those days, from ESPN's scoreboard of the day
    before the earliest day scanned. The second value says why that could not
    be read; the model then goes by what else it knows.
    """
    now = snap.taken_at
    if store is not None:
        near = [
            game
            for game in store.games(season_types=KEPT_SEASON_TYPES)
            if now - AROUND <= game.start <= now + AROUND
        ]
        if near:
            return near, None
    days = sorted({market.game.date for market in snap.markets})
    scoreboard = getattr(sportsbook, "scoreboard", None)
    if not days or scoreboard is None:
        return [], None
    before = date.fromisoformat(days[0]) - timedelta(days=1)
    try:
        games, _ = scoreboard(before.strftime("%Y%m%d"))
    except BlockedHost:
        raise
    except Exception as exc:  # noqa: BLE001 - the back-to-backs go by what else is known
        return [], f"{type(exc).__name__}: {exc}"
    return [game for game in games if game.season_type in KEPT_SEASON_TYPES], None


def _days_played(
    data: Any, book_games: Sequence[EspnGame], around: Sequence[EspnGame], markets: Sequence[Any]
) -> tuple[dict[str, set[date]], list[EspnGame]]:
    """Each team's US days with a game, for the back-to-backs; and ESPN's games among them.

    From the history database (``data``), ESPN's scoreboards of the days
    scanned (``book_games``) and of the days around the scan (``around``), and
    the scan's markets; games called off do not count. ``around`` is kept apart
    from ``book_games``, which also pairs markets with games: the same two teams
    can meet on two days running.
    """
    from . import liveplayers

    playing = [game for game in [*book_games, *around] if game.status not in CALLED_OFF]
    schedule = [(team, g.start) for g in playing for team in (g.home, g.away)] + [
        (team, m.start) for m in markets if m.start for team in (m.game.home, m.game.away)
    ]
    return liveplayers.played_days(data, schedule), playing


def _unloaded(data: Any, schedule: Sequence[EspnGame], now: datetime) -> tuple[EspnGame, ...]:
    """The games of ``schedule`` that started three hours before ``now`` and ``data`` lacks.

    Only games of the kinds the history keeps (``KEPT_SEASON_TYPES``) count.
    """
    from .minutes import RESULT_DELAY

    have = {game.espn_id for game in data.games}
    missing: dict[str, EspnGame] = {}
    for game in schedule:
        kept = game.season_type in KEPT_SEASON_TYPES
        if kept and game.start <= now - RESULT_DELAY and game.espn_id not in have:
            missing.setdefault(game.espn_id, game)
    return tuple(sorted(missing.values(), key=lambda game: (game.start, game.espn_id)))


def _player_model(
    args: argparse.Namespace,
    result: Scan,
    snap: Any,
    book_games: Sequence[EspnGame],
    *,
    injuries: Sequence[Injury] | None = None,
    reporting: Sequence[NewsItem] | None = None,
    store: Store | None = None,
    sportsbook: Any = None,
) -> _PlayerRun:
    """The player model's view of every game the scan priced that has not started.

    A game whose own view fails is left out; when none can be worked out the
    run says why. Unless ``--no-player-news``, the injury news of the games in
    the calling window is read first (``newsplay``) and goes before the report.
    With ``sportsbook`` (``EspnClient``), each side's roster is read first and
    decides who belongs to it (``minutes.Knowledge.use_rosters``): a player
    traded since his last game counts for his new team. A roster that cannot be
    read leaves that team to its box scores, as before.

    A side on the second night of a back-to-back is known from the history
    database, the scan's markets, ESPN's scoreboard of the days scanned and the
    schedule around the scan (:func:`_schedule_around`): last night's games are
    under way or over by the night's first scans, and not in the history yet
    when its update has not caught up. Games called off do not count.
    """
    from . import liveplayers, livetotals, newsplay
    from . import stints as stints_module
    from .gamemodel import HistoryData
    from .injuryreport import InjuryArchive
    from .minutes import Knowledge, load_names, load_reports
    from .playermodel import History

    now = snap.taken_at
    games = [g for g in result.games if g.start is not None and g.start > now]
    if not games:
        return _PlayerRun({})
    missing = [path for path in (args.history, args.injuries) if not Path(path).exists()]
    if missing:
        return _PlayerRun({}, "缺数据文件 " + "、".join(missing))
    views: dict[str, tuple[Any, Any]] = {}
    try:
        with InjuryArchive(args.injuries) as archive:
            livetotals.fetch_latest_report(archive, now)
        stints_module.build(args.history, args.stints)
        data = HistoryData.load(args.history)
        knowledge = Knowledge(data, load_names(args.history), load_reports([args.injuries]))
        teams = sorted({team for g in games for team in (g.game.home, g.game.away)})
        read, unread = _rosters(sportsbook, teams)
        knowledge.use_rosters(read, now)
        context = liveplayers.Context(data, knowledge, History.load(args.history, args.stints))
        report = knowledge.report_at(now)
        report_used = liveplayers.ReportUsed(report.made if report is not None else None)
        around, schedule_problem = _schedule_around(store, sportsbook, snap)
        days, playing = _days_played(data, book_games, around, snap.markets)
        unloaded = _unloaded(data, playing, now)
    except BlockedHost:
        raise
    except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
        return _PlayerRun({}, f"{type(exc).__name__}: {exc}")
    rows = _live_rows(games, book_games)
    news = None
    if not getattr(args, "no_player_news", False):
        try:
            news = _news_readings(context, rows, days, now, injuries, reporting, store)
        except BlockedHost:
            raise
        except Exception as exc:  # noqa: BLE001 - without the news the model goes by the report
            news = newsplay.Readings({}, problem=f"{type(exc).__name__}: {exc}")
    plain: dict[str, Any] = {}
    failed = None
    for scanned in games:
        slug = scanned.game.slug
        try:
            row = rows[slug]
            view = liveplayers.view(context, row, now, days)
            said = newsplay.overrides(news.decisions.get(slug, {})) if news is not None else {}
            if said:
                plain[slug] = view
                view = liveplayers.view(context, row, now, days, news=said)
            views[slug] = (scanned.game, view)
        except BlockedHost:
            raise
        except Exception as exc:  # noqa: BLE001 - one game's trouble must not stop the others
            failed = failed or f"{type(exc).__name__}: {exc}"
    rosters = _roster_summary(read, unread, knowledge) if sportsbook is not None else None
    if not views and failed is not None:
        return _PlayerRun({}, failed, news=news, rosters=rosters, read_rosters=read)
    return _PlayerRun(
        views,
        None,
        context,
        days,
        plain,
        news,
        rosters,
        unloaded,
        schedule_problem,
        report_used,
        read,
    )


def _roster_summary(
    read: Mapping[str, Mapping[str, str]], unread: Sequence[str], knowledge: Any
) -> Any:
    """What the rosters read at a scan did (``liveplayers.Rosters``), for the report.

    A roster that names too few players is not used (``Knowledge.use_rosters``): it
    counts as not read, with how many players it named.
    """
    from . import liveplayers

    short = {team: len(players) for team, players in read.items() if team not in knowledge.rosters}
    return liveplayers.Rosters(
        read=tuple(sorted(knowledge.rosters)),
        unread=tuple(unread) + tuple(sorted(short)),
        short=short,
        moves=dict(knowledge.moves),
    )


#: Rosters that fail one after another mean ESPN's roster service is down: the rest of the
#: teams are not asked (each would be tried for the client's full time) and go unread.
ROSTER_FAILURES_IN_A_ROW = 2


def _rosters(sportsbook: Any, teams: Sequence[str]) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Each team's roster now (``EspnClient.roster``), and the teams whose could not be read.

    After :data:`ROSTER_FAILURES_IN_A_ROW` failures in a row the teams left are not asked.
    """
    fetch = getattr(sportsbook, "roster", None)
    if fetch is None:
        return {}, []
    read: dict[str, dict[str, str]] = {}
    unread: list[str] = []
    failures = 0
    for team in teams:
        if failures >= ROSTER_FAILURES_IN_A_ROW:
            unread.append(team)
            continue
        try:
            read[team] = dict(fetch(team))
        except BlockedHost:
            raise
        except Exception:  # noqa: BLE001 - without it the team goes by its box scores
            unread.append(team)
            failures += 1
        else:
            failures = 0
    return read, unread


def _players_section(
    args: argparse.Namespace,
    result: Scan,
    snap: Any,
    store: Store | None,
    tz: Any,
    views: Mapping[str, tuple[Any, Any]],
    problem: str | None,
    *,
    context: Any = None,
    news: Any = None,
    rosters: Any = None,
    unloaded: Sequence[Any] = (),
    schedule_problem: str | None = None,
    report_used: Any = None,
) -> tuple[str, int]:
    """The player model at this scan, as a report section, and how many new paper bets.

    Every game in the window is shown as the model sees it now; games are
    recorded once (kept in the scan database) and not recorded again, under
    the rule on spreads and the one on game totals (:func:`_player_totals`),
    whose bets are counted together. ``context`` is what the views were
    worked out from (``liveplayers.Context``). ``news``
    is what the AI read of the injury news (``newsplay.Readings``), ``rosters``
    what the rosters read at the scan changed (``liveplayers.Rosters``);
    ``unloaded``, ``schedule_problem`` and ``report_used`` are :class:`_PlayerRun`'s.
    """
    from . import liveplayers

    now = snap.taken_at
    earlier = store.totals_b_calls(liveplayers.RULE) if store is not None else {}
    window = [
        g for g in result.games if g.start is not None and liveplayers.in_window(g.start, now)
    ]
    polymarket, draftkings = _book_margins(window)
    inside = {g.game.slug for g in window}
    shown = {slug: view for slug, view in views.items() if slug in inside}
    calls: list[Any] = []
    waiting = 0
    modelled = bool(window) and problem is None
    if not window:
        problem = None
    elif problem is None:
        try:
            calls, waiting = liveplayers.make_calls(
                window,
                snap.markets,
                snap.books,
                {slug: v for slug, (_, v) in shown.items()},
                now,
                earlier,
                Settings(bankroll=args.bankroll),
            )
        except BlockedHost:
            raise
        except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
            problem = f"{type(exc).__name__}: {exc}"
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, liveplayers.RULE)
            store.record_player_call(call)
    section = liveplayers.markdown(
        shown,
        calls,
        earlier,
        polymarket,
        draftkings,
        now,
        tz,
        waiting=waiting,
        problem=problem,
        news=news,
        rosters=rosters,
        unloaded=[(game.away, game.home) for game in unloaded],
        schedule_problem=schedule_problem,
        report_used=report_used,
    )
    bets = sum(1 for call in calls if call.bet is not None)
    if modelled:
        totals, on_totals = _player_totals(args, window, snap, store, tz, shown, context)
        section, bets = f"{section}\n\n{totals}", bets + on_totals
    return section, bets


def _player_totals(
    args: argparse.Namespace,
    window: Sequence[Any],
    snap: Any,
    store: Store | None,
    tz: Any,
    views: Mapping[str, tuple[Any, Any]],
    context: Any,
) -> tuple[str, int]:
    """The player model's rule on game totals (``playertotals``): its part of the section, and new bets.

    With ``--own`` the model's totals are those the scan was priced from;
    without, they are worked out here. A game whose total fails waits for a
    later scan.
    """
    from . import liveplayers, ownmodel, playertotals

    owns: dict[str, Any] = {g.game.slug: g.own.own for g in window if g.own is not None}
    for slug, (_game, view) in views.items():
        if slug in owns or args.own:
            continue
        try:
            owns[slug] = ownmodel.from_view(view, liveplayers.points(context, view))
        except BlockedHost:
            raise
        except Exception:  # noqa: BLE001 - one game's trouble must not stop the others
            continue
    earlier = store.totals_b_calls(playertotals.RULE) if store is not None else {}
    calls: list[Any] = []
    waiting, problem = 0, None
    try:
        calls, waiting = playertotals.make_calls(
            window,
            snap.markets,
            snap.books,
            owns,
            snap.taken_at,
            earlier,
            Settings(bankroll=args.bankroll),
        )
    except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
        problem = f"{type(exc).__name__}: {exc}"
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, playertotals.RULE)
    text = playertotals.markdown(window, owns, calls, earlier, tz, waiting=waiting, problem=problem)
    return text, sum(1 for call in calls if call.bet is not None)


def _with_players_sections(
    args: argparse.Namespace,
    result: Scan,
    snap: Any,
    book_games: Sequence[EspnGame],
    store: Store | None,
    tz: Any,
    run: _PlayerRun,
) -> list[tuple[str, str, int]]:
    """The versions of the earlier rules with the player model: (section, name, new bets) each.

    All are worked out from the same scan as the originals, which they leave
    as they were; their records go to the scan database under rules of their own.
    """
    from . import liveplayers, livespreads, livetotals, withplayers

    now = snap.taken_at
    settings = Settings(bankroll=args.bankroll)
    margins = withplayers.games_with((slug, v) for slug, (_, v) in run.views.items())
    out: list[tuple[str, str, int]] = []

    # The player model's expected points, of the scan's games and of the past games the
    # movement model learns from: each worked out once and kept.
    kept = store.player_totals(liveplayers.PLAY_VERSION) if store is not None else {}
    new_points: list[tuple[str, datetime, float, float, float]] = []

    def points_of(
        game: Any, moment: datetime, view: Any = None
    ) -> tuple[float, float, float] | None:
        key = (game.espn_id, moment)
        if key not in kept:
            try:
                if view is None:
                    view = liveplayers.view(run.context, game, moment, run.days)
                kept[key] = liveplayers.points(run.context, view)
            except BlockedHost:
                raise
            except Exception:  # noqa: BLE001 - a game the model cannot work out is left out
                return None
            new_points.append((game.espn_id, moment, *kept[key]))
        return kept[key]

    # The first version's anchors are regulation scores, so it is given the model's
    # regulation total; the movement model compares the model with Polymarket's line,
    # which counts overtime, so it gets the total with overtime.
    totals: dict[str, float] = {}
    problem = run.problem
    if problem is None:
        for slug, (_, view) in run.views.items():
            value = points_of(view.game, now, view)
            if value is not None:
                totals[slug] = value[0] + value[1]

    variant = Scan(taken_at=now, games=[])
    first_problem = problem
    if first_problem is None:
        try:
            variant = withplayers.first_version(
                result, snap.markets, snap.books, margins, settings, totals=totals
            )
        except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
            first_problem = f"{type(exc).__name__}: {exc}"
    if store is not None:
        withplayers.record(store, variant)
    section = withplayers.first_markdown(
        variant, result, margins, tz, totals=totals, problem=first_problem
    )
    out.append((section, withplayers.FIRST_NAME, len(variant.bets)))

    def player_total(game: Any, moment: datetime) -> float | None:
        view = None
        if game.espn_id.startswith(livetotals.LIVE):
            found = run.views.get(game.espn_id[len(livetotals.LIVE) :])
            view = found[1] if found is not None else None
        value = points_of(game, moment, view)
        return None if value is None else value[2]

    if problem is None:
        section, count = _totals_b_section(
            args,
            snap,
            book_games,
            store,
            tz,
            rule=withplayers.TOTALS_RULE,
            players=player_total,
            render=withplayers.totals_markdown,
        )
    else:
        section = withplayers.totals_markdown([], [], {}, snap.books, now, tz, problem=problem)
        count = 0
    out.append((section, withplayers.TOTALS_NAME, count))
    if store is not None and new_points:
        store.record_player_totals(new_points, liveplayers.PLAY_VERSION)

    earlier = store.totals_b_calls(withplayers.SPREADS_RULE) if store is not None else {}
    calls: list[Any] = []
    unclaimed = livespreads.Unclaimed()
    spreads_problem = problem
    if spreads_problem is None:
        try:
            calls, unclaimed = livespreads.make_calls(
                result.games,
                snap.markets,
                snap.books,
                now,
                earlier,
                settings,
                players=margins,
                pull=withplayers.PULL,
            )
        except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
            spreads_problem = f"{type(exc).__name__}: {exc}"
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, withplayers.SPREADS_RULE)
    section = withplayers.spreads_markdown(
        calls, unclaimed, earlier, snap.books, now, tz, problem=spreads_problem
    )
    out.append((section, withplayers.SPREADS_NAME, sum(1 for c in calls if c.bet is not None)))
    return out


def _scored_news(
    store: Store, scorer: str, now: datetime
) -> tuple[list[Any], int, datetime | None]:
    """The news that counts in a team's index at ``now``: the articles with a score, how many
    still wait for one, and when the news was last read."""
    from . import morale

    since = now - morale.WINDOW
    last = store.last_morale_collection(now)
    return (
        store.morale_articles(scorer, since),
        len(store.morale_pending(scorer, since, seen_by=now)),
        last[0] if last is not None else None,
    )


def _news_margin_section(
    args: argparse.Namespace, result: Scan, snap: Any, store: Store | None
) -> tuple[str, int]:
    """The own model's spreads with the news in them (``newsmargin``), beside the registered
    rule, which it leaves as it is: a report section, and how many new bets."""
    from . import morale, newsmargin

    if store is None:
        problem = "要带 --db：新闻和打分都存在扫描数据库里"
        return newsmargin.markdown([], 0, problem=problem), 0
    earlier = store.totals_b_calls(newsmargin.RULE)
    now = snap.taken_at
    try:
        scorer = args.morale_scorer or morale.scorer_name()
        articles, waiting_articles, collected_at = _scored_news(store, scorer, now)
        if not morale.whole(now, waiting_articles, collected_at):
            problem = "新闻还没读全或没打完分（见“新闻士气”一节），等下一次扫描"
            return newsmargin.markdown([], len(earlier), problem=problem), 0
        calls, waiting = newsmargin.make_calls(
            result, snap, articles, earlier, bankroll=args.bankroll
        )
    except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
        problem = f"{type(exc).__name__}: {exc}"
        return newsmargin.markdown([], len(earlier), problem=problem), 0
    for call in calls:
        store.record_totals_b_call(call.call, newsmargin.RULE)
    section = newsmargin.markdown(calls, len(earlier), waiting=waiting)
    return section, sum(1 for c in calls if c.call.bet is not None)


def _morale_section(args: argparse.Namespace, result: Scan, store: Store | None, tz: Any) -> str:
    """Each team's news morale index for the games in the window, recorded once a game."""
    from . import morale

    now = result.taken_at
    scorer = args.morale_scorer or morale.scorer_name()
    if store is None:
        return morale.markdown(
            result.games, [], [], 0, now, tz, scorer=scorer, waiting_articles=0,
            problem="要带 --db：新闻和打分都存在扫描数据库里",
        )  # fmt: skip
    articles, waiting_articles, collected_at = _scored_news(store, scorer, now)
    earlier = store.morale_calls(scorer)
    calls, _ = morale.make_calls(
        result.games,
        articles,
        now,
        earlier,
        waiting_articles=waiting_articles,
        collected_at=collected_at,
    )
    for call in calls:
        store.record_morale_call(
            call.game,
            scorer,
            call.taken_at,
            call.start,
            call.home_index,
            call.away_index,
            call.polymarket,
            call.draftkings,
            call.articles_json(),
        )
    return morale.markdown(
        result.games,
        articles,
        calls,
        len(earlier),
        now,
        tz,
        scorer=scorer,
        waiting_articles=waiting_articles,
        usage=store.morale_usage(scorer, now - timedelta(hours=24)),
        collected_at=collected_at,
    )


def _players(args: argparse.Namespace, out: TextIO, now: datetime) -> int:
    """Stints, ratings and the registered test of the player model."""
    from . import stints as stints_module

    if args.action == "stints":
        if not Path(args.history).exists():
            print(f"{args.history} 不存在。", file=out)
            return 1
        cut, troubled = stints_module.build(args.history, args.stints, rebuild=args.rebuild)
        print(f"新切了 {cut} 场比赛的上场五人段，其中 {troubled} 场有一节认不出阵容。", file=out)
        return 0
    if args.action == "ratings":
        from .playermodel import History, fit_ratings

        if not Path(args.history).exists():
            print(f"{args.history} 不存在。", file=out)
            return 1
        stints_module.build(args.history, args.stints)
        history = History.load(args.history, args.stints)
        ratings = fit_ratings(history, now)
        team_of: dict[str, tuple[float, str]] = {}
        for g, p, team in zip(history.box_game, history.box_player, history.box_team):
            athlete = history.players[int(p)]
            at = float(history.starts[int(g)])
            if athlete not in team_of or at >= team_of[athlete][0]:
                team_of[athlete] = (at, team)
        rows = [
            (a, v)
            for a, v in ratings.rating.items()
            if args.team is None or team_of.get(a, (0, ""))[1] == args.team.lower()
        ]
        rows.sort(key=lambda item: -item[1])
        print(
            f"球员评分（{now:%Y-%m-%d}，每 100 回合在场净胜分；主场优势 {ratings.home_edge:+.2f}，"
            f"联盟节奏 {ratings.pace:.1f} 回合）",
            file=out,
        )
        print("", file=out)
        print("| 球员 | 球队 | 评分 | 其中技术统计部分 | 近三年在场回合（按时间折算） |", file=out)
        print("|---|---|---|---|---|", file=out)
        for athlete, value in rows[: args.top]:
            print(
                f"| {history.names.get(athlete, athlete)} | {team_of.get(athlete, (0, '?'))[1].upper()} "
                f"| {value:+.2f} | {ratings.box_part[athlete]:+.2f} "
                f"| {ratings.possessions[athlete]:,.0f} |",
                file=out,
            )
        return 0
    if args.action == "totals":
        return _players_totals_test(args, out)
    # test, versions
    from . import liveplayers, recordtest
    from .livespreads import logged_bets
    from .review import _Closing, _finals, _settle

    if not Path(args.db).exists():
        print(f"{args.db} 还不存在。", file=out)
        return 1
    first = args.first or recordtest.FIRST_DAY
    last = args.last or recordtest.LAST_DAY
    with Store(args.db) as store:
        calls = store.player_calls()
        found = recordtest.outcomes(store, list(calls))
        rows = recordtest.rows_from(
            calls, lambda c: float(c["model"]) - float(c["polymarket"]), found, first, last
        )
        if args.action == "versions":
            text = _versions(store, rows, first, last)
        else:
            logged = logged_bets(store.totals_b_calls(liveplayers.RULE))
            settled = _settle(store, logged, _finals(store), _Closing(store))
            paper = recordtest.paper_result(settled, first, last)
            text = recordtest.players_markdown(rows, paper, first, last)
            # Games recorded before the chance of playing went by the report's state and
            # the injury news (players.md, change log of 2026-12-07) keep their records
            # and count; those recorded after are reckoned once more on their own.
            later = {slug for slug, call in calls.items() if call.get("play")}
            if any(row.game not in later for row in rows):
                text += "\n\n" + recordtest.players_markdown(
                    [row for row in rows if row.game in later],
                    recordtest.paper_result(
                        [s for s in settled if s.bet.game in later], first, last
                    ),
                    first,
                    last,
                    title="## 附带：上场概率改了以后记下的比赛（不参与结论）",
                    note="上场概率按伤病报告的状态分开算、有伤病新闻时先按新闻（`players.md` 修改记录，"
                    "PR 8）之后记下的比赛，单独再算一次；之前记下的比赛用的是原来的上场概率，"
                    "上面照记录算在里面。",
                    registered=False,
                )
            # And then, not part of the test either: the same numbers for each stretch of
            # recording time between the player model's changes (players.md, change log
            # of 2026-12-14).
            text += "\n\n" + recordtest.players_split_markdown(
                rows,
                settled,
                first,
                last,
                earlier_play={row.game for row in rows if row.game not in later},
            )
    print(text, file=out)
    return 0


def _players_totals_test(args: argparse.Namespace, out: TextIO) -> int:
    """The registered test of the player model's game totals (docs/preregistration/players-total.md)."""
    from . import playertotals

    if not Path(args.db).exists():
        print(f"{args.db} 还不存在。", file=out)
        return 1
    with Store(args.db) as store:
        began = playertotals.first_day(store)
        if began is None:
            print("扫描库里还没有球员模型大小球的记录（定时扫描带 --players 之后才有）。", file=out)
            return 0
        text = playertotals.check_markdown(
            store, args.first or began, args.last or playertotals.last_day(began)
        )
    print(text, file=out)
    return 0


def _ledger(args: argparse.Namespace, out: TextIO, now: datetime) -> int:
    """Every paper bet on record, settled, in one table; and every record as CSV."""
    from . import ledger

    if not Path(args.db).exists():
        print(f"{args.db} 还不存在。", file=out)
        return 1
    tz = ZoneInfo(args.tz)
    with Store(args.db) as store:
        found = ledger.lines(store)
    print(ledger.markdown(found, now, tz), file=out)
    if args.csv:
        # With a byte-order mark, so that Excel reads the Chinese as UTF-8.
        Path(args.csv).write_text(ledger.csv_text(found, tz), encoding="utf-8-sig")
    return 0


def _own(args: argparse.Namespace, out: TextIO, now: datetime) -> int:
    """The registered check of our own model (docs/preregistration/own-model.md)."""
    from . import ownmodel

    if not Path(args.db).exists():
        print(f"{args.db} 还不存在。", file=out)
        return 1
    with Store(args.db) as store:
        began = ownmodel.first_day(store)
        if began is None:
            print("扫描库里还没有自建模型的记录（定时扫描带 --own 之后才有）。", file=out)
            return 0
        first = args.first or began
        last = args.last or ownmodel.first_look(began)
        inputs = ownmodel.check_inputs(store)
        text = ownmodel.check_markdown(store, first, last, inputs=inputs)
        # After the registered check, not part of it: the same numbers for each stretch of
        # recording time between the player model's changes (own-model.md, change log of
        # 2026-12-14).
        text += "\n\n" + ownmodel.split_markdown(inputs, first, last)
        from . import newsmargin, recentform, spreadform, teamtotals

        spreads = spreadform.check_markdown(store, now)
        if spreads is not None:
            text += "\n\n" + spreads
        with_news = newsmargin.check_markdown(store, now)
        if with_news is not None:
            text += "\n\n" + with_news
        on_teams = teamtotals.report_markdown(store, now)
        if on_teams is not None:
            text += "\n\n" + on_teams
        # Last: own-total-form.md registers its verdict as "the last section".
        compared = recentform.comparison_markdown(store)
        if compared is not None:
            text += "\n\n" + compared
    print(text, file=out)
    return 0


def _versions(store: Store, rows: Sequence[Any], first: date, last: date) -> str:
    """The registered comparison of the earlier rules with their versions with the player model."""
    from . import recordtest, withplayers
    from .livespreads import logged_bets
    from .review import _Closing, _finals, _settle

    modelled = {
        (str(row["game"]), datetime.fromisoformat(str(row["taken_at"])))
        for row in store.player_margins()
    }
    final, closing = _finals(store), _Closing(store)

    def logged(rule: str) -> list[Any]:
        if rule == "bets":
            return [bet for bet in store.bets() if bet.held is None]
        if rule == withplayers.FIRST_RULE:
            return [bet for bet in store.rule_bets(rule) if bet.held is None]
        return logged_bets(store.totals_b_calls(rule))

    def settled(rule: str) -> list[Any]:
        kept = withplayers.counted(logged(rule), modelled)
        return withplayers.in_window(_settle(store, kept, final, closing), first, last)

    pairs = [
        withplayers.pair(name, settled(original), settled(version))
        for name, original, version in withplayers.PAIRS
    ]
    totals = withplayers.moves(
        store.totals_b_calls("paper-1pt"),
        store.totals_b_calls(withplayers.TOTALS_RULE),
        store.games(),
        first,
        last,
    )
    main = recordtest.movement(rows)
    with_close = sum(1 for r in rows if r.close is not None)
    return withplayers.comparison_markdown(main, with_close, pairs, totals, first, last)


def _morale(args: argparse.Namespace, feed: Any, out: TextIO, now: datetime) -> int:
    """Collect the news, score it, hand it out and take answers back, and the registered tests."""
    from . import morale

    model = args.model or morale.DEFAULT_MODEL
    scorer_name = args.scorer or morale.scorer_name(model)
    if args.action == "collect":
        items, problems = morale.collect(feed)
        with Store(args.db) as store:
            new = store.record_morale_news(items, now)
            store.record_morale_collection(now, len(items), new, problems)
        print(f"读了 {len(items)} 篇报道和长文，其中 {new} 篇是新的。", file=out)
        if problems:
            print(f"有 {len(problems)} 个新闻源这次没取到：{'；'.join(problems)}", file=out)
        return 0
    if args.action == "score":
        skipped = "这次没有打分：{}。新闻已经存下，接通后会补打分。"
        try:
            scorer = morale.make_scorer(model)
        except morale.ScorerUnavailable as exc:
            print(skipped.format(exc), file=out)
            return 0
        scorer.name = scorer_name
        with Store(args.db) as store:
            pending = store.morale_pending(scorer_name, now - morale.WINDOW)

            def record(item: Any, scored: Any) -> None:
                store.record_morale_score(item.id, scorer_name, morale.now_utc(), scored)

            try:
                run = morale.score_pending(pending, scorer, record, limit=args.limit)
            except morale.ScorerUnavailable as exc:
                print(skipped.format(exc), file=out)
                return 0
        if getattr(scorer, "metered", True):
            spent = morale.cost(model, run.input_tokens, run.output_tokens)
            money = f"，约 {spent:.3f} 美元" if spent is not None else ""
        else:
            money = "，用的是 Coding Plan 额度"
        print(
            f"待打分 {len(pending)} 篇：读成 {run.scored} 篇，拒绝 {run.refused} 篇，答案不合格 "
            f"{run.errors} 篇，请求失败 {run.failed} 篇；用了 {run.input_tokens} 个输入、"
            f"{run.output_tokens} 个输出 token{money}。",
            file=out,
        )
        if run.problems:
            print("；".join(run.problems[:3]), file=out)
        return 0
    if args.action == "pending":
        with Store(args.db) as store:
            pending = store.morale_pending(scorer_name, now - morale.WINDOW)
        print(morale.pending_json(pending, scorer_name), file=out)
        return 0
    if args.action == "import":
        if args.file is None or args.scorer is None:
            print("import 要给答案文件和 --scorer（分数记在谁名下）。", file=out)
            return 2
        answers = morale.parse_import(Path(args.file).read_text())
        with Store(args.db) as store:
            known = {item.id for item in store.morale_pending(args.scorer, now - morale.WINDOW)}
            kept = 0
            for news_id, reading in answers.items():
                if news_id not in known:
                    continue
                scored = morale.Scored("ok", reading, morale.reading_to_json(reading))
                store.record_morale_score(news_id, args.scorer, now, scored)
                kept += 1
        print(f"读入 {kept} 篇的分数（{len(answers) - kept} 篇不在待打分里，没有读入）。", file=out)
        return 0
    # test
    from . import recordtest

    if not Path(args.db).exists():
        print(f"{args.db} 还不存在。", file=out)
        return 1
    first = args.first or recordtest.FIRST_DAY
    last = args.last or recordtest.LAST_DAY
    with Store(args.db) as store:
        calls = store.morale_calls(scorer_name)
        found = recordtest.outcomes(store, list(calls))
    rows = recordtest.rows_from(
        calls, lambda c: float(c["home_index"]) - float(c["away_index"]), found, first, last
    )
    print(recordtest.morale_markdown(rows, scorer_name, first, last), file=out)
    return 0


def _news(sportsbook: Sportsbook, teams: list[str]) -> tuple[list[NewsItem] | None, list[str]]:
    """The latest reporting on the league and on each of ``teams``, and which feeds failed.

    The league's feed reaches back about two days and a team's about three
    weeks, so both are read: a quiet team's news of two days ago must not be
    pushed out by a busy night elsewhere. Previews, recaps, video and
    features are left out. None when the league's feed, asked first, cannot
    be read: the scan is still worth having without the news, and is not
    worth holding up for fifteen more requests to a feed that is down.
    """
    found: dict[str, NewsItem] = {}
    problems: list[str] = []
    for team in (None, *teams):
        try:
            items, _ = sportsbook.news(team)
        except BlockedHost:
            raise
        except HttpError as exc:
            problems.append(f"{'全联盟' if team is None else team.upper()}（{exc}）")
            if team is None:
                return None, problems
            continue
        for item in items:
            if item.kind == REPORTING:
                found.setdefault(item.id, item)
    return list(found.values()), problems


def _rotations(store: Store, season: int) -> Rotations | None:
    """The season's rotations, with those of the season before behind them.

    The earlier season is there for players yet to appear in this one: who
    they are and what part they took when they last played.
    """
    boxes = store.player_boxes(season)
    if not boxes:
        return None
    before = store.player_boxes(season - 1)
    earlier = (
        Rotations.fit(store.games(season=season - 1, completed=True), before) if before else None
    )
    return Rotations.fit(store.games(season=season, completed=True), boxes, earlier=earlier)


def _own_scan(
    args: argparse.Namespace, snap: Any, book_games: Sequence[EspnGame], **options: Any
) -> tuple[_PlayerRun, Scan]:
    """The player model's views, and every outcome priced from our own model (``ownmodel``).

    ``options`` go to the player model (:func:`_player_model`) as they are:
    the scan's player model section uses this same run.
    """
    from . import liveplayers, ownmodel
    from .scan import GameScan

    seen: dict[str, tuple[Any, datetime | None]] = {}
    for market in snap.markets:
        seen.setdefault(market.game.slug, (market.game, market.start))
    unpriced = Scan(
        snap.taken_at, [GameScan(game, start, None, None) for game, start in seen.values()]
    )
    run = _player_model(args, unpriced, snap, book_games, **options)
    owns: dict[str, Any] = {}
    for slug, (_game, view) in run.views.items():
        try:
            owns[slug] = ownmodel.from_view(view, liveplayers.points(run.context, view))
        except BlockedHost:
            raise
        except Exception as exc:  # noqa: BLE001 - one game's trouble must not stop the others
            owns[slug] = f"自建模型没算成：{type(exc).__name__}: {exc}"
    for slug, (_game, start) in seen.items():
        if slug in owns:
            continue
        if start is None or start <= snap.taken_at:
            owns[slug] = "已开赛或不知道开赛时间，自建模型不算"
        else:
            owns[slug] = f"自建模型没算成：{run.problem}" if run.problem else "球员模型没算出这场"
    return run, ownmodel.scan_own(snap, owns, args.bankroll)


def _own_section(result: Scan, snap: Any, store: Store | None, bankroll: float) -> tuple[str, int]:
    """The own model's paper rule at this scan, as a report section, and how many new bets.

    Games are recorded once (kept in the scan database under each rule) and
    not recorded again.
    """
    from . import ownmodel

    earlier: dict[str, Mapping[str, Any]] = {
        rule: store.totals_b_calls(rule) if store is not None else {}
        for rule in ownmodel.RULES.values()
    }
    calls, waiting = ownmodel.make_calls(result, snap.taken_at, earlier, bankroll=bankroll)
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, ownmodel.RULES[call.kind])
    recorded = {slug: row for rows in earlier.values() for slug, row in rows.items()}
    section = ownmodel.markdown(calls, recorded, waiting=waiting)
    return section, sum(1 for call in calls if call.bet is not None)


def _spread_form_section(
    args: argparse.Namespace, run: _PlayerRun | None, result: Scan, snap: Any, store: Store | None
) -> tuple[str, int]:
    """The new algorithm for spreads (``spreadform``), beside the registered rule, which it
    leaves as it is: a report section, and how many new bets."""
    from . import ownmodel, spreadform

    earlier = store.totals_b_calls(spreadform.RULE) if store is not None else {}
    if run is None or run.problem:
        why = run.problem if run is not None else "球员模型没有跑"
        return spreadform.markdown([], len(earlier), problem=why), 0
    try:
        margins = {
            slug: spread_form(args, run, view.game.season, snap.taken_at, store).margin(view)
            for slug, (_game, view) in run.views.items()
            if slug not in earlier and ownmodel.in_window(view.game.start, snap.taken_at)
        }
        calls, waiting = spreadform.make_calls(
            result, snap, margins, earlier, bankroll=args.bankroll
        )
    except BlockedHost:
        raise
    except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
        problem = f"{type(exc).__name__}: {exc}"
        return spreadform.markdown([], len(earlier), problem=problem), 0
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call.call, spreadform.RULE)
    text = spreadform.markdown(calls, len(earlier), waiting=waiting)
    return text, sum(1 for c in calls if c.call.bet is not None)


def spread_form(
    args: argparse.Namespace, run: _PlayerRun, season: int, now: datetime, store: Store | None
) -> Any:
    """The new algorithm for spreads at a scan (``spreadform.Margins``), fitted once a scan.

    What the ratings expected of finished games is kept in the scan database, so that a scan
    works out only those that finished since the last."""
    from . import spreadform

    if season not in run.margins:
        kept = store.own_expected(spreadform.VERSION) if store is not None else {}
        known = set(kept)
        run.margins[season] = spreadform.fitted(run.context, args.history, now, season, kept)
        if store is not None:
            fresh = {game: value for game, value in kept.items() if game not in known}
            store.record_own_expected(fresh, spreadform.VERSION)
    return run.margins[season]


def _recent_misses(run: _PlayerRun, now: datetime, store: Store | None) -> list[Any]:
    """The own model's recent misses at the scan (``recentform``), worked out once; the totals
    they are measured from are kept in the scan database."""
    from . import recentform

    if run.misses is None:
        kept = store.own_expected(recentform.VERSION) if store is not None else {}
        known = set(kept)
        run.misses = recentform.misses(run.context, now, kept)
        if store is not None:
            fresh = {game: value for game, value in kept.items() if game not in known}
            store.record_own_expected(fresh, recentform.VERSION)
    return run.misses


def _form_section(
    run: _PlayerRun | None, snap: Any, store: Store | None, bankroll: float
) -> tuple[str, int]:
    """The rule on our own total corrected for its recent misses (``recentform``), beside the
    registered one, which it leaves as it is: its part of the section, and new bets."""
    from dataclasses import replace

    from . import liveplayers, ownmodel, recentform

    earlier = store.totals_b_calls(recentform.RULE) if store is not None else {}
    before: dict[str, float] = {}
    if run is None or run.problem:
        why = run.problem if run is not None else "球员模型没有跑"
        return recentform.markdown([], earlier, before, problem=why), 0
    try:
        due = {
            slug: view
            for slug, (_game, view) in run.views.items()
            if slug not in earlier and ownmodel.in_window(view.game.start, snap.taken_at)
        }
        if not due:
            return recentform.markdown([], earlier, before), 0
        found = _recent_misses(run, snap.taken_at, store)
        owns: dict[str, Any] = {}
        for slug, view in due.items():
            own = ownmodel.from_view(view, liveplayers.points(run.context, view))
            before[slug] = own.total
            owns[slug] = recentform.corrected(own, found, view.game)
        reasons = {why for why in owns.values() if isinstance(why, str)}
        if len(reasons) and not any(isinstance(own, ownmodel.Own) for own in owns.values()):
            return recentform.markdown([], earlier, before, problem="；".join(sorted(reasons))), 0
        window = replace(snap, markets=[m for m in snap.markets if m.game.slug in due])
        priced = ownmodel.scan_own(window, owns, bankroll)
        calls, _waiting = ownmodel.make_calls(
            priced, snap.taken_at, {recentform.RULE: earlier}, bankroll=bankroll, rules=recentform.RULES
        )
    except BlockedHost:
        raise
    except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
        return recentform.markdown([], earlier, before, problem=f"{type(exc).__name__}: {exc}"), 0
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, recentform.RULE)
    return recentform.markdown(calls, earlier, before), sum(1 for c in calls if c.bet is not None)


def _team_totals_section(
    args: argparse.Namespace, run: _PlayerRun, result: Scan, snap: Any, store: Store | None, tz: Any
) -> tuple[str, int]:
    """The three models' rules on each side's points (``teamtotals``), beside the rules on
    spreads and game totals, which they leave as they are: a report section, and new bets.

    ``result`` is the own model's scan. The player model's rule records only with
    ``--players``, as its other rules do.
    """
    from . import ownmodel, recentform, teamtotals
    from .teamtotals import FORM, MODELS, OWN, PLAYERS

    now = snap.taken_at
    window = [g for g in result.games if g.start is not None and ownmodel.in_window(g.start, now)]
    earlier = {
        rule: store.totals_b_calls(rule) if store is not None else {} for rule in teamtotals.RULES
    }
    priced = {g.game.slug: g.own for g in window if g.own is not None}
    readings: dict[Any, dict[str, Any]] = {OWN: priced, PLAYERS: priced, FORM: {}}
    problems: dict[Any, str] = {}
    models = MODELS if args.players else (OWN, FORM)
    calls: list[Any] = []
    if window and run.problem:
        problems = {model: run.problem for model in models}
    elif priced:
        try:
            found = _recent_misses(run, now, store)
            why = set()
            for slug, reading in priced.items():
                view = run.views[slug][1]
                own = recentform.corrected(reading.own, found, view.game)
                if isinstance(own, str):
                    why.add(own)
                elif reading.readable:
                    margin = spread_form(args, run, view.game.season, now, store).margin(view)
                    readings[FORM][slug] = teamtotals.by_new(reading, own.total, margin)
            if why and not readings[FORM]:
                problems[FORM] = "；".join(sorted(why))
        except BlockedHost:
            raise
        except Exception as exc:  # noqa: BLE001 - the other models' records must still be made
            problems[FORM] = f"{type(exc).__name__}: {exc}"
        for model in models:
            try:
                calls += teamtotals.make_calls(
                    model, window, readings[model], snap, earlier, bankroll=args.bankroll
                )
            except Exception as exc:  # noqa: BLE001 - the rest of the scan must still come out
                problems[model] = f"{type(exc).__name__}: {exc}"
    if store is not None:
        for call in calls:
            store.record_totals_b_call(call, call.rule)
    listed = {slug for slug, _side in teamtotals.lines_of(snap.markets)}
    section = teamtotals.markdown(window, readings, calls, earlier, listed, tz, problems=problems)
    return section, sum(1 for call in calls if call.bet is not None)


def _changes(
    store: Store,
    result: Scan,
    injuries: list[Injury] | None,
    rotations: Rotations | None,
    *,
    own: bool = False,
) -> list[GameChange]:
    """What moved since the last scan on record; read before this scan is archived.

    With ``own`` the scan is priced from our own model, and is compared with
    the last scan that was too; what a listed player's absence is worth is
    then left out, the first version's numbers for it being set against a
    sportsbook (the player model's section has the model's own).
    """
    from dataclasses import replace

    from .ownmodel import PROVIDER

    earlier = {}
    for game in result.games:
        anchor = store.previous_anchor(game.game.slug, result.taken_at)
        if anchor is not None and (anchor.line.provider == PROVIDER) == own:
            earlier[game.game.slug] = anchor
    then = None
    if earlier:
        report = store.latest_injury_report(max(a.taken_at for a in earlier.values()))
        then = report[1] if report is not None else None
    changes = compare(result, earlier, then, injuries, rotations)
    if own:
        changes = [
            replace(
                change,
                statuses=tuple(replace(status, absence=None) for status in change.statuses),
            )
            for change in changes
        ]
    return changes


def _archive(
    store: Store, result: Scan, injuries: list[Injury] | None, *, first: bool = True
) -> None:
    """Keep the scan's anchors and injury list; and, unless ``first`` is off, its paper bets."""
    for game in result.games:
        if first:
            store.record_bets(
                [rec for rec in game.recommendations if rec.action == "bet"], result.taken_at
            )
            store.record_bets(game.held, result.taken_at, held=game.held_reason)
        line = game.line
        if line is None and game.own is not None and game.model is not None:
            from .ownmodel import anchor_line

            line = anchor_line(game)
        if line is not None and game.model is not None:
            store.record_anchor(
                Anchor(
                    game=game.game.slug,
                    taken_at=result.taken_at,
                    line=line,
                    mu_home=game.model.mu_home,
                    mu_away=game.model.mu_away,
                    margin_gap=game.margin_gap,
                    total_gap=game.total_gap,
                )
            )
    if injuries is not None:
        store.record_injury_report(injuries, result.taken_at)


def _ingest(
    args: argparse.Namespace,
    sportsbook: Sportsbook,
    prices: PriceSource | None,
    out: TextIO,
    sleep: Callable[[float], None],
    now: datetime,
) -> int:
    if args.season is not None:
        months = season_months(args.season)
    else:
        last_month = now.replace(day=1) - timedelta(days=1)
        months = [f"{last_month:%Y%m}", f"{now:%Y%m}"]
    seasons = sorted({_season_of(month) for month in months})
    with Store(args.db) as store:
        games, skipped = ingest_scoreboards(sportsbook, store, months, now=now, sleep=sleep)
        boxes, problems = 0, []
        if not args.no_boxes:
            missing = [espn_id for season in seasons for espn_id in store.games_without_box(season)]
            boxes, problems = ingest_summaries(sportsbook, store, missing, sleep=sleep)
        finished = sum(len(store.games(season=season, completed=True)) for season in seasons)
        print(
            f"已更新 {args.db}：读到 {games} 场比赛，补了 {boxes} 场的技术统计；"
            f"相关赛季库内共有 {finished} 场已完赛的比赛。",
            file=out,
        )
        if skipped or problems:
            print(f"有 {len(skipped) + len(problems)} 项没能读入：", file=out)
            for line in [*skipped, *problems][:20]:
                print(f"- {line}", file=out)
        _closes(store, prices, out, sleep, now)
        _payouts(store, prices, out, now)
    return 0


def _closes(
    store: Store,
    prices: PriceSource | None,
    out: TextIO,
    sleep: Callable[[float], None],
    now: datetime,
) -> None:
    """Fetch the closing prices still missing; the results are in whether or not this works.

    Several calls at once, each worker with a client of its own; a stand-in
    ``prices`` is shared between them.
    """
    own = prices is None
    prices = prices if prices is not None else PolymarketClient()
    try:
        asked, found = ingest_closes(
            prices,
            store,
            now=now,
            sleep=sleep,
            workers=CLOSE_WORKERS,
            new_client=PolymarketClient if own else None,
        )
    except BlockedHost:
        raise
    except HttpError as exc:
        print(f"收盘价这次没取全：{exc}。已取到的留在库里，下次运行会接着取。", file=out)
        return
    if asked:
        print(
            f"取了 {asked} 个已开赛盘口的收盘价（开赛前最后几分钟的买卖中间价），"
            f"其中 {found} 个有价。",
            file=out,
        )


def _payouts(store: Store, prices: PriceSource | None, out: TextIO, now: datetime) -> None:
    """Settle the paper bets on games that were never played by what Polymarket paid."""
    try:
        asked, found = ingest_payouts(
            prices if prices is not None else PolymarketClient(), store, now=now
        )
    except BlockedHost:
        raise
    except HttpError as exc:
        print(f"没有赛果的比赛，Polymarket 的结算这次没取全：{exc}。下次运行会再取。", file=out)
        return
    if asked:
        print(
            f"有 {asked} 个下过注的盘口开赛一天后还没有赛果，其中 {found} 个 Polymarket 已经结算。",
            file=out,
        )


def _season_of(month: str) -> int:
    """The season a month (``YYYYMM``) belongs to, named by the year it ends in."""
    year, number = int(month[:4]), int(month[4:])
    return year + 1 if number >= 10 else year


def _review(args: argparse.Namespace, out: TextIO) -> int:
    if not Path(args.db).exists():  # reading must not leave an empty database behind
        print(f"{args.db} 还不存在。先带 --db 运行 scan。", file=out)
        return 1
    since = None
    if args.since is not None:
        since = datetime.combine(date.fromisoformat(args.since), datetime.min.time(), timezone.utc)
    from . import livespreads
    from .livetotals import RULE, call_results, results_markdown

    with Store(args.db) as store:
        result = review(store, since=since)
        calls = store.totals_b_calls(RULE)
        totals = call_results(calls, store.games())
        spreads = store.totals_b_calls(livespreads.RULE)
        spreads_text = (
            livespreads.results_markdown(store, spreads, ZoneInfo(args.tz)) if spreads else None
        )
        from . import liveplayers, playertotals, withplayers

        players = store.totals_b_calls(liveplayers.RULE)
        players_text = (
            liveplayers.results_markdown(store, players, ZoneInfo(args.tz)) if players else None
        )
        player_totals_text = playertotals.results_markdown(store, ZoneInfo(args.tz))
        first_players_text = (
            withplayers.first_results_markdown(store, ZoneInfo(args.tz), since)
            if store.rule_bets(withplayers.FIRST_RULE)
            else None
        )
        totals_players_text = withplayers.totals_results_markdown(store, ZoneInfo(args.tz))
        spreads_players_text = withplayers.spreads_results_markdown(store, ZoneInfo(args.tz))
        from . import ownmodel

        own_text = ownmodel.results_markdown(store, ZoneInfo(args.tz))
        from . import recentform

        form_text = recentform.results_markdown(store, ZoneInfo(args.tz))
        from . import spreadform

        spread_form_text = spreadform.results_markdown(store, ZoneInfo(args.tz))
        from . import newsmargin

        news_text = newsmargin.results_markdown(store, ZoneInfo(args.tz))
        from . import teamtotals

        team_totals_text = teamtotals.results_markdown(store, ZoneInfo(args.tz))
    print(review_markdown(result, tz=ZoneInfo(args.tz)), file=out)
    if calls:
        print("\n" + results_markdown(totals, len(calls), ZoneInfo(args.tz)), file=out)
    if spreads_text is not None:
        print("\n" + spreads_text, file=out)
    if players_text is not None:
        print("\n" + players_text, file=out)
    if player_totals_text is not None:
        print("\n" + player_totals_text, file=out)
    if first_players_text is not None:
        print("\n" + first_players_text, file=out)
    if totals_players_text is not None:
        print("\n" + totals_players_text, file=out)
    if spreads_players_text is not None:
        print("\n" + spreads_players_text, file=out)
    if own_text is not None:
        print("\n" + own_text, file=out)
    if form_text is not None:
        print("\n" + form_text, file=out)
    if spread_form_text is not None:
        print("\n" + spread_form_text, file=out)
    if news_text is not None:
        print("\n" + news_text, file=out)
    if team_totals_text is not None:
        print("\n" + team_totals_text, file=out)
    return 0


def _backtest(args: argparse.Namespace, out: TextIO) -> int:
    games: list[EspnGame] = []
    boxes: dict[str, list[PlayerBox]] = {}
    if Path(args.db).exists():  # reading must not leave an empty database behind
        with Store(args.db) as store:
            games = store.games(completed=True, season_types=KEPT_SEASON_TYPES)
            boxes = store.player_boxes()
    if not games:
        print(f"{args.db} 里还没有比赛结果，先运行 ingest。", file=out)
        return 1
    result = run_backtest(games, season=args.season, warmup=args.warmup, boxes=boxes)
    print(backtest_markdown(result), file=out)
    return 0
