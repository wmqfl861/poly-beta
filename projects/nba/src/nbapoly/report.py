"""Render recommendations as text."""

from __future__ import annotations

from datetime import date, datetime, timezone, tzinfo
from typing import Collection, Iterable, Mapping, Sequence

from .availability import standing
from .backtest import Accuracy, Backtest, Record, Slope
from .changes import MOVED, GameChange, StatusChange
from .espn import Injury
from .ingest import CLOSE_FROM, CLOSE_UNTIL
from .news import MAX_AGE, Headline
from .players import MARGIN_PER_QUALITY, TOTAL_PER_SCORING, Absence
from .polymarket import Market
from .recommend import MIN_ORDER_SHARES, Recommendation, format_price
from .review import BIG_GAP, PRICED_SPREAD, Band, Entry, Review, SettledBet
from .scan import PENDING_MARGIN, PENDING_TOTAL, GameScan, Scan, game_day, swing_text
from .snapshot import Snapshot
from .store import PlayerUsage
from .teams import BY_CODE, matchup

_HEADER = (
    "| 比赛 | 盘口 | 结论 | 模型概率 | 市场概率 | 最终概率 | 成交均价 | 每份成本 | 优势 "
    "| 份数 | 金额 | 最高买入价 | 挂单限价 | 说明 |"
)


def _pct(value: float | None) -> str:
    return "" if value is None else f"{value * 100:.1f}%"


def _price(value: float | None, digits: int = 2) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _size(shares: float) -> str:
    """A share count; small ones keep a decimal so that dust does not read as 0."""
    return f"{shares:.0f}" if shares >= 10 else f"{shares:.1f}"


def _quoted(value: float | None, tick: float) -> str:
    """A price on the order book's grid, or blank."""
    return "" if value is None else format_price(value, tick)


def to_markdown(recommendations: Iterable[Recommendation]) -> str:
    """Markdown table of recommendations: bets first, largest edge on top."""
    recs = sorted(
        recommendations,
        key=lambda r: (r.action != "bet", -(r.edge or 0.0), r.quote.game, r.quote.label),
    )
    lines = [_HEADER, "|" + " --- |" * _HEADER.count("|", 1)]
    for rec in recs:
        bet = rec.action == "bet"
        edge = rec.edge
        cells = [
            rec.quote.game,
            rec.quote.label,
            "下注" if bet else "不下注",
            _pct(rec.model_prob),
            _pct(rec.market_prob),
            _pct(rec.final_prob),
            _price(rec.avg_price, 3) if bet else "",
            _price(rec.cost_per_share, 4) if bet else "",
            f"{edge * 100:+.1f} 点" if bet and edge is not None else "",
            f"{rec.shares:.0f}" if bet else "",
            f"${rec.stake:.2f}" if bet else "",
            _quoted(rec.taker_limit, rec.quote.tick),
            _quoted(rec.maker_limit, rec.quote.tick),
            "；".join(rec.reasons),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


#: A line quoted wider than this is passed over as main line if a tighter one exists.
MAIN_LINE_MAX_SPREAD = 0.04

_LINES_HEADER = (
    "| 开赛时间 | 比赛 | 盘口 | 买一 | 卖一 | 卖一份数 | 对面盘口 | 买一 | 卖一 | 卖一份数 |"
)


def main_lines(snapshot: Snapshot) -> list[Market]:
    """The most balanced line of each game, market type and team.

    Polymarket lists dozens of lines for one game. The main line is the one
    whose first outcome trades closest to 0.50, counting only lines quoted
    within ``MAIN_LINE_MAX_SPREAD`` when there are any; a market without a
    two-sided book is chosen only when its group has nothing better.
    """

    def rank(market: Market) -> tuple[bool, float]:
        book = snapshot.books.get(market.outcomes[0].token_id)
        if book is None or book.mid is None or book.spread is None:
            return (True, float("inf"))
        return (book.spread > MAIN_LINE_MAX_SPREAD + 1e-9, abs(book.mid - 0.5))

    best: dict[tuple, Market] = {}
    for market in snapshot.markets:
        team = market.outcomes[0].team if market.kind == "team_total" else None
        group = (market.game.slug, market.kind, team)
        if group not in best or rank(market) < rank(best[group]):
            best[group] = market
    chosen = {id(market) for market in best.values()}
    return [market for market in snapshot.markets if id(market) in chosen]


def lines_markdown(
    snapshot: Snapshot, *, tz: tzinfo = timezone.utc, every_line: bool = False
) -> str:
    """Markdown table of current lines: one row per market, both sides' best prices."""
    markets = snapshot.markets if every_line else main_lines(snapshot)
    lines = [_LINES_HEADER, "|" + " --- |" * _LINES_HEADER.count("|", 1)]
    for market in markets:
        cells = [
            market.start.astimezone(tz).strftime("%m-%d %H:%M") if market.start else "",
            market.game.slug,
        ]
        for outcome in market.outcomes:
            book = snapshot.books.get(outcome.token_id)
            ask_size = book.asks[0].size if book is not None and book.asks else None
            cells += [
                outcome.label,
                _quoted(book.best_bid if book is not None else None, market.tick),
                _quoted(book.best_ask if book is not None else None, market.tick),
                "" if ask_size is None else f"{ask_size:.0f}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _row(cells: Iterable[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [_row(header), "|" + " --- |" * len(header), *(_row(row) for row in rows)]


def _zh(code: str) -> str:
    return BY_CODE[code].zh if code in BY_CODE else code.upper()


def _sportsbook(line, away: str, home: str) -> str:
    """The anchor line in words: the favourite with its handicap, and the total."""
    if line.home_spread <= 0:
        favourite = f"{_zh(home)} {line.home_spread:+g}"
    else:
        favourite = f"{_zh(away)} {-line.home_spread:+g}"
    return f"{favourite}，总分 {line.total:g}"


def _gap(game: GameScan) -> str:
    """Where Polymarket's own central lines sit relative to the sportsbook's."""
    if game.margin_gap is None or game.total_gap is None:
        return "主盘报价不足"
    if abs(game.margin_gap) < 0.05:
        margin = "让分一致"
    else:
        side = game.game.home if game.margin_gap > 0 else game.game.away
        margin = f"更看好{_zh(side)} {abs(game.margin_gap):.1f} 分"
    if abs(game.total_gap) < 0.05:
        total = "总分一致"
    else:
        total = f"总分{'高' if game.total_gap > 0 else '低'} {abs(game.total_gap):.1f} 分"
    return f"{'⚠ ' if game.disputed else ''}{margin}，{total}"


#: Rotation players only: fewer minutes than this and an absence barely moves a line.
INJURY_MIN_MINUTES = 15.0

#: Marks a value that rests on the part a player took before he joined his
#: team, or in an earlier season: he has yet to play for it in this one.
CARRIED_MARK = " †"
_CARRIED_NOTE = (
    f"带{CARRIED_MARK.strip()}的球员本赛季还没有为现在的球队出过场（刚转会，或者一直在养伤），"
    "影响是按他上一次出场时的上场时间和得分估的，球队现在怎么用他还不知道，只能当参考。"
)

#: How a player stands for the game, in words (``availability.py``).
_STANDING = {
    "out": "缺阵", "doubtful": "大概率缺阵", "questionable": "出战成疑",
    "probable": "大概率出战", "available": "可以出战", "open": "待定",
}  # fmt: skip
_BODY = {
    "knee": "膝", "ankle": "脚踝", "hamstring": "腿筋", "foot": "脚", "shoulder": "肩",
    "calf": "小腿", "illness": "生病", "toe": "脚趾", "back": "背", "achilles": "跟腱",
    "hand": "手", "leg": "腿", "oblique": "腹斜肌", "heel": "脚跟", "thumb": "拇指",
    "groin": "腹股沟", "abdomen": "腹部", "hip": "髋", "wrist": "手腕", "finger": "手指",
    "elbow": "肘", "neck": "颈", "quadriceps": "股四头肌", "quad": "股四头肌", "thigh": "大腿",
    "head": "头", "concussion": "脑震荡", "eye": "眼", "nose": "鼻", "rib": "肋骨", "ribs": "肋骨",
    "shin": "胫骨", "arm": "手臂", "rest": "轮休", "personal": "个人原因",
    "suspension": "停赛", "coach's decision": "教练决定", "not injury related": "非伤病原因",
}  # fmt: skip
_DETAIL = {
    "sprain": "扭伤", "strain": "拉伤", "surgery": "手术", "soreness": "酸痛",
    "fracture": "骨折", "bruise": "挫伤", "inflammation": "发炎", "tendinitis": "肌腱炎",
    "spasms": "痉挛", "contusion": "挫伤", "tear": "撕裂", "management": "伤病管理",
}  # fmt: skip


def _injury_status(injury: Injury, day: date | None = None) -> str:
    """How the player stands for the game on ``day``, in words."""
    if injury.out_for_season:
        return "赛季报销"
    said = standing(injury, day)
    if said == "out" and injury.status.strip().lower() == "suspension":
        return "停赛"
    return _STANDING[said]


def _injury_what(injury: Injury) -> str:
    parts = []
    if injury.body_part:
        parts.append(_BODY.get(injury.body_part.lower(), injury.body_part))
    if injury.detail and injury.detail.lower() != "not specified":
        parts.append(_DETAIL.get(injury.detail.lower(), injury.detail))
    return "，".join(parts)


def _ago(moment: datetime | None, now: datetime) -> str:
    """How long ago, in words; the last day in bold because that is what lines may not know yet."""
    if moment is None:
        return ""
    hours = (now - moment).total_seconds() / 3600.0
    if hours < 1:
        return "**不到 1 小时前**"
    if hours < 24:
        return f"**{hours:.0f} 小时前**"
    return f"{hours / 24:.0f} 天前"


def _injury_rows(
    scan: Scan,
    injuries: Iterable[Injury],
    usage: Mapping[str, PlayerUsage] | None,
) -> list[list[str]]:
    by_team: dict[str, list[Injury]] = {}
    for injury in injuries:
        by_team.setdefault(injury.team, []).append(injury)

    def minutes(injury: Injury) -> float:
        played = usage.get(injury.athlete_id) if usage is not None else None
        return played.minutes if played is not None else 0.0

    rows = []
    for g in scan.games:
        worth = {(a.injury.team, a.injury.athlete_id): a for a in g.absences}
        day = game_day(g.game)
        for team in (g.game.away, g.game.home):
            for injury in sorted(by_team.get(team, []), key=lambda i: (-minutes(i), i.name)):
                played = usage.get(injury.athlete_id) if usage is not None else None
                absence = worth.get((team, injury.athlete_id))
                if usage is not None and not _worth_a_row(played, absence):
                    continue
                if played is not None:
                    averages = f"{played.minutes:.0f} 分钟 / {played.points:.1f} 分"
                else:
                    averages = "还没出场" if usage is not None else ""
                rows.append(
                    [
                        matchup(g.game.away, g.game.home),
                        _zh(team),
                        injury.name,
                        _injury_status(injury, day),
                        _injury_what(injury),
                        averages,
                        _swing(absence),
                        injury.return_date[5:] if injury.return_date else "",
                        _ago(injury.updated, scan.taken_at),
                    ]
                )
    return rows


def _worth_a_row(played: PlayerUsage | None, absence: Absence | None) -> bool:
    """Whether a listed player belongs in the table, given the season's averages."""
    if played is not None:
        return played.minutes >= INJURY_MIN_MINUTES
    # He has not played this season. While he is simply out that is no news: his team
    # has done without him all along. Once the list says anything else, the part he
    # last took is the guide to whether he matters.
    return (
        absence is not None
        and absence.carried
        and absence.standing != "out"
        and absence.form is not None
        and (absence.form.role or 0.0) >= INJURY_MIN_MINUTES
    )


def _swing(absence: Absence | None) -> str:
    """What his sitting out does to the game, marked when it rests on a part he took elsewhere."""
    if absence is None:
        return ""
    text = swing_text(absence)
    return text + CARRIED_MARK if text and absence.carried else text


def _pending_rows(scan: Scan) -> list[list[str]]:
    return [
        [
            matchup(g.game.away, g.game.home),
            absence.injury.name,
            _zh(absence.injury.team),
            _injury_status(absence.injury, game_day(g.game)),
            _swing(absence),
            _ago(absence.injury.updated, scan.taken_at),
            (absence.injury.comment or "").replace("|", "/"),
        ]
        for g in scan.games
        for absence in g.pending
    ]


def _listed(injury: Injury | None, day: date | None) -> str:
    return "不在名单上" if injury is None else _injury_status(injury, day)


def _status_change(change: StatusChange) -> str:
    worth = _swing(change.absence)
    return (
        f"{change.name}（{_zh(change.team)}）："
        f"{_listed(change.before, change.day)} → {_listed(change.after, change.day)}"
        + (f"，他不打的影响：{worth}" if worth else "")
    )


def _line_change(change: GameChange) -> str:
    if not change.line_changed:
        return "没变"
    away, home = change.game.away, change.game.home
    return (
        f"{_sportsbook(change.line_before, away, home)} → "
        f"{_sportsbook(change.line_after, away, home)}"
    )


def _points_moved(change: GameChange, margin: float | None, total: float | None) -> str:
    """A move of the expected margin and total, in words."""
    if margin is None or total is None:
        return "主盘报价不足"
    parts = []
    if abs(margin) >= MOVED:
        side = change.game.home if margin > 0 else change.game.away
        parts.append(f"让分朝{_zh(side)}移动 {abs(margin):.1f} 分")
    if abs(total) >= MOVED:
        parts.append(f"总分{'升' if total > 0 else '降'} {abs(total):.1f} 分")
    return "，".join(parts) or "没变"


def _changes_section(changes: list[GameChange], tz: tzinfo, *, own: bool = False) -> list[str]:
    out = ["", "## 上次扫描以来的变化", ""]
    if not changes:
        return out + ["库里还没有这些比赛更早的扫描，下次扫描起会列出变化。"]
    since = max(change.since for change in changes)
    loud = [change for change in changes if not change.quiet]
    if not loud:
        return out + [
            f"和上一次扫描（{since.astimezone(tz):%m-%d %H:%M}）相比，盘口和伤病名单都没有变化。"
        ]
    if own:
        out += _table(
            ["比赛", "对比的扫描", "公平值", "Polymarket 主盘", "伤病名单"],
            [
                [
                    matchup(change.game.away, change.game.home),
                    f"{change.since.astimezone(tz):%m-%d %H:%M}",
                    _points_moved(change, change.book_margin, change.book_total),
                    _points_moved(change, change.market_margin, change.market_total),
                    "；".join(_status_change(status) for status in change.statuses) or "没变",
                ]
                for change in loud
            ],
        )
        return out + [
            "",
            "“公平值”是自建模型往 Polymarket 主盘收缩后的净胜分和总分（见“各场比赛的基准”），"
            "它动了多半是 Polymarket 的主盘动了，或者球员模型看到了新的伤病名单。"
            "名单变了而两边都没动，就是值得马上核实的地方。",
        ]
    out += _table(
        ["比赛", "对比的扫描", "博彩公司盘口线", "博彩公司的预期", "Polymarket 主盘", "伤病名单"],
        [
            [
                matchup(change.game.away, change.game.home),
                f"{change.since.astimezone(tz):%m-%d %H:%M}",
                _line_change(change),
                _points_moved(change, change.book_margin, change.book_total),
                _points_moved(change, change.market_margin, change.market_total),
                "；".join(_status_change(status) for status in change.statuses) or "没变",
            ]
            for change in loud
        ],
    )
    out += [
        "",
        "“博彩公司的预期”是把盘口线和它的赔率合起来折算成的分数，和 Polymarket 一栏可以直接比。"
        "一边动了而另一边没动，或者名单变了而两边都没动，就是值得马上核实的地方。"
        "名单不说一个待定球员原本有多大可能上场，所以盘口该动多少没法精确算，"
        "只知道不会超过他不打的全部影响。",
    ]
    if any(change.line_changed and not change.lines_moved for change in loud):
        out.append(
            "盘口线变了而预期没变，是博彩公司挪线的同时把赔率调向了另一边，它对比赛的看法其实没动。"
        )
    return out


#: What a headline is about, in words (``news.py``).
_TOPIC = {"availability": "伤病/复出", "discipline": "停赛", "move": "交易/签约", "coach": "换帅"}
NEW_MARK = "（新）"


def _news_section(
    scan: Scan,
    news: list[Headline],
    usage: Mapping[str, PlayerUsage] | None,
    scanned_before: Collection[str],
    unseen: Collection[str] | None,
) -> list[str]:
    """The headlines about each game.

    A headline is marked new when no earlier scan saw it in these words
    (``unseen`` holds its id) and the game has been scanned before
    (``scanned_before`` holds its slug): at a game's first scan every headline
    is new and the mark would say nothing.
    """
    hours = MAX_AGE.total_seconds() / 3600.0
    out = ["", "## 相关新闻", ""]
    if not news:
        return out + [
            f"过去 {hours:.0f} 小时，ESPN 的要闻里没有和这些比赛有关的伤病、停赛、交易签约或换帅消息。"
        ]

    def players(headline: Headline) -> str:
        named = []
        for athlete_id, name in headline.players:
            played = usage.get(athlete_id) if usage is not None else None
            if played is not None:
                name += f"（{played.minutes:.0f} 分钟 / {played.points:.1f} 分）"
            named.append(name)
        return "、".join(named)

    rows = []
    marked = 0
    for headline in news:
        item = headline.item
        new = unseen is not None and item.id in unseen and headline.game.slug in scanned_before
        marked += new
        title = item.headline.replace("|", "/")
        rows.append(
            [
                matchup(headline.game.away, headline.game.home),
                _ago(item.published, scan.taken_at) + (NEW_MARK if new else ""),
                _TOPIC[headline.topic],
                f"[{title}]({item.link})" if item.link else title,
                players(headline),
            ]
        )
    out += _table(["比赛", "发布", "类别", "标题", "涉及的球员"], rows)
    if marked:
        since_last = f"标{NEW_MARK}的是上一次扫描之后才出现的，或者标题改过的。"
    elif unseen is not None and all(headline.game.slug in scanned_before for headline in news):
        since_last = "这些标题上一次扫描时都已经有了。"
    else:
        since_last = ""
    out += [
        "",
        f"只列 ESPN 过去 {hours:.0f} 小时的要闻里和伤病复出、停赛、交易签约、换帅有关的标题，"
        "类别是按标题里的关键词归的，偶尔会归错。"
        "新闻不改动概率，它用来解释盘口为什么动，以及下单前核对有没有伤病名单还没反映的消息。"
        + since_last
        + ("球员后面是本赛季场均上场时间和得分。" if usage is not None else ""),
    ]
    return out


#: The heading of the scan report's first section: the first version's paper bets.
PAPER_HEADING = "## 第一版模拟盘（只记录，不建议下注）"
#: Ends the report's summary line, after every paper rule's count.
PAPER_NOTE = "全部只记录，不是下注建议。"
#: The first version's rule, as the report states it.
FIRST_VERSION_RULE = (
    "规则（第一版）：每个结果按博彩公司盘口和 Polymarket 自己的主盘两个基准里更不利的那个算公平概率，"
    "再和市场价各取一半；比按卖价买入的每份成本（含手续费）还高 3 个百分点以上才记。"
    "金额是四分之一凯利，每笔最多本金的 2%，每场最多 4%。有关键球员出战未定、或读不出 Polymarket 主盘时不记。"
)


#: What the first version's section says once it records nothing (``scan --no-first``).
FIRST_VERSION_OFF = (
    "**第一版已停用，不再记模拟盘。** 它按 DraftKings 的盘口定价；2026-12-08 Ak 决定不用 DraftKings、"
    "改用自建模型，第一版从这天起停记，之前的记录都保留。下面“最便宜的几个结果”和“各场比赛的基准”"
    "仍是它算的价格，只作参考，自建模型的定价做好后替换。"
)
#: The same, once the scan is priced from our own model (``scan --own``).
FIRST_VERSION_OFF_OWN = (
    "**第一版已停用，不再记模拟盘。** 它按 DraftKings 的盘口定价；2026-12-08 Ak 决定不用 DraftKings、"
    "改用自建模型，第一版从这天起停记，之前的记录都保留。这份报告里的价格都按自建模型算，"
    "不用 DraftKings（见“各场比赛的基准”）。"
)
#: How the own model's fair value is made, for the report.
OWN_BASIS = (
    "自建模型的主队净胜分和总分来自球员模型（球员评分、今晚谁能打、各打多久，只对赛果拟合），"
    "不用 DraftKings。它单独比 Polymarket 的主盘差，所以公平值 = Polymarket 主盘 + "
    "{margin:.0%}（让分）或 {total:.0%}（总分）×（自建模型 − Polymarket）：开发期的赛果平均偏向"
    "自建模型那边大约这么多，但没有证明是真的（docs/results/own-model.md）。每个结果的公平概率都按"
    "公平值算；读不出 Polymarket 主盘时只按自建模型算，不记模拟下注。"
)


def add_paper_section(text: str, section: str, name: str, count: int) -> str:
    """The scan report with another paper rule's section and its count.

    The section goes after the paper sections already there, before the
    first section of another kind; the summary line (the third, which the
    scheduled runs print) gets ``count`` under ``name``.
    """
    lines = text.split("\n")
    tail = "。" + PAPER_NOTE
    for index, line in enumerate(lines):
        if line.startswith("检查了") and line.endswith(tail):
            lines[index] = f"{line[: -len(tail)]}；{name} {count} 笔{tail}"
            break
    text = "\n".join(lines)
    start = text.find(PAPER_HEADING)
    if start < 0:
        return text.rstrip("\n") + "\n\n" + section + "\n"
    at = start
    while True:
        at = text.find("\n## ", at + 1)
        if at < 0:
            return text.rstrip("\n") + "\n\n" + section + "\n"
        heading = text[at + 1 : text.find("\n", at + 1)]
        if "模拟盘" not in heading:
            return text[:at] + "\n\n" + section + "\n" + text[at:]


def _first_bets(
    bets: Sequence[Recommendation], game_name: Mapping[str, str], news: bool
) -> list[str]:
    """The first version's paper bets of a scan as a table, or that there are none."""
    if not bets:
        return ["这次没有新的模拟下注。"]
    out = _table(
        [
            "比赛",
            "模拟买入",
            "公平概率",
            "市场概率",
            "最终概率",
            "每份成本",
            "优势",
            "份数",
            "模拟金额",
            "最高买入价",
        ],
        [
            [
                game_name[rec.quote.game],
                rec.quote.label,
                _pct(rec.model_prob),
                _pct(rec.market_prob),
                _pct(rec.final_prob),
                _price(rec.cost_per_share, 4),
                f"{(rec.edge or 0.0) * 100:+.1f} 点",
                f"{rec.shares:.0f}",
                f"${rec.stake:.2f}",
                _quoted(rec.taker_limit, rec.quote.tick),
            ]
            for rec in bets
        ],
    )
    return out + [
        "",
        "价格突然变便宜，常常是有人先知道了什么：看这些模拟下注时，先查这场比赛有没有刚出的伤病或阵容消息"
        + ("（见下面的“相关新闻”）" if news else "")
        + "。",
    ]


def _verdict(rec: Recommendation, own: bool) -> str:
    if own:
        return "够门槛" if rec.action == "bet" else "不够：" + "；".join(rec.reasons)
    return "模拟买入" if rec.action == "bet" else "不买：" + "；".join(rec.reasons)


def _margin_total(margin: float | None, total: float | None) -> str:
    if margin is None or total is None:
        return "主盘报价不足"
    return f"主队净胜分 {margin:+.1f}，总分 {total:.1f}"


def _own_basis(scan: Scan, game_name: Mapping[str, str], tz: tzinfo) -> list[str]:
    """The games as our own model prices them (``ownmodel``), for the report."""
    from .ownmodel import W_MARGIN, W_TOTAL

    rows = []
    for g in scan.games:
        when = g.start.astimezone(tz).strftime("%m-%d %H:%M") if g.start else ""
        codes = f"{g.game.away.upper()} @ {g.game.home.upper()}"
        priced = g.own
        if priced is None or g.model is None:
            rows.append([when, game_name[g.game.slug], codes, g.note or "", "", "", ""])
            continue
        fair = (
            _margin_total(priced.fair_margin, priced.fair_total)
            if priced.readable
            else "只按自建模型"
        )
        rows.append(
            [
                when,
                game_name[g.game.slug],
                codes,
                _margin_total(priced.own.margin, priced.own.total),
                _margin_total(priced.polymarket_margin, priced.polymarket_total),
                fair,
                str(len(g.recommendations)),
            ]
        )
    out = _table(
        ["开赛时间", "比赛", "代码", "自建模型", "Polymarket 主盘", "公平值", "检查的结果数"], rows
    )
    return out + ["", OWN_BASIS.format(margin=W_MARGIN, total=W_TOTAL)]


def scan_markdown(
    scan: Scan,
    *,
    tz: tzinfo = timezone.utc,
    closest: int = 5,
    injuries: Iterable[Injury] | None = None,
    usage: Mapping[str, PlayerUsage] | None = None,
    changes: list[GameChange] | None = None,
    news: list[Headline] | None = None,
    unseen_news: Collection[str] | None = None,
    first: bool = True,
    own: bool = False,
) -> str:
    """The result of a scan as a Markdown report.

    With ``injuries``, the injured players of the teams involved are listed;
    with ``usage`` as well, only those who have played real minutes this season.
    With ``changes``, what moved since the scan they were worked out against.
    With ``news``, the recent headlines about each game (``news.headlines``);
    with ``unseen_news`` as well, the ids of the articles no earlier scan saw
    or saw under another headline (``Store.record_news``), those are marked new
    in the games ``changes`` has an earlier scan of. With ``first`` off, the
    first version records nothing (``scan --no-first``) and its section says so.
    With ``own`` the scan is priced from our own model (``scan --own``,
    ``ownmodel.py``): the sections on prices say so, and no sportsbook is named.
    """
    game_name = {g.game.slug: matchup(g.game.away, g.game.home) for g in scan.games}
    explained = False

    def explain(section: list[str]) -> list[str]:
        """The note on marked values, the first time a section shows one."""
        nonlocal explained
        if explained or not any(CARRIED_MARK in line for line in section):
            return []
        explained = True
        return [_CARRIED_NOTE]

    priced = [g for g in scan.games if g.model is not None]
    outcomes = sum(len(g.recommendations) for g in priced)
    bets = sorted(scan.bets, key=lambda rec: -(rec.edge or 0.0))
    counted = f"第一版 {len(bets)} 笔" if first else "第一版已停"
    out = [
        f"# NBA 盘口扫描（{scan.taken_at.astimezone(tz):%Y-%m-%d %H:%M} {tz.tzname(scan.taken_at)}）",
        "",
        f"检查了 {len(priced)} 场比赛的 {outcomes} 个可买结果。模拟盘这次记了：{counted}。{PAPER_NOTE}",
        "",
        PAPER_HEADING,
        "",
    ]
    if not first:
        out.append(FIRST_VERSION_OFF_OWN if own else FIRST_VERSION_OFF)
    else:
        out += [
            "**这是模拟盘，不是下注建议。** 每一笔按订单簿上的卖价记成交，开赛后记输赢，成绩见每周复盘。",
            "",
        ]
        out += _first_bets(bets, game_name, news is not None)
        out += ["", FIRST_VERSION_RULE]

    waiting = _pending_rows(scan)
    if waiting:
        table = _table(
            ["比赛", "球员", "球队", "状态", "他不打的影响", "最后更新", "ESPN 的说明"], waiting
        )
        out += ["", "## 等消息的比赛", "", *table]
        out += [
            "",
            f"这些球员打不打，足以让让分移动 {PENDING_MARGIN:g} 分以上或总分移动 "
            f"{PENDING_TOTAL:g} 分以上。名单确定之前，这些比赛第一版不记模拟下注。",
        ]
        out += explain(table)

    nearest = scan.closest(closest)
    if nearest:
        out += ["", f"## 卖价相对公平值最便宜的 {len(nearest)} 个结果", ""]
        out += _table(
            [
                "比赛",
                "盘口",
                "公平概率",
                "买一 / 卖一",
                "卖一份数",
                "买最小一单的每份成本",
                "差距",
                "结论",
            ],
            [
                [
                    game_name[rec.quote.game],
                    rec.quote.label,
                    _pct(rec.model_prob),
                    f"{_quoted(rec.quote.book.best_bid, rec.quote.tick)} / "
                    f"{_quoted(rec.quote.book.best_ask, rec.quote.tick)}",
                    _size(rec.quote.book.asks[0].size),
                    _price(rec.entry_cost(), 4),
                    f"{rec.raw_edge * 100:+.1f} 点",
                    _verdict(rec, own),
                ]
                for rec in nearest
            ],
        )
        if own:
            out += [
                "",
                f"差距是公平概率（按自建模型的公平值算）减去买最小一单（{MIN_ORDER_SHARES:.0f} 份）"
                "含手续费的每份成本。“够门槛”是扣掉手续费后优势有 1 个百分点；自建模型模拟盘每场只在"
                "第一次读得出主盘时记一次，只记让分和总分主盘附近的线，见上面它的一节。",
            ]
        else:
            out += [
                "",
                f"差距是公平概率减去买最小一单（{MIN_ORDER_SHARES:.0f} 份）含手续费的每份成本。"
                "公平概率和市场价折中之后，差距仍达到门槛，第一版才记一笔模拟下注。",
            ]

    out += ["", "## 各场比赛的基准", ""]
    if own:
        out += _own_basis(scan, game_name, tz)
    rows = []
    for g in scan.games if not own else ():
        when = g.start.astimezone(tz).strftime("%m-%d %H:%M") if g.start else ""
        codes = f"{g.game.away.upper()} @ {g.game.home.upper()}"
        if g.model is None or g.line is None:
            rows.append([when, game_name[g.game.slug], codes, g.note or "", "", "", ""])
            continue
        expected = (
            f"{_zh(g.game.away)} {g.model.mu_away:.1f}，{_zh(g.game.home)} {g.model.mu_home:.1f}"
        )
        rows.append(
            [
                when,
                game_name[g.game.slug],
                codes,
                f"{g.line.provider}：{_sportsbook(g.line, g.game.away, g.game.home)}",
                _gap(g),
                expected,
                str(len(g.recommendations)),
            ]
        )
    if not own:
        out += _table(
            [
                "开赛时间",
                "比赛",
                "代码",
                "博彩公司盘口",
                "Polymarket 主盘相对它",
                "推算的常规时间预期得分",
                "检查的结果数",
            ],
            rows,
        )
        out += [
            "",
            "每个结果按两个基准里对它更不利的那个定价：博彩公司的盘口，和 Polymarket 自己成交最活跃的几条盘口。",
        ]
    if not own and any(g.disputed for g in scan.games):
        out.append(
            "标 ⚠ 的比赛两个基准差得比平时多，多半是出了新消息而其中一边还没跟上，先核实消息。"
        )

    if changes is not None:
        section = _changes_section(changes, tz, own=own)
        out += section + explain(section)

    if news is not None:
        scanned_before = {change.game.slug for change in changes or []}
        out += _news_section(scan, news, usage, scanned_before, unseen_news)

    if injuries is not None:
        rows = _injury_rows(scan, injuries, usage)
        out += ["", "## 伤病名单", ""]
        header = [
            "比赛",
            "球队",
            "球员",
            "状态",
            "伤情",
            "本赛季场均",
            "他不打的影响",
            "预计复出",
            "最后更新",
        ]
        if own:  # what an absence is worth comes from the player model's section
            worth = header.index("他不打的影响")
            header = header[:worth] + header[worth + 1 :]
            rows = [row[:worth] + row[worth + 1 :] for row in rows]
        if rows:
            table = _table(header, rows)
            out += table
            scope = (
                f"只列本赛季场均上场 {INJURY_MIN_MINUTES:.0f} 分钟以上的球员。"
                if usage is not None
                else ""
            )
            out += [
                "",
                f"{scope}一天内更新的记录加粗。"
                "状态针对的是这一场比赛：ESPN 的伤情说明里提到这场比赛时按它的说法"
                "（出战成疑、大概率出战等），否则按名单上的状态，“待定”表示赛前才决定而还没有说法。",
            ]
            if own:
                out.append(
                    "自建模型按官方伤病报告算每名球员今晚的上场概率（不是按这张 ESPN 名单）；"
                    "谁缺阵值多少分，见“球员模型”一节。"
                )
                out += explain(table)
            elif any(g.absences for g in scan.games):
                out.append(
                    "“他不打的影响”是他缺阵时球队让分少多少分、全场总分变多少分，"
                    "按他的得分和上场时间估算，对防守和组织型球员偏低。"
                    "它不直接改动概率：盘口里已经有这些消息，这里是用来判断新消息值多少分。"
                )
                out += explain(table)
            else:
                out.append("伤病只供参考，不直接改动概率。")
        else:
            out.append("这些球队目前没有需要留意的伤病。")
    return "\n".join(out)


def _season(year: int) -> str:
    """ESPN's season year as people write it: 2027 is 2026-27."""
    return f"{year - 1}-{year % 100:02d}"


def _accuracy_cells(accuracy: Accuracy) -> list[str]:
    return [
        str(accuracy.games),
        f"{accuracy.margin_rmse:.2f}",
        f"{accuracy.margin_mae:.2f}",
        f"{accuracy.total_rmse:.2f}",
        f"{accuracy.total_mae:.2f}",
    ]


def _slope(slope: Slope | None) -> str:
    return "" if slope is None else f"{slope.value:+.2f} ± {slope.error:.2f}"


def _record(record: Record | None) -> str:
    if record is None or record.rate is None:
        return ""
    pushes = f" {record.pushes} 走盘" if record.pushes else ""
    return f"{record.wins} 胜 {record.losses} 负{pushes}（{record.rate:.1%}）"


def backtest_markdown(result: Backtest) -> str:
    """A backtest as a Markdown report."""
    accuracy_header = ["场次", "分差误差", "分差平均偏离", "总分误差", "总分平均偏离"]
    out = [
        "# 球队基线模型回测",
        "",
        "每场比赛只用它之前的比赛来预测。误差是均方根误差，单位是分。",
        "",
        "## 模型自身的准确度",
        "",
    ]
    out += _table(
        ["赛季", *accuracy_header],
        [[_season(year), *_accuracy_cells(acc)] for year, acc in result.by_season.items()],
    )
    if result.model is None or result.closing is None or result.season is None:
        out += ["", "库里没有带博彩公司盘口的比赛，无法和盘口比较。"]
        return "\n".join(out)

    out += [
        "",
        f"## 和博彩公司盘口比（{_season(result.season)} 赛季，去掉开头 {result.warmup} 场）",
        "",
    ]
    rows = [["球队模型", *_accuracy_cells(result.model)]]
    if result.opening is not None:
        rows.append(["开盘线", *_accuracy_cells(result.opening)])
    rows.append(["收盘线", *_accuracy_cells(result.closing)])
    out += _table(["预测来源", *accuracy_header], rows)

    out += ["", "## 模型和盘口不一致时谁更准", ""]
    rows = [
        [
            "模型与收盘线的分歧，被赛果证实的比例",
            _slope(result.margin_vs_closing),
            _slope(result.total_vs_closing),
        ]
    ]
    if result.opening is not None:
        rows += [
            [
                "模型与开盘线的分歧，被赛果证实的比例",
                _slope(result.margin_vs_opening),
                _slope(result.total_vs_opening),
            ],
            [
                "开盘到收盘，盘口朝模型移动的比例",
                _slope(result.margin_move),
                _slope(result.total_move),
            ],
            [
                "按模型方向买开盘线的战绩",
                _record(result.spread_record),
                _record(result.total_record),
            ],
        ]
    out += _table(["", "让分", "大小分"], rows)
    out += [
        "",
        "比例为 0 表示盘口已经包含了模型知道的全部信息，为 1 表示两者不一致时模型每次都对；"
        "± 后面是一个标准误差，比例要明显大于它才算数。",
    ]
    if result.players is not None:
        out += _players_section(result)
    return "\n".join(out)


def _before_after(pair: tuple[float, float]) -> str:
    return f"{pair[0]:.2f} → {pair[1]:.2f}"


def _players_section(result: Backtest) -> list[str]:
    check = result.players
    assert check is not None and result.model is not None and result.closing is not None
    accuracy_header = ["场次", "分差误差", "分差平均偏离", "总分误差", "总分平均偏离"]
    out = [
        "",
        f"## 把当晚的阵容算进去（{check.games} 场）",
        "",
        "每名球员按他的得分和上场时间估一个分值，谁能上场直接取自当场比赛的技术统计，"
        "等于事先完全知道阵容。这是收盘线掌握的信息，不是开盘时就有的信息。",
        "",
    ]
    out += _table(
        ["预测来源", *accuracy_header],
        [
            ["球队模型", *_accuracy_cells(result.model)],
            ["球队模型加阵容", *_accuracy_cells(check.accuracy)],
            ["收盘线", *_accuracy_cells(result.closing)],
        ],
    )
    rows = [
        [
            "阵容指标每变 1 分，收盘线相对球队模型移动多少分"
            f"（代码里用 {MARGIN_PER_QUALITY:g} 和 {TOTAL_PER_SCORING:g}）",
            _slope(check.margin_per_quality),
            _slope(check.total_per_scoring),
        ],
        [
            "收盘线与模型的差距，算进阵容之前 → 之后",
            _before_after(check.margin_gap),
            _before_after(check.total_gap),
        ],
        ["阵容调整被赛果证实的比例", _slope(check.margin_in_results), ""],
        [
            "加了阵容的模型与收盘线的分歧，被赛果证实的比例",
            _slope(check.margin_vs_closing),
            _slope(check.total_vs_closing),
        ],
    ]
    if check.margin_news is not None:
        rows += [
            [
                "加了阵容的模型与开盘线的分歧，被赛果证实的比例",
                _slope(check.margin_vs_opening),
                _slope(check.total_vs_opening),
            ],
            [
                "阵容调整里，开盘之后才进入盘口的比例",
                _slope(check.margin_news),
                _slope(check.total_news),
            ],
        ]
    out += ["", *_table(["", "让分", "大小分"], rows)]
    out += [
        "",
        "阵容解释了球队模型和收盘线之间相当一部分差距，但加了阵容的模型仍然不比收盘线多知道什么。"
        "有用的是最后一行：阵容变化里有多大一部分是开盘之后才反映到盘口的，"
        "这部分就是消息出来时盘口会移动的幅度。",
    ]
    return out


# --- review ---------------------------------------------------------------------

#: Fewest games before the review's numbers are more than a first look.
REVIEW_GAMES = 30
#: Put after a closing price that is only the last scan's.
STAND_IN_MARK = "*"


def _points(value: float | None) -> str:
    """A difference of probabilities, in percentage points."""
    return "" if value is None else f"{value * 100:+.1f} 点"


def _band_name(band: Band) -> str:
    def edge(value: float) -> str:
        return "0" if value == 0 else f"{value * 100:+.0f}"

    if band.low is None:
        return f"低于 {edge(band.high)} 点"
    if band.high is None:
        return f"{edge(band.low)} 点以上"
    return f"{edge(band.low)} 到 {edge(band.high)} 点"


def _slug_matchup(slug: str) -> str:
    """The game of a slug like nba-phx-hou-2026-12-06, as it is written in reports."""
    parts = slug.split("-")
    return matchup(parts[1], parts[2]) if len(parts) >= 3 else slug


def _bet_rows(bets: list[SettledBet], tz: tzinfo, *, held: bool) -> list[list[str]]:
    rows = []
    for settled in bets:
        bet = settled.bet
        result = "" if settled.won is None else ("赢" if settled.won else "输")
        profit = "" if settled.profit is None else f"{settled.profit:+.2f}"
        row = [
            f"{bet.taken_at.astimezone(tz):%m-%d %H:%M}",
            _slug_matchup(bet.game),
            bet.label,
            _price(bet.avg_price, 3),
            _price(bet.cost_per_share, 4),
            f"${bet.stake:.2f}",
            _price(settled.close, 3) + (STAND_IN_MARK if settled.close_source == "scan" else ""),
            _points(settled.beat_close),
            result,
            profit,
        ]
        rows.append(row + [bet.held or ""] if held else row)
    return rows


def _bets_summary(bets: list[SettledBet]) -> str:
    staked = sum(settled.bet.stake for settled in bets)
    done = [settled for settled in bets if settled.profit is not None]
    closed = [settled.beat_close for settled in bets if settled.beat_close is not None]
    text = f"共 {len(bets)} 注，合计 ${staked:.2f}。"
    if done:
        profit = sum(settled.profit for settled in done)
        wins = sum(bool(settled.won) for settled in done)
        text += f"已赛完 {len(done)} 注，赢 {wins} 注，盈亏 {profit:+.2f} 美元。"
    if closed:
        text += f"有收盘价的 {len(closed)} 注，买入成本平均比收盘价{_cheaper(sum(closed) / len(closed))}。"
    return text


def _cheaper(beat_close: float) -> str:
    return f"{'低' if beat_close >= 0 else '高'} {abs(beat_close) * 100:.1f} 点"


def _closes_note(closed: list[Entry]) -> str:
    """Where the closing prices of these entries were read, and how near the close that is."""
    stand_ins = sorted(
        (entry.start - entry.close_at).total_seconds() / 3600.0
        for entry in closed
        if entry.close_source == "scan"
    )
    real = (
        f"收盘价是 Polymarket 的记录里开赛前 {CLOSE_FROM.total_seconds() / 60:.0f} 分钟到前 "
        f"{CLOSE_UNTIL.total_seconds() / 60:.0f} 分钟之间买卖中间价的中位数，"
        "由 ingest 在比赛开打之后取回；最后一分钟不算，那时挂单正在撤走，中间价会乱跳。"
    )
    if not stand_ins:
        return real
    lead = f"离开赛的时间中位数是 {stand_ins[len(stand_ins) // 2]:.1f} 小时"
    if len(stand_ins) == len(closed):
        return (
            "这些记录还没有真正的收盘价（比赛开打之后运行 ingest 才取得到），"
            f"先用开赛前最后一次扫描的买卖中间价代替，{lead}；"
            "最后一次扫描离开赛越远，它离真正的收盘价也越远。"
        )
    return (
        real + f"其中 {len(stand_ins)} 条记录还没有取到，"
        f"先用开赛前最后一次扫描的中间价代替，{lead}。"
    )


def review_markdown(review: Review, *, tz: tzinfo = timezone.utc) -> str:
    """What past scans advised, set against closing prices and results."""
    entries = review.entries
    games = {entry.game for entry in entries}
    out = ["# 复盘：扫描的结论后来怎么样"]
    if not review.scans and not review.excluded:
        return "\n".join(out + ["", "库里还没有扫描存档。先带 --db 运行 scan。"])
    first = min(entry.taken_at for entry in entries) if entries else None
    last = max(entry.taken_at for entry in entries) if entries else None
    span = (
        f"（{first.astimezone(tz):%m-%d %H:%M} 到 {last.astimezone(tz):%m-%d %H:%M}）"
        if first is not None and last is not None
        else ""
    )
    if review.scans:
        out += [
            "",
            f"复盘了 {review.scans} 次扫描{span}、{len(games)} 场比赛，共 {len(entries)} 条记录："
            f"一次扫描里一个有价的结果算一条，也就是买卖两边都有报价、"
            f"价差不超过 {PRICED_SPREAD * 100:.0f} 美分的。",
        ]

    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    out += ["", "## 第一版模拟盘（只记录，不建议下注）", ""]
    if review.bets:
        out += _table(header, _bet_rows(review.bets, tz, held=False))
        out += ["", _bets_summary(review.bets) + "同一个结果被多次扫描记下时，只算第一次。"]
    else:
        out.append("这段时间里第一版没有记过模拟下注。")
    if review.held:
        out += ["", "### 被搁置的模拟下注", ""]
        out += _table([*header, "搁置原因"], _bet_rows(review.held, tz, held=True))
        out += [
            "",
            "这些是扫描时价格达标、但因为等消息或缺第二个基准而没有记的模拟下注，"
            "金额是当时本来会记的数。" + _bets_summary(review.held),
        ]
    if any(settled.close_source == "scan" for settled in [*review.bets, *review.held]):
        out += [
            "",
            f"带 {STAND_IN_MARK} 的收盘价是开赛前最后一次扫描时的价格，不是开赛前最后几分钟的："
            "比赛开打之后运行 ingest，再复盘就会换成真正的收盘价。",
        ]

    out += ["", "## 工具认为便宜的，后来涨了吗", ""]
    if review.excluded:
        out += [_own_era(review), ""]
    if not review.scans:
        out += ["## 两个基准不一致时，Polymarket 后来跟了没有", "", _own_era(review)]
        return "\n".join(out)
    closed = [entry for entry in entries if entry.close is not None and entry.start is not None]
    if not closed:
        out.append(
            "还没有可以比的收盘价。收盘价是开赛前最后几分钟的买卖中间价，"
            "比赛开打之后运行 ingest 才取得到；在那之前，"
            "同一场比赛要扫描过两次以上，才能先拿后一次扫描的价格代替。"
        )
        return "\n".join(out)
    rows = [
        [
            _band_name(band),
            str(band.entries),
            str(band.games),
            _points(band.move),
            _points(band.beat_close),
            str(band.settled) if band.settled else "",
            _points(band.profit),
        ]
        for band in review.bands
        if band.entries
    ]
    out += _table(
        [
            "扫描时的差距（公平概率 − 买入成本）",
            "记录数",
            "场次",
            "到收盘的价格变化",
            "收盘价 − 买入成本",
            "已赛完的记录",
            "赛果 − 买入成本",
        ],
        rows,
    )
    out += [
        "",
        "差距就是扫描报告里给每个结果排名用的数。它还没有和市场价折中："
        "折中之后仍比成本高 3 点才会记模拟下注，折算成这里的差距大约是 +9 点。"
        "“到收盘的价格变化”是买卖中间价从扫描时到收盘平均动了多少。"
        "“收盘价 − 买入成本”是按扫描时的卖价吃单（含手续费），到收盘时账面上是赚是亏："
        "这一栏为正，才说明当时值得买。"
        "“赛果 − 买入成本”是每份实际的盈亏，单场比赛的运气成分很大，要很多场才看得出东西。",
        _closes_note(closed),
    ]
    slope = review.drift
    if slope is not None:
        out.append(
            f"把价格的变化对“公平概率 − 当时的中间价”做回归，斜率是 "
            f"{slope.slope:+.2f} ± {slope.error:.2f}（{slope.games} 场比赛）。"
            "0 表示工具的公平值没有比当时的价格多知道什么，1 表示价格到收盘时完全走到了公平值。"
            "这个数天生偏高：报价稀的盘口，中间价自己会来回跳，跳回来也被算成了向公平值靠拢。"
            "所以它只能说明方向，能不能赚钱要看上表的“收盘价 − 买入成本”。"
        )
    out += _following_section(review)
    if len(games) < REVIEW_GAMES:
        out += [
            "",
            f"目前只有 {len(games)} 场比赛，同一场比赛的各个盘口又是一起动的，"
            f"这些数字只能当作工具能跑通的证明，至少要 {REVIEW_GAMES} 场以上才值得解读。",
        ]
    return "\n".join(out)


def _own_era(review: Review) -> str:
    """Which scans the replay and the anchors' comparison leave out, and where they are settled."""
    settled = "成绩见“自建模型模拟盘的成绩”。"
    if not review.scans:
        return (
            f"没有可复盘的扫描：这段时间的 {review.excluded} 次扫描都在 2026-12-08 停用 DraftKings "
            f"之后，按自建模型定价，{settled}"
        )
    return (
        f"只含 2026-12-08 停用 DraftKings 之前的 {review.scans} 次扫描；"
        f"之后的 {review.excluded} 次按自建模型定价，{settled}"
    )


def _following_section(review: Review) -> list[str]:
    """Which anchor went to the other when the two differed, for spreads and for totals."""
    body = []
    for kind, name in (("margin", "让分"), ("total", "全场大小分")):
        mine = [following for following in review.followings if following.kind == kind]
        if not mine:
            continue
        lead = review.lead(kind)  # type: ignore[arg-type]
        big = [following for following in mine if abs(following.gap) >= BIG_GAP]
        body.append(
            [
                name,
                str(len(mine)),
                str(len({following.game for following in mine})),
                f"{(sum(f.gap**2 for f in mine) / len(mine)) ** 0.5:.2f} 分",
                "场次太少" if lead is None else f"{lead.slope:+.2f} ± {lead.error:.2f}",
                "没有"
                if not big
                else f"{len(big)} 个（{len({f.game for f in big})} 场），"
                f"平均 {sum(f.followed for f in big) / len(big):+.2f} 分",
            ]
        )
    if not body:
        return []
    out = ["", "## 两个基准不一致时，Polymarket 后来跟了没有", ""]
    if review.excluded:
        out += [_own_era(review), ""]
    out += _table(
        [
            "盘口",
            "读数",
            "场次",
            "两个基准一般差多少",
            "到收盘 Polymarket 走完的比例",
            f"差 {BIG_GAP:g} 分以上的读数，Polymarket 后来朝博彩公司走了多少",
        ],
        body,
    )
    stand_ins = sum(1 for following in review.followings if following.source == "scan") // 2
    out += [
        "",
        "一场比赛的一次扫描算一个读数：博彩公司盘口隐含的主队净胜分（或总分）减去 Polymarket "
        "主盘隐含的，再看到收盘时 Polymarket 的主盘朝这个差距走了多少。"
        "比例接近 1，说明两边不一致时是博彩公司先动、Polymarket 后跟，差距本身就是机会；"
        "接近 0，说明 Polymarket 没有跟过去：要么当时看到的博彩公司盘口是旧的，"
        "要么后来是博彩公司自己走了过来。"
        "现在的规则按两个基准里对下注更不利的那个定价，防的是后一种情况；"
        "这个比例长期接近 1 的话，这条规则可以放宽。",
        "终点是按收盘价读出的 Polymarket 主盘。"
        if not stand_ins
        else f"终点是按收盘价读出的 Polymarket 主盘；其中 {stand_ins} 个读数的比赛还没有收盘价，"
        "先用开赛前最后一次扫描时的主盘代替。",
    ]
    return out
