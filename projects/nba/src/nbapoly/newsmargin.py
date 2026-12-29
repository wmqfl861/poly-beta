"""The own model's spreads with the news in them: the points the AI gives it, added to the margin.

On 2026-12-29 Ak asked whether the model reads the news besides injuries and lets it act on
the chances. It did not: the news was scored and only kept (:mod:`nbapoly.morale`). Ak then
asked for a branch with the news in it ("可以，添加一个分支，加上新闻影响"). This is that
branch, a paper rule recorded beside ``own-spread``, which stays as it was registered:

    fair margin = the own model's fair margin + WEIGHT * (home side's index - away side's)

* **The news** is each team's morale index at the scan (:func:`nbapoly.morale.team_index`):
  the points of margin a game that glm-5.3-flash gives a coach fired, a trade rumour, trouble
  in the locker room and the like, over the last seven days, halving every three. News of who
  can play counts nothing there. The player model has it already, from the injury report and
  its own reading of the injury news (:mod:`nbapoly.newsplay`), so nothing counts twice.
* **After the move toward Polymarket.** The own model's fair margin is Polymarket's main line
  moved a tenth of the way to the player model. Added to the player model, the news would
  come to a tenth of itself, 0.02 points in a middling game: it would change nothing.
* **In full.** The AI is told to be conservative, and nothing on record says what share of
  its points comes true; the check below is to say so. Polymarket has most likely read the
  same news, in which case the full points are too many. That is one reason why this is
  recorded on paper only.
* **The margin only.** The AI gives points of margin, not of total: the total stays, and the
  points are split between the two sides, half up and half down.

The rest is ``own-spread``: the scan a game is recorded at, the lines looked at, the edge
asked for, the stake. An index counts only whole, as for the news records: while an article
that could count waits for its score, the games wait for a later scan.

``docs/preregistration/own-spread-news.md`` registers the check, once after the regular
season. It asks what the news test (``docs/preregistration/news-morale.md``) asks of the same
news, so nothing of it is worked out before that test is judged (:data:`OPENS`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, tzinfo
from typing import Any, Callable, Collection, Mapping, Sequence

from . import ownmodel
from .morale import ScoredArticle, game_signal
from .ownmodel import SEASON_END, W_MARGIN, CheckRow, OwnCall, OwnGame
from .polymarket import Market
from .pricing import evaluate_market
from .recommend import Recommendation
from .recordtest import LAST_DAY, MIN_T, clustered_slope, us_day
from .scan import GameScan, Scan
from .scoredist import ScoreModel, ScoreSample, simulate
from .snapshot import Snapshot

#: The rule the calls are kept under. A change to anything the fair margin is made of (the
#: number below, or how the news is scored and added up) gets a new name.
RULE = "own-spread-news"
RULES = {"spread": RULE}
#: The share of the AI's points that the fair margin takes.
WEIGHT = 1.0

#: The first day the check's numbers may be worked out: the news test is judged then.
OPENS = LAST_DAY + timedelta(days=2)
#: The day the rule is judged, once.
JUDGED = SEASON_END + timedelta(days=2)
#: Fewest games with news in them, and a close, that it is judged on.
MIN_NEWS_GAMES = 100

NAME = "自建模型加新闻"
HEADING = "## 自建模型加新闻影响的模拟盘（只记录，不建议下注）"
REVIEW_HEADING = "## 自建模型加新闻影响模拟盘的成绩（只记录，不建议下注）"


@dataclass(frozen=True)
class NewsGame(OwnGame):
    """The own model of a game with ``news`` points in its home margin (:func:`with_news`)."""

    news: float = 0.0

    @property
    def fair_margin(self) -> float:
        """The own model's fair margin plus the whole of the news, not the tenth of it that
        moving toward Polymarket would leave."""
        return super().fair_margin + (1.0 - W_MARGIN) * self.news


def with_news(priced: OwnGame, points: float) -> NewsGame:
    """``priced`` with ``points`` more for the home side: in its margin and in its fair margin.

    Polymarket's lines and the total stay where they are."""
    assert priced.margin_gap is not None
    own = replace(priced.own, margin=priced.own.margin + points)
    return NewsGame(own, priced.margin_gap - points, priced.total_gap, points)


@dataclass(frozen=True)
class NewsCall:
    """A game's record under the rule, and what the own model without the news says at the scan."""

    call: OwnCall  # as recorded: its model and its fair margin have the news in them
    news: float  # points the news adds to the home margin
    win: float  # the home side's chance of winning
    plain_win: float  # ... without the news
    plain_bet: Recommendation | None  # the spread bought without the news

    @property
    def plain_fair(self) -> float:
        return self.call.fair - self.news


def make_calls(
    result: Scan,
    snapshot: Snapshot,
    articles: Sequence[ScoredArticle],
    earlier: Collection[str],
    *,
    bankroll: float,
    simulations: int = 200_000,
) -> tuple[list[NewsCall], int]:
    """Record every game in the window that is not in ``earlier``, as ``own-spread`` does.

    ``result`` is the own model's scan of ``snapshot`` (:func:`nbapoly.ownmodel.scan_own`) and
    ``articles`` the scored news, all of it: the caller waits while some has no score yet
    (:func:`nbapoly.morale.whole`). Returns the calls, and how many games in the window wait
    for a later scan.
    """
    now = snapshot.taken_at
    judged = ownmodel.settings(bankroll)
    spreads: dict[str, list[Market]] = {}
    for market in snapshot.markets:
        if market.kind == "spread":
            spreads.setdefault(market.game.slug, []).append(market)

    def sample(model: ScoreModel) -> ScoreSample:
        # The draws of ownmodel.scan_own, so that without news the prices are its prices.
        return simulate(model, n=simulations, seed=0)

    def home_win(scores: ScoreSample) -> float:
        return float((scores.home > scores.away).mean())

    games = []
    beside: dict[str, tuple[float, float, float, Recommendation | None]] = {}
    for scanned in result.games:
        slug, priced = scanned.game.slug, scanned.own
        if slug in earlier or scanned.start is None or not ownmodel.in_window(scanned.start, now):
            continue
        if priced is None or not priced.readable:
            games.append(scanned)  # ownmodel.make_calls counts it as waiting
            continue
        _home, _away, signal = game_signal(articles, scanned.game.home, scanned.game.away, now)
        moved = with_news(priced, WEIGHT * signal)
        model = ownmodel.fair_model(moved)
        scores = sample(model)
        priced_again = [
            rec
            for market in spreads.get(slug, ())
            for rec in evaluate_market(scores, market, snapshot.books, judged)
        ]
        games.append(
            GameScan(
                scanned.game, scanned.start, None, model, recommendations=priced_again, own=moved
            )
        )
        beside[slug] = (
            moved.news,
            home_win(scores),
            home_win(sample(ownmodel.fair_model(priced))),
            ownmodel._pick(scanned.recommendations, "spread"),
        )
    found, waiting = ownmodel.make_calls(Scan(now, games), now, {}, bankroll=bankroll, rules=RULES)
    calls = []
    for call in found:
        news, win, plain_win, plain_bet = beside[call.game.slug]
        # The points are kept with the record, for whoever reads the ledger's CSV.
        moved = f"新闻 {news:+.2f} 分" if news else "没有算分的新闻"
        noted = replace(call, note=f"{call.note}；{moved}")
        calls.append(NewsCall(noted, news, win, plain_win, plain_bet))
    return calls, waiting


def _without(call: NewsCall) -> str:
    """What the own model without the news does with the game, beside what the rule did."""
    plain, bet = call.plain_bet, call.call.bet
    if plain is None:
        return "也不买" if bet is None else "不买"
    if bet is not None and bet.quote.token_id == plain.quote.token_id:
        same = f"{bet.stake:.2f}" == f"{plain.stake:.2f}"
        return "同一笔" if same else f"同一条线，{plain.stake:.2f} 美元"
    return f"买 {plain.quote.label}，{plain.stake:.2f} 美元"


def markdown(
    calls: Sequence[NewsCall], earlier: int, *, waiting: int = 0, problem: str | None = None
) -> str:
    """The scan report's section: the new calls, each with and without the news."""
    from .ownmodel import _signed, _zh

    out = [
        HEADING,
        "",
        "**只记录，不是下注建议。** 和自建模型的让分规则并排记，只差一处：公平值再加上新闻的影响，"
        "也就是“新闻士气”一节里 AI 给的主队净胜分加减（换帅、交易传闻、更衣室矛盾这类消息；"
        "伤病已经在球员模型里，不重复算）。"
        + ("" if WEIGHT == 1.0 else f"只加 {WEIGHT:.0%}。")
        + "总分不动，因为 AI 只判断净胜分。市场多半也看过同样的新闻，这样加可能加多了，要等检验。",
        "",
    ]
    if problem is not None:
        out += [f"这次没记：{problem}。", ""]
    elif calls:
        moved = sum(1 for c in calls if c.news)
        bets = sum(1 for c in calls if c.call.bet is not None)
        out += [
            f"这次新记录 {len(calls)} 场，其中 {moved} 场有新闻，记了 {bets} 笔模拟下注：",
            "",
            "| 比赛 | Polymarket | 新闻 | 公平值 | 主队胜率 | 模拟买入 | 卖价 | 公平概率 | 金额（美元） | 不加新闻时 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in calls:
            call, bet = c.call, c.call.bet
            fair, win = _signed(call.fair), f"{c.win:.1%}"
            if c.news:
                fair, win = f"{_signed(c.plain_fair)} → {fair}", f"{c.plain_win:.1%} → {win}"
            buy, ask, chance, stake = "不买", "—", "—", "—"
            if bet is not None:
                buy, stake = bet.quote.label, f"{bet.stake:.2f}"
                ask = f"{bet.quote.book.best_ask:.2f}"
                chance = f"{bet.final_prob:.3f}"
            out.append(
                f"| {_zh(call.game.away)} @ {_zh(call.game.home)} | {_signed(call.polymarket)} "
                f"| {f'{c.news:+.2f}' if c.news else '无'} | {fair} | {win} | {buy} | {ask} "
                f"| {chance} | {stake} | {_without(c)} |"
            )
        out += [
            "",
            "Polymarket、新闻、公平值都是主队净胜分（正数是主队赢），箭头左边是不加新闻的自建模型。",
            "",
        ]
    else:
        out += ["这次没有新记录的比赛。", ""]
    if waiting:
        out += [
            f"还有 {waiting} 场在窗口里没记录：Polymarket 的主盘这次读不出，或自建模型算不出。",
            "",
        ]
    if earlier:
        out += [f"之前已记录 {earlier} 场（每场只记一次）。", ""]
    out.append(
        "什么时候记、挑哪条线、下多少，都和自建模型的让分规则一样；有新闻还没打完分时，等下一次扫描再记。"
        f"事先登记的检验见 docs/preregistration/own-spread-news.md，{JUDGED} 判一次。"
    )
    return "\n".join(out)


def results_markdown(store: Any, tz: tzinfo) -> str | None:
    """The review's section on the rule: each bet with its closing price and result."""
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    calls = store.totals_b_calls(RULE)
    if not calls:
        return None
    out = [REVIEW_HEADING, ""]
    logged = ownmodel.logged_bets(calls, "spread")
    if not logged:
        return "\n".join([*out, f"记录了 {len(calls)} 场，还没有模拟下注。"])
    settled = _settle(store, logged, _finals(store), _Closing(store))
    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    out += _table(header, _bet_rows(settled, tz, held=False))
    summary = f"记录了 {len(calls)} 场，其中 {len(logged)} 场记了模拟下注。"
    return "\n".join([*out, "", summary + _bets_summary(settled)])


# --- the registered check (docs/preregistration/own-spread-news.md) -------------------


@dataclass(frozen=True)
class Pair:
    """A game that both rules recorded at the same scan, and so against the same line."""

    row: CheckRow  # own-spread's record, with the close and the result
    news: float  # points of home margin the news added

    @property
    def plain_fair(self) -> float:
        return self.row.polymarket + W_MARGIN * self.row.gap


def pairs(store: Any, *, simulations: int = 100_000) -> list[Pair]:
    """Every such game up to the end of the regular season."""
    plain = {row.game: row for row in ownmodel.check_rows(store, "spread", simulations=simulations)}
    found = []
    for row in ownmodel.check_rows(store, "spread", rule=RULE, simulations=simulations):
        beside = plain.get(row.game)
        if beside is None or beside.taken_at != row.taken_at or row.day > SEASON_END:
            continue
        news = row.model - beside.model
        found.append(Pair(beside, news if abs(news) > 1e-9 else 0.0))
    return found


def _slope(found: Sequence[Pair], end: Callable[[Pair], float | None]) -> Any:
    """Where the margin went from Polymarket's line at the record, on the news' points."""
    used = [(p, at) for p in found if (at := end(p)) is not None]
    return clustered_slope(
        [p.news for p, _ in used],
        [at - p.row.polymarket for p, at in used],
        [p.row.day for p, _ in used],
    )


def check_markdown(store: Any, now: datetime, *, simulations: int = 100_000) -> str | None:
    """The registered check as it stands at ``now``; None while the rule has no record.

    Before :data:`OPENS` it says only that it is too early."""
    from .review import _Closing, _finals, _settle

    if not store.totals_b_calls(RULE):
        return None
    out = ["## 自建模型让分加新闻影响：事先登记的检验", ""]
    if us_day(now) < OPENS:
        out.append(
            f"{OPENS} 之前不算。新闻士气登记的检验那天才判，它看的是同样的新闻对同样的盘口走势，提前算这里等于偷看它。"
        )
        return "\n".join(out)
    found = pairs(store, simulations=simulations)
    with_close = [p for p in found if p.news and p.row.close is not None]
    out += [
        f"只用两条规则在同一次扫描里都记了的比赛，到 {SEASON_END} 为止：{len(found)} 场，"
        f"其中 {sum(1 for p in found if p.news)} 场有新闻。斜率 1 是说新闻的分数全部应验，0 是说没有用。",
        "",
        f"| 检验 | 场次 | 比赛日 | 斜率 ± 标准误差 | t（要 ≥ {MIN_T}） | 结论 |",
        "|---|---|---|---|---|---|",
    ]
    moved = _slope(found, lambda p: p.row.close)
    went = _slope(found, lambda p: p.row.result)

    def line(name: str, slope: Any, verdict: str) -> str:
        if slope is None:
            return f"| {name} | — | — | — | — | 数据不够 |"
        return (
            f"| {name} | {slope.games} | {slope.days} | {slope.slope:+.3f} ± {slope.error:.3f} "
            f"| {slope.t:+.2f} | {verdict} |"
        )

    if us_day(now) < JUDGED:
        verdict = f"{JUDGED} 才判"
    elif len(with_close) < MIN_NEWS_GAMES:
        verdict = f"有新闻的不到 {MIN_NEWS_GAMES} 场，不判"
    else:
        verdict = "达标" if moved is not None and moved.t >= MIN_T else "不达标"
    out += [
        line("收盘 − 记录时的 Polymarket，对 新闻的分数", moved, verdict),
        line("附带：赛果 − 记录时的 Polymarket，对 新闻的分数", went, "不参与结论"),
        "",
    ]

    def missed(added: Callable[[Pair], float]) -> str:
        """The root mean square distance of the results from the fair margin plus ``added``."""
        off = [p.row.result - p.plain_fair - added(p) for p in found if p.row.result is not None]
        return f"{math.sqrt(sum(d * d for d in off) / len(off)):.2f} 分" if off else "—"

    out += [
        f"公平值离赛果（均方根）：不加新闻 {missed(lambda p: 0.0)}，加新闻 {missed(lambda p: p.news)}。",
        "",
    ]
    final, closing = _finals(store), _Closing(store)
    both = {p.row.game for p in found}
    paper = []
    for name, rule in (("不加新闻", ownmodel.SPREAD_RULE), ("加新闻", RULE)):
        calls: Mapping[str, Mapping[str, Any]] = {
            game: call for game, call in store.totals_b_calls(rule).items() if game in both
        }
        logged = ownmodel.logged_bets(calls, "spread")
        settled = _settle(store, logged, final, closing) if logged else []
        first = min((p.row.day for p in found), default=SEASON_END)
        paper.append(ownmodel._paper_item(name, settled, first, SEASON_END))
    out.append("这些比赛的模拟盘（只记录，按卖价）：" + "".join(paper))
    return "\n".join(out)
