"""Our own price for every game, without a sportsbook: the player model, shrunk toward Polymarket.

On 2026-12-08 Ak decided not to use DraftKings any more and to price from our
own model. Until then every game was anchored on DraftKings' spread and total
(``scan.py``). From then on, with ``scan --own``, it is anchored here:

* **Margin.** The player model's expected home margin
  (:func:`nbapoly.liveplayers.view`): every player's rating from the stints,
  who plays from the official injury report, minutes as the rotation usually
  runs, scaled and given its rest effect on results (not on a sportsbook).
* **Total.** The player model's expected points
  (:func:`nbapoly.liveplayers.points`): each side's offence against the other
  side's defence, weighted by the minutes, at the league's recent scoring, plus
  its recent points after regulation. Totals model B's team pace and
  efficiency, calibrated on results instead of closing totals, added nothing
  to Polymarket's own total once these points were in (backtest below), so it
  is not used.
* **Against Polymarket.** Our model alone is less accurate than Polymarket's
  main lines, so the fair value is Polymarket's main line moved toward the
  model by a share of their gap: :data:`W_MARGIN` of the margin's and
  :data:`W_TOTAL` of the total's, the shares of the gap that results bore out
  on the games of 2025-11-25 to 2026-12-06 (``docs/results/own-model.md``).
  Polymarket's lines are read from its own books quoted within 4 cents, as
  the first version read them (:func:`nbapoly.scan.fit_to_market`).
* **The distribution.** Expected regulation scores with the standard
  deviations and margin kurtosis of the results around that fair value
  (:data:`TEAM_SD`, :data:`RHO`, :data:`MARGIN_KURTOSIS`); overtime is
  simulated (:mod:`nbapoly.scoredist`). Every spread, total and team total
  line of the game is priced from the one distribution.

The paper rule (:func:`make_calls`): each game is recorded once, at the first
scan from 36 to 1 hours before tip-off at which both its main lines can be
read; the spread and the total with the largest edge over the ask and the fee,
if it is at least :data:`MIN_EDGE`, are bought on paper, an eighth of Kelly,
at most :data:`MAX_BET` of the bankroll each and :data:`MAX_GAME` the two
together. ``docs/preregistration/own-model.md`` says how the records are
checked. Record only, not advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, tzinfo
from typing import Any, Iterable, Mapping, Sequence

from .polymarket import Market
from .recommend import Recommendation, Settings, apply_game_cap
from .scan import GameScan, Scan, _held, fit_to_market
from .pricing import evaluate_market
from .scoredist import ScoreModel, simulate
from .snapshot import Snapshot
from .teams import BY_CODE

#: Shares of the gap between our model and Polymarket's main line that the
#: fair value takes. The slope (with an intercept) of result minus Polymarket on
#: model minus Polymarket, at the first real reading of each main line, games of
#: 2025-11-25 to 2026-12-06: the margin 0.13 +/- 0.13 and the total 0.32 +/- 0.11
#: (1,296 and 1,106 games). Rounded down; frozen.
W_MARGIN = 0.1
W_TOTAL = 0.3
#: Regulation scores around the fair value: with overtime simulated these give
#: the results' spread around it on the same games, 13.9 points of margin and
#: 18.7 of total; the margin's excess kurtosis was +0.48.
TEAM_SD = 11.3
RHO = 0.24
MARGIN_KURTOSIS = 0.5

#: The paper rule: the edge every share must leave after the fee ...
MIN_EDGE = 0.01
#: ... an eighth of Kelly, at most 1% of the bankroll a bet and 2% a game.
KELLY = 0.125
MAX_BET = 0.01
MAX_GAME = 0.02
#: Only lines whose middle price is in this range are bought, as in the backtest.
CENTRAL = (0.30, 0.70)
#: The calling window, as the other paper rules have it.
EARLIEST = timedelta(hours=36)
LATEST = timedelta(hours=1)
#: The rules the calls are kept under (``totals_b_calls``), one per kind of line.
SPREAD_RULE = "own-spread"
TOTAL_RULE = "own-total"
RULES = {"spread": SPREAD_RULE, "total": TOTAL_RULE}
#: What the anchors archived from these scans name as their source.
PROVIDER = "自建模型"
NAME = "自建模型"
HEADING = "## 自建模型模拟盘（只记录，不建议下注）"
REVIEW_HEADING = "## 自建模型模拟盘的成绩（只记录，不建议下注）"
#: Why a game's outcomes are priced from our model alone and no bet is recorded.
UNREAD = "Polymarket 的主盘报价不足（要买卖价差 4 美分以内），只按自建模型定价，不记模拟下注"

_KIND_ZH = {"spread": "让分", "total": "总分"}


def _zh(code: str) -> str:
    return BY_CODE[code].zh if code in BY_CODE else code.upper()


@dataclass(frozen=True)
class Own:
    """Our model's expectation for one game."""

    margin: float  # expected home margin
    total: float  # expected points of both sides, overtime included
    overtime: float  # of which after regulation, on average
    b2b: float = 0.0  # 1 if only the away side is on a back-to-back, -1 if only the home side

    @property
    def model(self) -> ScoreModel:
        """Expected regulation scores, with the spread of the results around the fair value."""
        regulation = max(self.total - self.overtime, 150.0)
        return ScoreModel(
            mu_home=(regulation + self.margin) / 2.0,
            mu_away=(regulation - self.margin) / 2.0,
            sd_home=TEAM_SD,
            sd_away=TEAM_SD,
            rho=RHO,
            margin_kurtosis=MARGIN_KURTOSIS,
        )


def from_view(view: Any, points: tuple[float, float, float]) -> Own:
    """Our model from the player model's view of a game and its expected points."""
    home, away, total = points
    return Own(margin=view.margin, total=total, overtime=total - home - away, b2b=view.b2b)


@dataclass(frozen=True)
class OwnGame:
    """Our model for a game at a scan, and how far Polymarket's main lines sat from it."""

    own: Own
    #: Polymarket's home margin and total less ours, in points; None when its
    #: main lines could not be read.
    margin_gap: float | None = None
    total_gap: float | None = None

    @property
    def readable(self) -> bool:
        return self.margin_gap is not None and self.total_gap is not None

    @property
    def polymarket_margin(self) -> float | None:
        return None if self.margin_gap is None else self.own.margin + self.margin_gap

    @property
    def polymarket_total(self) -> float | None:
        return None if self.total_gap is None else self.own.total + self.total_gap

    @property
    def fair_margin(self) -> float:
        """Polymarket's home margin moved :data:`W_MARGIN` of the way to ours (ours alone if unread)."""
        gap = self.margin_gap or 0.0
        return self.own.margin + (1.0 - W_MARGIN) * gap

    @property
    def fair_total(self) -> float:
        gap = self.total_gap or 0.0
        return self.own.total + (1.0 - W_TOTAL) * gap


def fair_model(game: OwnGame) -> ScoreModel:
    """The distribution every outcome of the game is priced from."""
    base = game.own.model
    margin_shift = game.fair_margin - game.own.margin
    total_shift = game.fair_total - game.own.total
    return replace(
        base,
        mu_home=base.mu_home + (total_shift + margin_shift) / 2.0,
        mu_away=base.mu_away + (total_shift - margin_shift) / 2.0,
    )


def settings(bankroll: float) -> Settings:
    """How the outcomes are judged: the fair value is final (already shrunk toward Polymarket)."""
    return Settings(
        bankroll=bankroll,
        model_weight=1.0,
        min_edge=MIN_EDGE,
        kelly_multiplier=KELLY,
        max_bet_fraction=MAX_BET,
        max_game_fraction=MAX_GAME,
    )


def scan_own(
    snapshot: Snapshot,
    owns: Mapping[str, Own | str],
    bankroll: float,
    *,
    simulations: int = 200_000,
) -> Scan:
    """Price every outcome in ``snapshot`` from our model, shrunk toward Polymarket's main lines.

    ``owns`` maps a Polymarket game slug to our model of it, or to why there is
    none. A game's ``model`` is the fair distribution, its ``margin_gap`` and
    ``total_gap`` are Polymarket's main lines less the fair value (so that the
    rules reading Polymarket's lines off a scan read them the same way as with
    a sportsbook anchor), and ``own`` keeps our model and its gaps. No game is
    anchored on a sportsbook: ``line`` is None.

    The outcomes' stakes are not cut to the game cap here: the cap is on the
    bets the paper rule picks for a game (:func:`make_calls`), not on every
    outcome of it that clears the edge (own-model.md, change log of 2026-12-14).
    """
    judged = settings(bankroll)
    by_game: dict[str, list[Market]] = {}
    for market in snapshot.markets:
        by_game.setdefault(market.game.slug, []).append(market)
    scanned: list[GameScan] = []
    for markets in by_game.values():
        game, start = markets[0].game, markets[0].start
        found = owns.get(game.slug)
        if not isinstance(found, Own):
            why = found if isinstance(found, str) else "自建模型没有算这场"
            scanned.append(GameScan(game, start, None, None, note=why))
            continue
        try:
            own_model = found.model
        except ValueError as exc:
            scanned.append(GameScan(game, start, None, None, note=f"自建模型无法使用：{exc}"))
            continue
        sample = simulate(own_model, n=simulations, seed=0)
        fitted = fit_to_market(own_model, sample, markets, snapshot.books, simulations=simulations)
        if fitted is None:
            recs = [
                rec
                for market in markets
                for rec in evaluate_market(sample, market, snapshot.books, judged)
            ]
            scanned.append(
                GameScan(
                    game,
                    start,
                    None,
                    own_model,
                    recommendations=_held(recs, UNREAD),
                    note=UNREAD,
                    own=OwnGame(found),
                )
            )
            continue
        market_model, _market_sample, margin_gap, total_gap = fitted
        priced = OwnGame(found, margin_gap, total_gap)
        fair = fair_model(priced)
        fair_sample = simulate(fair, n=simulations, seed=0)
        recs = [
            rec
            for market in markets
            for rec in evaluate_market(fair_sample, market, snapshot.books, judged)
        ]
        scanned.append(
            GameScan(
                game,
                start,
                None,
                fair,
                recommendations=recs,
                market_model=market_model,
                margin_gap=W_MARGIN * margin_gap,
                total_gap=W_TOTAL * total_gap,
                own=priced,
            )
        )
    return Scan(taken_at=snapshot.taken_at, games=scanned)


def anchor_line(scanned: GameScan) -> Any:
    """The fair value of a game as the anchors table keeps a line (source :data:`PROVIDER`).

    The table's model columns keep the fair distribution's regulation scores
    and its gap columns Polymarket's lines less them, as with a sportsbook
    anchor; the line columns say where the fair value puts the handicap and
    the total, overtime included, at even prices.
    """
    from .espn import BookLine

    priced = scanned.own
    assert priced is not None
    return BookLine(
        PROVIDER,
        home_spread=-priced.fair_margin,
        total=priced.fair_total,
        p_home_cover=0.5,
        p_over=0.5,
    )


# --- the paper rule ---------------------------------------------------------------------


@dataclass(frozen=True)
class OwnCall:
    """What the rule said of one kind of line of one game, at the scan that recorded it."""

    game: Any  # nbapoly.polymarket.Game
    start: datetime
    taken_at: datetime
    kind: str  # "spread" or "total"
    polymarket: float  # Polymarket's home margin or total, in points
    model: float  # ours
    fair: float  # the fair value: Polymarket's moved toward ours
    bet: Recommendation | None
    note: str
    b2b: float = 0.0

    @property
    def move(self) -> float:
        """Points from Polymarket's line to our model's."""
        return self.model - self.polymarket


def in_window(start: datetime, now: datetime) -> bool:
    return now + LATEST <= start <= now + EARLIEST


def _pick(recommendations: Iterable[Recommendation], kind: str) -> Recommendation | None:
    """The rule's bet of one kind: the largest edge among the lines priced 0.30 to 0.70."""
    bets = [
        rec
        for rec in recommendations
        if rec.action == "bet"
        and rec.quote.kind == kind
        and rec.market_prob is not None
        and CENTRAL[0] <= rec.market_prob <= CENTRAL[1]
    ]
    return max(bets, key=lambda rec: rec.edge or 0.0) if bets else None


def make_calls(
    result: Scan,
    now: datetime,
    called: Mapping[str, Iterable[str]],
    *,
    bankroll: float,
    rules: Mapping[str, str] = RULES,
) -> tuple[list[OwnCall], int]:
    """Record every game in the window not recorded before whose main lines can be read.

    ``rules`` names the rule of each kind of line to record: ours, or another's that
    differs in its model only (:mod:`nbapoly.recentform`).

    ``called`` gives, by rule, the games recorded under it before. The game cap
    (:data:`MAX_GAME` of ``bankroll``) is on the bets picked for a game, a
    spread and a total at most. (Until the change of 2026-12-14 in own-model.md's
    change log it was on every outcome of the game that cleared the edge, before
    the pick, and cut some recorded stakes.) Returns the calls, and how many
    games in the window wait for a later scan.
    """
    judged = settings(bankroll)
    done = {rule: set(slugs) for rule, slugs in called.items()}
    calls: list[OwnCall] = []
    waiting = 0
    for scanned in sorted(result.games, key=lambda g: (g.start or now, g.game.slug)):
        if scanned.start is None or not in_window(scanned.start, now):
            continue
        slug = scanned.game.slug
        due = [kind for kind, rule in rules.items() if slug not in done.get(rule, set())]
        if not due:
            continue
        priced = scanned.own
        if priced is None or not priced.readable:
            waiting += 1
            continue
        picked = {kind: _pick(scanned.recommendations, kind) for kind in due}
        capped = iter(apply_game_cap([rec for rec in picked.values() if rec is not None], judged))
        for kind in due:
            if kind == "spread":
                polymarket, model, fair = (
                    priced.polymarket_margin,
                    priced.own.margin,
                    priced.fair_margin,
                )
            else:
                polymarket, model, fair = (
                    priced.polymarket_total,
                    priced.own.total,
                    priced.fair_total,
                )
            assert polymarket is not None
            best = None if picked[kind] is None else next(capped)
            if best is None:
                note = f"没有扣掉手续费后优势达到 {MIN_EDGE:.0%} 的{_KIND_ZH[kind]}线"
            elif best.action != "bet":
                # Cut by the game cap below the smallest order. The rule picks two bets a
                # game, each at most MAX_BET: with these constants this is not reached.
                note, best = "；".join(best.reasons), None
            else:
                note = best.quote.label
            calls.append(
                OwnCall(
                    scanned.game,
                    scanned.start,
                    now,
                    kind,
                    polymarket,
                    model,
                    fair,
                    best,
                    note,
                    priced.own.b2b,
                )
            )
    return calls, waiting


def _signed(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f}"


def _plain(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def markdown(
    calls: Sequence[OwnCall],
    earlier: Mapping[str, Mapping[str, Any]],
    *,
    waiting: int = 0,
) -> str:
    """The scan report's section on the paper rule: the new calls."""
    out = [HEADING, ""]
    out.append(
        "**只记录，不是下注建议。** 每场比赛只记一次，按自建模型（不用 DraftKings）挑让分和总分里"
        "扣掉手续费后优势最大的一条；回测没有证明它能赚钱，记下来是为了用新比赛检验。"
    )
    out.append("")
    new_bets = [c for c in calls if c.bet is not None]
    if calls:
        games = len({c.game.slug for c in calls})
        out.append(f"这次新记录 {games} 场，记了 {len(new_bets)} 笔模拟下注：")
        out.append("")
        out.append(
            "| 比赛 | 盘口 | Polymarket | 自建模型 | 公平值 | 模拟买入 | 卖价 | 公平概率 | 金额（美元） |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|")
        for c in calls:
            bet = c.bet
            show = _signed if c.kind == "spread" else _plain
            ask = bet.quote.book.best_ask if bet is not None else None
            out.append(
                f"| {_zh(c.game.away)} @ {_zh(c.game.home)} | {_KIND_ZH[c.kind]} "
                f"| {show(c.polymarket)} | {show(c.model)} | {show(c.fair)} "
                f"| {bet.quote.label if bet is not None else c.note} "
                f"| {'—' if ask is None else f'{ask:.2f}'} "
                f"| {'—' if bet is None or bet.final_prob is None else f'{bet.final_prob:.3f}'} "
                f"| {'—' if bet is None else f'{bet.stake:.2f}'} |"
            )
        out.append("")
        out.append("让分一栏是主队净胜分（正数是主队赢），总分是两队得分合计（含加时的平均）。")
        out.append("")
    else:
        out += ["这次没有新记录的比赛。", ""]
    if waiting:
        out += [
            f"还有 {waiting} 场在窗口里没记录：Polymarket 的主盘这次读不出，或自建模型算不出。",
            "",
        ]
    if earlier:
        out += [f"之前已记录 {len(earlier)} 场（每场只记一次）。", ""]
    out.append(
        "规则：开赛前 36 到 1 小时之间，第一次能读出 Polymarket 让分和总分主盘（只认买卖价差 4 美分以内的报价）、"
        "自建模型也算得出的那次扫描，每场只记这一次。公平值 = Polymarket 主盘 + "
        f"{W_MARGIN:.0%}（让分）或 {W_TOTAL:.0%}（总分）×（自建模型 − Polymarket）；"
        "按它算每条线的公平概率；在中间价 0.30 到 0.70 的线里，比订单簿上的卖价加手续费高 "
        f"{MIN_EDGE:.0%} 以上才记，让分和总分各挑优势最大的一条。金额是八分之一凯利，每笔最多本金的 "
        f"{MAX_BET:.0%}、每场最多 {MAX_GAME:.0%}。事先登记的检验见 docs/preregistration/own-model.md。"
    )
    return "\n".join(out)


def logged_bets(calls: Mapping[str, Mapping[str, Any]], kind: str) -> list[Any]:
    """The calls with a bet, as the first version's paper bets are logged; oldest first."""
    from .store import LoggedBet

    out = []
    for row in calls.values():
        if not row.get("token_id"):
            continue
        shares = float(row["shares"])
        stake = float(row["stake"])
        fair = float(row["fair"])
        out.append(
            LoggedBet(
                token_id=str(row["token_id"]),
                taken_at=datetime.fromisoformat(str(row["taken_at"])),
                game=str(row["game"]),
                kind=kind,
                label=str(row["label"]),
                model_prob=fair,
                market_prob=None,
                final_prob=fair,
                shares=shares,
                stake=stake,
                avg_price=float(row["avg_price"]),
                cost_per_share=stake / shares if shares else 0.0,
                taker_limit=None if row.get("taker_limit") is None else float(row["taker_limit"]),
            )
        )
    return sorted(out, key=lambda bet: (bet.taken_at, bet.game))


def results_markdown(store: Any, tz: tzinfo) -> str | None:
    """The review's section on the paper rule: each bet with its closing price and result."""
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    calls = {kind: store.totals_b_calls(rule) for kind, rule in RULES.items()}
    if not any(calls.values()):
        return None
    out = [REVIEW_HEADING, ""]
    final, closing = _finals(store), _Closing(store)
    for kind, found in calls.items():
        name = _KIND_ZH[kind]
        logged = logged_bets(found, kind)
        called = f"{name}：记录了 {len(found)} 场"
        if not logged:
            out += [f"{called}，还没有模拟下注。", ""]
            continue
        settled = _settle(store, logged, final, closing)
        header = [
            "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
            "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
        ]  # fmt: skip
        out += [f"**{name}**", ""]
        out += _table(header, _bet_rows(settled, tz, held=False))
        out += ["", f"{called}，其中 {len(logged)} 场记了模拟下注。" + _bets_summary(settled), ""]
    return "\n".join(out).rstrip("\n")


# --- the registered check (docs/preregistration/own-model.md) -------------------------

#: The first look takes US game days from the first record to this one ...
LAST_DAY = date(2027, 2, 6)
#: ... moved on by as many days as the first record came after this one.
LATE_START = date(2026, 12, 15)
#: The second look, if the first does not pass: on to the end of the regular season.
SEASON_END = date(2027, 4, 12)
#: The one-sided bar on each kind's slope at each look: 0.5% each, 1% over both.
MIN_T = 2.58
#: Fewest games with a result a kind is judged on.
MIN_GAMES = 200
#: The share of the gap the fair value takes, by kind.
SHARES = {"spread": W_MARGIN, "total": W_TOTAL}


@dataclass(frozen=True)
class CheckRow:
    """One recorded game of one kind: the lines at the record, at the close, and the result."""

    game: str
    start: datetime
    taken_at: datetime
    #: Polymarket's main line at the record: the home margin, or the total with overtime.
    polymarket: float
    #: Our model's, at the same scan.
    model: float
    #: Polymarket's line at the close, read as the review reads it; None if none is on record.
    close: float | None
    #: The final home margin, or the final total, overtime included; None until final.
    result: float | None

    @property
    def gap(self) -> float:
        return self.model - self.polymarket

    @property
    def day(self) -> date:
        from .recordtest import us_day

        return us_day(self.start)


def first_day(store: Any) -> date | None:
    """The US game day of the first game recorded under either rule."""
    from .recordtest import us_day

    starts = [
        datetime.fromisoformat(str(call["start"]))
        for rule in RULES.values()
        for call in store.totals_b_calls(rule).values()
    ]
    return min(us_day(start) for start in starts) if starts else None


def first_look(first: date) -> date:
    """The last US game day of the first look, for records that began on ``first``."""
    return LAST_DAY + timedelta(days=max(0, (first - LATE_START).days))


def check_rows(
    store: Any, kind: str, *, rule: str | None = None, simulations: int = 100_000
) -> list[CheckRow]:
    """Every game recorded under the kind's rule, with its close and result as far as known.

    ``rule`` names another rule whose records are read in place of ours
    (:mod:`nbapoly.playertotals`).

    Polymarket's close is read off the closing prices of its central lines
    against the game's last own scan before tip-off, as the review reads it
    (:func:`nbapoly.review._market_close`). That reading is of regulation; the
    record's total carries our model's overtime, so the close is given the
    same: the record less what the scan that made it read in regulation.
    """
    from .review import _Closing, _finals, _market_close

    calls = store.totals_b_calls(RULES[kind] if rule is None else rule)
    markets: dict[str, list[Market]] = {}
    for market, _terms in store.all_markets():
        if market.game.slug in calls:
            markets.setdefault(market.game.slug, []).append(market)
    closing, final = _Closing(store), _finals(store)
    out = []
    for slug, call in calls.items():
        start = datetime.fromisoformat(str(call["start"]))
        taken_at = datetime.fromisoformat(str(call["taken_at"]))
        polymarket = float(call["polymarket"])
        group = markets.get(slug, [])
        read = [
            anchor
            for anchor in store.anchors(slug)
            if anchor.taken_at <= start
            and anchor.margin_gap is not None
            and anchor.total_gap is not None
        ]
        at_record = next((anchor for anchor in read if anchor.taken_at == taken_at), None)
        close = None
        if read and group and at_record is not None:
            margin, total, _at, _source = _market_close(
                read[-1], group, start, closing, simulations
            )
            if kind == "spread":
                then = at_record.mu_home - at_record.mu_away + at_record.margin_gap
                close = margin + (polymarket - then)
            else:
                then = at_record.mu_home + at_record.mu_away + at_record.total_gap
                close = total + (polymarket - then)
        score = final(group[0].game, start) if group else None
        result = None
        if score is not None:
            result = float(score[0] - score[1]) if kind == "spread" else float(score[0] + score[1])
        out.append(CheckRow(slug, start, taken_at, polymarket, float(call["model"]), close, result))
    return sorted(out, key=lambda row: (row.start, row.game))


def _within(rows: Sequence[CheckRow], first: date, last: date) -> list[CheckRow]:
    return [row for row in rows if first <= row.day <= last]


def results_slope(rows: Sequence[CheckRow]) -> Any:
    """The registered slope: result less Polymarket at the record, on our model less it."""
    from .recordtest import clustered_slope

    used = [row for row in rows if row.result is not None]
    return clustered_slope(
        [row.gap for row in used],
        [row.result - row.polymarket for row in used],  # type: ignore[operator]
        [row.day for row in used],
    )


def movement_slope(rows: Sequence[CheckRow]) -> Any:
    """How far Polymarket's line moved from the record to the close, on our model less it."""
    from .recordtest import clustered_slope

    used = [row for row in rows if row.close is not None]
    return clustered_slope(
        [row.gap for row in used],
        [row.close - row.polymarket for row in used],  # type: ignore[operator]
        [row.day for row in used],
    )


def misses(rows: Sequence[CheckRow], kind: str) -> tuple[int, float, float, float] | None:
    """Games with a result, and the root mean square miss of the fair value, Polymarket and ours."""
    used = [row for row in rows if row.result is not None]
    if not used:
        return None

    def rms(values: Iterable[float]) -> float:
        squares = [v * v for v in values]
        return math.sqrt(sum(squares) / len(squares))

    share = SHARES[kind]
    return (
        len(used),
        rms(r.result - (r.polymarket + share * r.gap) for r in used),  # type: ignore[operator]
        rms(r.result - r.polymarket for r in used),  # type: ignore[operator]
        rms(r.result - r.model for r in used),  # type: ignore[operator]
    )


def _beat_close(settled: Sequence[Any]) -> tuple[int, float, float] | None:
    """Bets with a close, their mean closing price less cost per share, and its clustered error."""
    from .recordtest import us_day

    used = [s for s in settled if s.beat_close is not None and s.start is not None]
    if not used:
        return None
    mean = sum(s.beat_close for s in used) / len(used)
    by_day: dict[date, float] = {}
    for s in used:
        by_day[us_day(s.start)] = by_day.get(us_day(s.start), 0.0) + (s.beat_close - mean)
    g = len(by_day)
    error = float("nan")
    if g >= 2:
        error = math.sqrt(sum(v * v for v in by_day.values()) * g / (g - 1)) / len(used)
    return len(used), mean, error


def _error(value: float, digits: int = 3) -> str:
    """`` ± error``, or nothing when there is too little to work it out."""
    return "" if math.isnan(value) else f" ± {value:.{digits}f}"


#: The check's side items, in the registered check and in each stretch of it.
_EXTRAS_HEADER = [
    "| 盘口 | 收盘 − 记录时，对 自建模型 − 记录时（斜率） | 公平值离赛果 | Polymarket 记录时离赛果 "
    "| 自建模型离赛果 |",
    "|---|---|---|---|---|",
]


def check_inputs(
    store: Any, *, simulations: int = 100_000
) -> dict[str, tuple[list[CheckRow], list[Any]]]:
    """By kind: every recorded game with its close and result (:func:`check_rows`), and the
    kind's paper bets, settled as the review settles them."""
    from .review import _Closing, _finals, _settle

    final, closing = _finals(store), _Closing(store)
    out = {}
    for kind, rule in RULES.items():
        rows = check_rows(store, kind, simulations=simulations)
        logged = logged_bets(store.totals_b_calls(rule), kind)
        out[kind] = (rows, _settle(store, logged, final, closing) if logged else [])
    return out


def _in_days(settled: Sequence[Any], first: date, last: date) -> list[Any]:
    """The settled bets on games of US days first to last."""
    from .recordtest import us_day

    return [s for s in settled if s.start is not None and first <= us_day(s.start) <= last]


def _extra_row(name: str, rows: Sequence[CheckRow], kind: str) -> str:
    """One kind's side items: Polymarket's move to the close, and how far each line missed."""
    moved = movement_slope(rows)
    missed = misses(rows, kind)
    moved_text = (
        "—" if moved is None else f"{moved.slope:+.3f} ± {moved.error:.3f}（{moved.games} 场）"
    )
    if missed is None:
        return f"| {name} | {moved_text} | — | — | — |"
    _games, fair, polymarket, model = missed
    return f"| {name} | {moved_text} | {fair:.2f} 分 | {polymarket:.2f} 分 | {model:.2f} 分 |"


def _paper_item(name: str, settled: Sequence[Any], first: date, last: date) -> str:
    """One kind's paper bets, as the check reports them."""
    from .recordtest import paper_result

    if not settled:
        return f"{name}：没有模拟下注。"
    result = paper_result(settled, first, last)
    line = f"{name}：{len(settled)} 笔"
    if result.settled:
        line += (
            f"，已结算 {result.settled} 笔，投入 {result.staked:.2f} 美元，盈亏 {result.profit:+.2f} 美元，"
            f"每投 1 美元 {result.per_dollar:+.3f}{_error(result.error)}"
        )
    beat = _beat_close(settled)
    if beat is not None:
        count, mean, error = beat
        line += (
            f"；有收盘价的 {count} 笔，收盘价减每份成本平均 {100 * mean:+.1f}"
            f"{_error(100 * error, 1)} 点"
        )
    return line + "。"


def check_markdown(
    store: Any,
    first: date,
    last: date,
    *,
    simulations: int = 100_000,
    inputs: Mapping[str, tuple[list[CheckRow], list[Any]]] | None = None,
) -> str:
    """The registered check (docs/preregistration/own-model.md), as it stands, for US days first to last.

    ``inputs`` are :func:`check_inputs`, when they have been worked out already.
    """
    if inputs is None:
        inputs = check_inputs(store, simulations=simulations)
    second = last > first_look(first)
    out = [
        "# 自建模型：事先登记的检验",
        "",
        f"比赛日 {first} 到 {last}（美国日期）。按 `docs/preregistration/own-model.md`：让分和总分各判一次，"
        "赛果 − 记录时的 Polymarket 主盘，对 自建模型 − 记录时的 Polymarket 主盘 做最小二乘（带常数），"
        f"斜率除以标准误差（同一比赛日的比赛算一组）不小于 {MIN_T} 才达标。"
        + ("这是第二次（常规赛结束后）。" if second else "这是第一次。"),
        "",
        "| 盘口 | 记录的比赛 | 有赛果 | 比赛日 | 斜率 ± 标准误差 | t（要 ≥ 2.58） | 结论 |",
        "|---|---|---|---|---|---|---|",
    ]
    notes: list[str] = []
    extras = ["", "**附带（不参与结论）**", "", *_EXTRAS_HEADER]
    paper: list[str] = []
    for kind in RULES:
        name = _KIND_ZH[kind]
        rows = _within(inputs[kind][0], first, last)
        slope = results_slope(rows)
        with_result = sum(1 for row in rows if row.result is not None)
        if slope is None:
            out.append(f"| {name} | {len(rows)} | {with_result} | — | — | — | 数据不够 |")
        else:
            verdict = "达标" if slope.t >= MIN_T else "不达标"
            if with_result < MIN_GAMES:
                verdict = "场次不够"
                notes.append(
                    f"{name}有赛果的不到 {MIN_GAMES} 场："
                    + (
                        "按登记，判“没法检验”。"
                        if second
                        else f"按登记，等常规赛结束（{SEASON_END}）再判。"
                    )
                )
            out.append(
                f"| {name} | {len(rows)} | {with_result} | {slope.days} "
                f"| {slope.slope:+.3f} ± {slope.error:.3f} | {slope.t:+.2f} | {verdict} |"
            )
        extras.append(_extra_row(name, rows, kind))
        paper.append(_paper_item(name, _in_days(inputs[kind][1], first, last), first, last))
    out += [""] + notes if notes else []
    out += extras
    out += [
        "",
        f"公平值 = 记录时的 Polymarket 主盘 + 让分 {W_MARGIN:.0%}、总分 {W_TOTAL:.0%} ×"
        "（自建模型 − Polymarket）。离赛果多远是均方根，单位是分。",
    ]
    out += ["", "模拟盘（只记录，按卖价）：" + "".join(paper)]
    return "\n".join(out)


def split_markdown(
    inputs: Mapping[str, tuple[list[CheckRow], list[Any]]],
    first: date,
    last: date,
    *,
    changes: Sequence[Any] | None = None,
) -> str:
    """The check once more for each stretch of recording time between the player model's
    changes (:data:`nbapoly.recordtest.CHANGES`): the same numbers, not judged and not part
    of the conclusion (own-model.md, the side items and the change log of 2026-12-14).

    A record and its bet are put in the stretch of the scan that made them.
    """
    from .recordtest import CHANGES, split_intro, stretches

    changes = CHANGES if changes is None else changes
    out = split_intro(changes)
    for stretch in stretches(changes):
        out += ["", f"### {stretch.title}", ""]
        main = [
            "| 盘口 | 记录的比赛 | 有赛果 | 比赛日 | 主检验的量：斜率 ± 标准误差 | t |",
            "|---|---|---|---|---|---|",
        ]
        extras = list(_EXTRAS_HEADER)
        paper = []
        recorded = 0
        for kind in RULES:
            name = _KIND_ZH[kind]
            rows, settled = inputs[kind]
            part = [row for row in _within(rows, first, last) if stretch.holds(row.taken_at)]
            bets = [s for s in _in_days(settled, first, last) if stretch.holds(s.bet.taken_at)]
            recorded += len(part) + len(bets)
            slope = results_slope(part)
            with_result = sum(1 for row in part if row.result is not None)
            cells = (
                "— | — | —"
                if slope is None
                else f"{slope.days} | {slope.slope:+.3f} ± {slope.error:.3f} | {slope.t:+.2f}"
            )
            main.append(f"| {name} | {len(part)} | {with_result} | {cells} |")
            extras.append(_extra_row(name, part, kind))
            paper.append(_paper_item(name, bets, first, last))
        if not recorded:
            out.append("这段时间没有记录的比赛。")
            continue
        out += [*main, "", *extras, "", "模拟盘（只记录，按卖价）：" + "".join(paper)]
    return "\n".join(out)
