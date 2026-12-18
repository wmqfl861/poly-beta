"""Turn a model probability and an order book into a recommendation.

A bet is recommended only when the final probability still beats the all-in
cost of the shares that can really be bought, by a set margin. Everything else
is an explicit pass with the reason attached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, Literal

from .fees import FeeSchedule, SPORTS
from .orderbook import EPS, Fill, OrderBook
from .sizing import blend_with_market, stake_fraction
from .types import MarketKind

#: Usual price step. Polymarket quotes most sports markets in whole cents and
#: switches to tenths of a cent where a price sits near 0 or 1; every market
#: states its own step, which is what ``Quote.tick`` carries.
TICK = 0.01

#: Polymarket's smallest order, in shares.
MIN_ORDER_SHARES = 5.0


@dataclass(frozen=True)
class Settings:
    """Risk and filtering parameters. All fractions are of ``bankroll``."""

    bankroll: float = 1000.0
    #: Share of the full Kelly stake to actually place.
    kelly_multiplier: float = 0.25
    #: Cap on one bet.
    max_bet_fraction: float = 0.02
    #: Cap on all bets of one game together. Its markets are highly correlated.
    max_game_fraction: float = 0.04
    #: Minimum edge, in probability, that every share bought must clear.
    min_edge: float = 0.03
    #: Widest bid-ask spread still considered a real market.
    max_spread: float = 0.04
    #: Larger gaps between model and market are treated as missing information.
    #: Near even odds, 0.20 is about 7 points of spread.
    max_disagreement: float = 0.20
    #: Weight of the model against the market price. Provisional until backtested.
    #: With 0.5 and min_edge 0.03, a taker bet near even odds needs the model
    #: to sit roughly 10 points of probability (about 3 points of spread) away
    #: from the market, so most games are a pass.
    model_weight: float = 0.5
    #: Polymarket's minimum order size, in shares.
    min_shares: float = MIN_ORDER_SHARES

    def __post_init__(self) -> None:
        if self.bankroll <= 0:
            raise ValueError("bankroll must be positive")
        if self.min_edge < 0:
            raise ValueError("min_edge must be >= 0")
        if self.max_game_fraction < self.max_bet_fraction:
            raise ValueError("max_game_fraction must be at least max_bet_fraction")


@dataclass(frozen=True)
class Quote:
    """One outcome that can be bought, with its current order book."""

    game: str  # shared by every market of the same game, e.g. "nba-lal-okc-2026-12-06"
    kind: MarketKind
    label: str  # what is being bought, e.g. "湖人 -2.5" or "全场大 220.5"
    book: OrderBook
    fees: FeeSchedule = SPORTS
    tick: float = TICK
    #: The outcome's token on Polymarket, by which a bet can be looked up and
    #: settled later; empty for a quote not made from a market.
    token_id: str = ""

    def __post_init__(self) -> None:
        if not 0.0 < self.tick <= 0.1:
            raise ValueError(f"tick must be between 0 and 0.1, got {self.tick}")


@dataclass(frozen=True)
class Recommendation:
    quote: Quote
    action: Literal["bet", "pass"]
    #: Why this is a pass; empty for a bet.
    reasons: tuple[str, ...]
    model_prob: float
    #: Midpoint of the best bid and ask; None when one side of the book is empty.
    market_prob: float | None
    #: Model shrunk toward the market; None when there is no market price.
    final_prob: float | None
    #: Highest ask worth taking, fee included; None when no price qualifies.
    taker_limit: float | None
    #: Highest resting bid worth posting (makers pay no fee); None when none qualifies.
    maker_limit: float | None
    shares: float = 0.0
    stake: float = 0.0  # USDC, fees included
    avg_price: float | None = None
    cost_per_share: float | None = None

    @property
    def edge(self) -> float | None:
        """Final probability minus all-in cost per share, for a bet."""
        if self.final_prob is None or self.cost_per_share is None:
            return None
        return self.final_prob - self.cost_per_share

    def entry_cost(self, shares: float = MIN_ORDER_SHARES) -> float | None:
        """All-in cost per share of buying ``shares`` now; None if the book cannot fill them."""
        fill = self.quote.book.buy(shares=shares, fees=self.quote.fees)
        if fill.shares < shares - EPS:
            return None
        return fill.cost_per_share

    @property
    def raw_edge(self) -> float | None:
        """Model probability minus the all-in cost of the smallest order that can be placed.

        Unlike ``edge`` this is before the model is shrunk toward the market
        price, and it exists for passes too, however wide the book. It shows
        where a market is most out of line with the model. A few shares left
        at a stale price do not count: the cost is that of a whole minimum
        order.
        """
        cost = self.entry_cost()
        return None if cost is None else self.model_prob - cost


def format_price(price: float, tick: float = TICK) -> str:
    """Price as text, with as many decimals as the market's tick needs."""
    return f"{price:.3f}" if tick < TICK - EPS else f"{price:.2f}"


def taker_limit_price(
    prob: float, min_edge: float, fees: FeeSchedule, tick: float = TICK
) -> float | None:
    """Highest price on the tick grid whose all-in cost still leaves ``min_edge``."""
    best: float | None = None
    for step in range(1, _steps(tick)):
        price = round(step * tick, 9)
        if prob - fees.cost_per_share(price) >= min_edge - EPS:
            best = price
        else:
            # With the documented schedule the all-in cost rises with price, so
            # no higher tick can qualify once one fails.
            break
    return best


def maker_limit_price(prob: float, min_edge: float, tick: float = TICK) -> float | None:
    """Highest price on the tick grid to rest a bid at; a filled maker order pays no fee."""
    step = math.floor((prob - min_edge) / tick + EPS)
    if step < 1:
        return None
    return round(min(step, _steps(tick) - 1) * tick, 9)


def _steps(tick: float) -> int:
    """Number of ticks between 0 and 1."""
    return round(1.0 / tick)


def evaluate(
    quote: Quote,
    model_prob: float,
    settings: Settings = Settings(),
    *,
    tradable: bool = True,
) -> Recommendation:
    """Decide whether to buy ``quote`` given the model's win probability.

    ``tradable`` is False when the market is not accepting orders; the result
    is then a pass that still reports the probabilities and limit prices.
    """
    if not 0.0 <= model_prob <= 1.0:
        raise ValueError(f"model_prob must be between 0 and 1, got {model_prob}")
    book = quote.book
    market_prob = book.mid

    def passed(*reasons: str, final: float | None = None) -> Recommendation:
        return Recommendation(
            quote=quote,
            action="pass",
            reasons=reasons,
            model_prob=model_prob,
            market_prob=market_prob,
            final_prob=final,
            taker_limit=None
            if final is None
            else taker_limit_price(final, settings.min_edge, quote.fees, quote.tick),
            maker_limit=None
            if final is None
            else maker_limit_price(final, settings.min_edge, quote.tick),
        )

    if market_prob is None:
        return passed("订单簿缺少买单或卖单，没有可参考的市场价")

    final = blend_with_market(model_prob, market_prob, settings.model_weight)

    if not tradable:
        return passed("盘口暂停接单", final=final)
    if book.spread is not None and book.spread > settings.max_spread + EPS:
        return passed(
            f"买卖价差 {book.spread * 100:.0f} 美分，超过上限 {settings.max_spread * 100:.0f} 美分",
            final=final,
        )
    if abs(model_prob - market_prob) > settings.max_disagreement + EPS:
        return passed(
            f"模型概率 {model_prob:.1%} 与市场价 {market_prob:.1%} 相差过大，可能是模型漏了信息",
            final=final,
        )

    limit = taker_limit_price(final, settings.min_edge, quote.fees, quote.tick)
    if limit is None or book.best_ask is None or book.best_ask > limit + EPS:
        return passed(
            f"卖一价 {format_price(book.best_ask, quote.tick)} 高于最高买入价"
            + (
                f" {format_price(limit, quote.tick)}"
                if limit is not None
                else "，没有价位能留出足够优势"
            ),
            final=final,
        )

    fill = _sized_fill(book, final, limit, quote.fees, settings)
    if fill.shares < settings.min_shares - EPS:
        return passed(f"可成交数量不足 {settings.min_shares:.0f} 份", final=final)

    return Recommendation(
        quote=quote,
        action="bet",
        reasons=(),
        model_prob=model_prob,
        market_prob=market_prob,
        final_prob=final,
        taker_limit=limit,
        maker_limit=maker_limit_price(final, settings.min_edge, quote.tick),
        shares=fill.shares,
        stake=fill.cost,
        avg_price=fill.avg_price,
        cost_per_share=fill.cost_per_share,
    )


def _sized_fill(
    book: OrderBook, prob: float, limit: float, fees: FeeSchedule, settings: Settings
) -> Fill:
    """Buy up to the Kelly-sized budget without paying above ``limit``.

    The Kelly fraction depends on the cost, and the cost depends on how deep
    the order reaches into the book. Sizing at the best ask and then re-sizing
    at the average cost actually paid keeps the stake from exceeding what the
    realised price justifies.
    """

    def budget_at(cost: float) -> float:
        return settings.bankroll * stake_fraction(
            prob,
            cost,
            kelly_multiplier=settings.kelly_multiplier,
            max_fraction=settings.max_bet_fraction,
        )

    assert book.best_ask is not None
    fill = book.buy(
        budget=budget_at(fees.cost_per_share(book.best_ask)), limit_price=limit, fees=fees
    )
    for _ in range(8):
        if fill.cost_per_share is None:
            break
        allowed = budget_at(fill.cost_per_share)
        if fill.cost <= allowed + 1e-6:
            break
        fill = book.buy(budget=allowed, limit_price=limit, fees=fees)
    return fill


def apply_game_cap(
    recommendations: Iterable[Recommendation], settings: Settings = Settings()
) -> list[Recommendation]:
    """Scale down the bets of any game whose combined stake exceeds the cap.

    A game's spread, total and team totals move together, so several bets on
    one game are closer to one large bet than to independent small ones. Each
    over-cap game has its stakes cut by the same proportion; the average price
    is kept, which is conservative because a smaller order fills no worse.
    """
    recs = list(recommendations)
    cap = settings.bankroll * settings.max_game_fraction
    staked: dict[str, float] = {}
    for rec in recs:
        if rec.action == "bet":
            staked[rec.quote.game] = staked.get(rec.quote.game, 0.0) + rec.stake

    out: list[Recommendation] = []
    for rec in recs:
        total = staked.get(rec.quote.game, 0.0)
        if rec.action != "bet" or total <= cap + 1e-6:
            out.append(rec)
            continue
        scale = cap / total
        shares = rec.shares * scale
        if shares < settings.min_shares - EPS:
            out.append(
                replace(
                    rec,
                    action="pass",
                    reasons=("同场比赛合计仓位超限，按比例缩减后不足最小下单量",),
                    shares=0.0,
                    stake=0.0,
                    avg_price=None,
                    cost_per_share=None,
                )
            )
        else:
            out.append(replace(rec, shares=shares, stake=rec.stake * scale))
    return out
