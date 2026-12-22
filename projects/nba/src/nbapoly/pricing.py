"""Join the pieces: price Polymarket outcomes off one simulated score sample."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from .orderbook import OrderBook
from .polymarket import Market, Outcome
from .recommend import Quote, Recommendation, Settings, evaluate
from .scoredist import OutcomeProb, ScoreSample

_EMPTY_BOOK = OrderBook(bids=(), asks=())


def outcome_probability(sample: ScoreSample, outcome: Outcome) -> OutcomeProb:
    """Model probability that ``outcome`` wins, read off the simulated scores."""
    if outcome.kind == "spread":
        if outcome.team is None:
            raise ValueError("a spread outcome needs a team")
        return sample.cover(outcome.team, outcome.line)
    if outcome.direction not in ("over", "under"):
        raise ValueError(f"a {outcome.kind} outcome needs a direction")
    over = outcome.direction == "over"
    if outcome.kind == "total":
        return sample.total_over(outcome.line) if over else sample.total_under(outcome.line)
    if outcome.kind == "team_total":
        if outcome.team is None:
            raise ValueError("a team-total outcome needs a team")
        if over:
            return sample.team_total_over(outcome.team, outcome.line)
        return sample.team_total_under(outcome.team, outcome.line)
    raise ValueError(f"unknown market kind {outcome.kind!r}")


def evaluate_market(
    sample: ScoreSample | Sequence[ScoreSample],
    market: Market,
    books: Mapping[str, OrderBook],
    settings: Settings = Settings(),
) -> list[Recommendation]:
    """Evaluate both outcomes of ``market``.

    ``books`` maps token id to that token's order book. An outcome whose book
    is missing comes back as a pass, not an error.

    Given several samples, each a different view of the same game, an outcome
    is priced at the lowest probability any of them gives it. Buying is then
    recommended only when every view agrees it is cheap; the two outcomes of a
    market no longer add up to 1, the gap being the disagreement.
    """
    samples = [sample] if isinstance(sample, ScoreSample) else list(sample)
    if not samples:
        raise ValueError("at least one score sample is needed")
    settings = replace(settings, min_shares=max(settings.min_shares, market.min_shares))
    recommendations = []
    for outcome in market.outcomes:
        quote = Quote(
            game=market.game.slug,
            kind=market.kind,
            label=outcome.label,
            book=books.get(outcome.token_id, _EMPTY_BOOK),
            fees=market.fees,
            tick=market.tick,
            token_id=outcome.token_id,
        )
        prob = min(outcome_probability(view, outcome).win for view in samples)
        recommendations.append(evaluate(quote, prob, settings, tradable=market.accepting_orders))
    return recommendations
