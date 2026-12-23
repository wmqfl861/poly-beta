"""Ten soccer leagues on Polymarket, priced from Polymarket's own main markets.

The five older projects each built a model of their own from results, line-ups and news,
and none of them showed that it knows something the price does not. This one starts from
the price: the 1X2, total goals and both teams to score markets are the ones people trade,
so they say what the match looks like; one score distribution that fits them then says what
the thinner markets of the same match (team totals, spreads, halves, first to score, exact
scores) should cost. A bet is a disagreement between Polymarket's own markets.
"""

#: The rules in ``rules.py``, the model in ``model.py`` and the way of closing and settling
#: together. Everything recorded carries it, and a report counts one version only: any
#: change that could alter a price, a bet or its settlement gets a new one.
VERSION = "anchor-3"
