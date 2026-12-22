"""Small shared type aliases."""

from typing import Literal

#: Which side of the game something refers to.
Team = Literal["home", "away"]

#: The three market types this tool prices.
MarketKind = Literal["spread", "total", "team_total"]

#: Direction of a totals outcome.
Direction = Literal["over", "under"]
