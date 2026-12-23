"""Rules of Polymarket that do not depend on the sport, in one place.

Six projects each had their own copy of these and the copies had drifted apart: what a
postponed game pays, whether a closing price is before or after the fee, what an empty
side of a book means. New code uses these; ``tests/test_shared_rules.py`` holds the
older projects to them.
"""

from .book import Book, Fill
from .fees import FREE, SPORTS, Fee
from .payout import market_payouts, score_payout
from .polymarket import Client, Refused, Unavailable

__all__ = [
    "FREE",
    "SPORTS",
    "Book",
    "Client",
    "Fee",
    "Fill",
    "Refused",
    "Unavailable",
    "market_payouts",
    "score_payout",
]
