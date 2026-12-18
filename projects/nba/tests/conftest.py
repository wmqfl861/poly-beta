"""Shared fixtures. The payloads behind them are in ``samples.py``."""

import pytest
from samples import (
    SPREAD_AWAY,
    SPREAD_HOME,
    SUNS_ROCKETS_OVER_BOOK,
    TEAM_TOTAL_AWAY,
    TEAM_TOTAL_HOME,
    TOTAL,
)

from nbapoly import OrderBook


@pytest.fixture
def over_book() -> OrderBook:
    return OrderBook.from_clob(SUNS_ROCKETS_OVER_BOOK)


# Each test gets its own copy of a market object, so it can change fields freely.


@pytest.fixture
def spread_away() -> dict:
    return dict(SPREAD_AWAY)


@pytest.fixture
def spread_home() -> dict:
    return dict(SPREAD_HOME)


@pytest.fixture
def total() -> dict:
    return dict(TOTAL)


@pytest.fixture
def team_total_away() -> dict:
    return dict(TEAM_TOTAL_AWAY)


@pytest.fixture
def team_total_home() -> dict:
    return dict(TEAM_TOTAL_HOME)
