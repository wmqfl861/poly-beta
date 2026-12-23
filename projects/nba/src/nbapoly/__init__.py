"""Fair prices and bet sizing for NBA spread, total and team-total markets on Polymarket."""

try:
    import polybeta  # noqa: F401  (the shared rules; there when installed or run by ``poly``)
except ModuleNotFoundError:  # run from this folder without installing: find them in the repository
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[4] / "src"))

from .availability import Standing, standing
from .backtest import Backtest, PlayerCheck, run_backtest
from .changes import GameChange, StatusChange, compare
from .espn import BookLine, EspnClient, EspnGame, Injury, NewsItem
from .fees import NO_FEE, SPORTS, FeeSchedule
from .http import BlockedHost, HttpError, JsonClient
from .news import Headline, headlines, topic
from .orderbook import Fill, Level, OrderBook
from .players import Absence, PlayerForm, PlayerSettings, Rotations, team_absences
from .polymarket import Game, Market, Outcome, UnsupportedMarket, parse_market, parse_markets
from .polymarket_client import PolymarketClient
from .pricing import evaluate_market, outcome_probability
from .recommend import Quote, Recommendation, Settings, apply_game_cap, evaluate
from .ratings import Ratings, RatingSettings, walk_forward
from .replay import replay, rotations_before
from .review import Review, review
from .report import backtest_markdown, lines_markdown, main_lines, scan_markdown, to_markdown
from .scan import GameScan, Scan, scan
from .scoredist import OutcomeProb, ScoreModel, ScoreSample, implied_by_lines, simulate
from .sizing import blend_with_market, kelly_fraction, stake_fraction
from .snapshot import Snapshot, take_snapshot
from .store import Store

__version__ = "0.1.0"

__all__ = [
    "Standing",
    "standing",
    "Backtest",
    "PlayerCheck",
    "run_backtest",
    "GameChange",
    "StatusChange",
    "compare",
    "Absence",
    "PlayerForm",
    "PlayerSettings",
    "Rotations",
    "team_absences",
    "backtest_markdown",
    "BookLine",
    "EspnClient",
    "EspnGame",
    "Injury",
    "NewsItem",
    "Headline",
    "headlines",
    "topic",
    "Ratings",
    "RatingSettings",
    "walk_forward",
    "implied_by_lines",
    "NO_FEE",
    "SPORTS",
    "FeeSchedule",
    "BlockedHost",
    "HttpError",
    "JsonClient",
    "PolymarketClient",
    "Snapshot",
    "take_snapshot",
    "Store",
    "lines_markdown",
    "main_lines",
    "scan_markdown",
    "GameScan",
    "Scan",
    "scan",
    "replay",
    "rotations_before",
    "Review",
    "review",
    "Fill",
    "Level",
    "OrderBook",
    "Game",
    "Market",
    "Outcome",
    "UnsupportedMarket",
    "parse_market",
    "parse_markets",
    "evaluate_market",
    "outcome_probability",
    "Quote",
    "Recommendation",
    "Settings",
    "apply_game_cap",
    "evaluate",
    "to_markdown",
    "OutcomeProb",
    "ScoreModel",
    "ScoreSample",
    "simulate",
    "blend_with_market",
    "kelly_fraction",
    "stake_fraction",
]
