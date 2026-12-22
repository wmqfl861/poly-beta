"""离线示例：从"预期比分"一路算到"推荐表"，不需要联网。

在仓库根目录运行：

    PYTHONPATH=src python examples/offline_demo.py

注意：这里的比赛、球队评分和订单簿全部是编出来的，只为演示各个环节怎么衔接，
不是对任何真实比赛的预测。真实使用时预期比分来自博彩公司的盘口（见 scan.py），
而不是像这里一样直接给定。
"""

from __future__ import annotations

import json

from nbapoly import (
    Level,
    OrderBook,
    ScoreModel,
    Settings,
    apply_game_cap,
    evaluate_market,
    parse_markets,
    simulate,
    to_markdown,
)

GAME = "nba-aaa-bbb-2026-01-01"  # 虚构比赛：客队 AAA 对主队 BBB

FEES = {
    "feesEnabled": True,
    "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True, "rebateRate": 0.15},
    "acceptingOrders": True,
    "orderMinSize": 5,
    "gameStartTime": "2026-01-02 00:00:00+00",
}


def market(slug: str, kind: str, question: str, line: float, outcomes: list[str]) -> dict:
    """A market object shaped like the Gamma API's, with made-up token ids."""
    return {
        "slug": f"{GAME}-{slug}",
        "sportsMarketType": kind,
        "question": question,
        "line": line,
        "outcomes": json.dumps(outcomes, ensure_ascii=False),
        "clobTokenIds": json.dumps([f"{slug}/0", f"{slug}/1"]),
        **FEES,
    }


def book(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> OrderBook:
    return OrderBook(
        bids=[Level(price, size) for price, size in bids],
        asks=[Level(price, size) for price, size in asks],
    )


def mirrored(first: OrderBook) -> OrderBook:
    """The other outcome's book: a bid for one side at p is an ask for the other at 1 - p."""
    return OrderBook(
        bids=[Level(round(1 - lv.price, 2), lv.size) for lv in first.asks],
        asks=[Level(round(1 - lv.price, 2), lv.size) for lv in first.bids],
    )


OVER_UNDER = ["Over", "Under"]
RAW_MARKETS = [
    market("spread-home-3pt5", "spreads", "Spread: 主队 (-3.5)", -3.5, ["主队", "客队"]),
    market("total-220pt5", "totals", "客队 vs. 主队: O/U 220.5", 220.5, OVER_UNDER),
    market("team-total-bbb-111pt5", "team_totals", "主队 Team Total: O/U 111.5", 111.5, OVER_UNDER),
    market("team-total-aaa-108pt5", "team_totals", "客队 Team Total: O/U 108.5", 108.5, OVER_UNDER),
]

# 每个盘口第一个结果的订单簿（价格, 份数）；让分和全场大小分很深，单队大小分很浅。
FIRST_OUTCOME_BOOKS = {
    "spread-home-3pt5": book(bids=[(0.49, 4200), (0.48, 3900)], asks=[(0.50, 3600), (0.51, 4100)]),
    "total-220pt5": book(bids=[(0.51, 3400), (0.50, 4000)], asks=[(0.52, 3200), (0.53, 3800)]),
    "team-total-bbb-111pt5": book(
        bids=[(0.48, 60), (0.47, 150)], asks=[(0.50, 20), (0.51, 120), (0.53, 200)]
    ),
    "team-total-aaa-108pt5": book(bids=[(0.47, 80)], asks=[(0.50, 45), (0.52, 150)]),
}


def main() -> None:
    # 1. 预期比分。这里的评分是编的，而且故意让模型比盘口多看 6 分，好让表里有下注可看。
    model = ScoreModel.from_efficiency(
        pace=100.0,  # 每队回合数
        off_home=116.0,  # 主队每百回合得分
        def_home=113.5,  # 主队每百回合失分
        off_away=113.0,
        def_away=112.0,
        league_avg=114.0,
        home_edge=2.0,  # 主场优势，折合分差
    )
    print(f"模型预期比分：主队 {model.mu_home:.1f}，客队 {model.mu_away:.1f}")
    print(
        f"预期分差 {model.mu_home - model.mu_away:+.1f}（盘口 -3.5），"
        f"预期总分 {model.mu_home + model.mu_away:.1f}（盘口 220.5）\n"
    )

    # 2. 模拟 20 万场比赛。同一批模拟结果给所有盘口定价，所以各盘口的概率互相一致。
    sample = simulate(model, n=200_000, seed=0)

    # 3. 读盘口和订单簿。
    markets, skipped = parse_markets(RAW_MARKETS)
    assert not skipped, skipped
    books: dict[str, OrderBook] = {}
    for parsed in markets:
        first, second = parsed.outcomes
        books[first.token_id] = FIRST_OUTCOME_BOOKS[parsed.slug.removeprefix(GAME + "-")]
        books[second.token_id] = mirrored(books[first.token_id])

    # 4. 每个结果给出下注或不下注，再套上同场比赛的总仓位上限。
    settings = Settings(bankroll=1000.0)
    recommendations = [
        rec for parsed in markets for rec in evaluate_market(sample, parsed, books, settings)
    ]
    recommendations = apply_game_cap(recommendations, settings)

    print(to_markdown(recommendations))
    staked = sum(rec.stake for rec in recommendations)
    print(f"\n本金 {settings.bankroll:.0f} USDC，本场合计下注 {staked:.2f} USDC。")


if __name__ == "__main__":
    main()
