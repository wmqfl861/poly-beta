"""Check Polymarket's NBA lines of the last few days against a sportsbook and the results.

Three questions, asked of games that are over:

1. Do the markets read correctly? Every closed spread, total and team-total
   market should parse, and the way it resolved should agree with the final
   score on record.
2. Where do Polymarket's central lines sit, in points, relative to the
   sportsbook's closing line at set times before tip-off?
3. Away from the centre, are Polymarket's prices those of the score
   distribution this package prices with?

And one asked of the database alone (``calibrate``): do final scores stray
from the closing line as often as the simulated ones do?

Usage::

    python scripts/market_check.py fetch --days 7
    python scripts/market_check.py report --db data/nbapoly.sqlite
    python scripts/market_check.py calibrate --db data/nbapoly.sqlite

``fetch`` keeps what it downloads under ``data/market_check`` and picks up
where it stopped. Price history comes one market at a time: a week of games is
about 4,000 requests and a quarter of an hour. ``report`` needs the games in
the database with their closing lines (``python -m nbapoly ingest``).

Two limits of the data. The sportsbook line on record is the last one seen,
without its prices, so fair values assume both sides at even odds. And the
price history is the middle of the book (``PolymarketClient.price_history``
says how that was checked), here one point every ten minutes: a market nobody
ever traded often has a wide book or a one-sided one, whose middle means
nothing, which is why everything said about prices here is restricted to
markets with volume, and why none of it says what a taker could have bought at.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist, median
from typing import Any, Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

from nbapoly.espn import EspnGame
from nbapoly.http import HttpError, JsonClient
from nbapoly.polymarket import Market, UnsupportedMarket, came_true, parse_market
from nbapoly.polymarket_client import GAMMA_URL, MAX_PRICES_SPAN, NBA_TAG_ID, token_prices
from nbapoly.pricing import outcome_probability
from nbapoly.scan import MAX_START_GAP
from nbapoly.scoredist import implied_by_lines, simulate
from nbapoly.store import Store

EASTERN = ZoneInfo("America/New_York")
MARKET_TYPES = ("spreads", "totals", "team_totals")
KINDS = ("spread", "total", "team_total")
KIND_NAMES = {"spread": "让分", "total": "全场大小分", "team_total": "单队大小分"}

#: Minutes before tip-off at which prices are read.
LEADS = (5, 30, 60, 180, 360)
#: A price older than this at the moment it is read is not a price.
MAX_AGE = timedelta(minutes=30)
#: Prices that say where the middle of a distribution is.
CENTRAL = (0.30, 0.70)

_Z = NormalDist().inv_cdf


# --- fetching ------------------------------------------------------------------------


def fetch(
    days: int,
    cache: Path,
    *,
    http: JsonClient | None = None,
    pause: float = 0.08,
    today: date | None = None,
) -> None:
    """Download closed markets of the last ``days`` days and their price history.

    Days are counted back from ``today`` as the United States counts it, the
    way Polymarket dates its games.
    """
    http = http or JsonClient()
    cache.mkdir(parents=True, exist_ok=True)
    today = today or datetime.now(EASTERN).date()
    oldest = (today - timedelta(days=days)).isoformat()
    markets = _read(cache / "markets.json", {})
    for market_type in MARKET_TYPES:
        kept = rejected = offset = 0
        while True:
            page = http.get(
                f"{GAMMA_URL}/markets",
                {
                    "tag_id": NBA_TAG_ID,
                    "sports_market_types": market_type,
                    "closed": "true",
                    "order": "id",
                    "ascending": "false",
                    "limit": 100,
                    "offset": offset,
                },
            )
            if not page:
                break
            offset += len(page)
            dates = []
            for raw in page:
                try:
                    market = parse_market(raw)
                except UnsupportedMarket:
                    rejected += 1
                    continue
                dates.append(market.game.date)
                if market.game.date >= oldest:
                    markets[market.slug] = raw
                    kept += 1
            # Newest first: a page with nothing recent enough is the end.
            if dates and max(dates) < oldest:
                break
        print(f"{market_type}: {kept} markets since {oldest}, {rejected} unreadable")
    _write(cache / "markets.json", markets)

    history = _read(cache / "history.json", {})
    wanted: dict[str, datetime] = {}
    for raw in markets.values():
        market = parse_market(raw)
        # Two days on from the game's date is past tip-off anywhere in the country.
        day = datetime.fromisoformat(market.game.date).replace(tzinfo=timezone.utc)
        wanted[market.outcomes[0].token_id] = day + timedelta(days=2)
    missing = [token for token in wanted if token not in history]
    print(f"price history: {len(wanted) - len(missing)} on hand, {len(missing)} to fetch")
    failed = 0
    for done, token in enumerate(missing, start=1):
        try:
            points = token_prices(
                http, token, wanted[token] - MAX_PRICES_SPAN, wanted[token], bucket_seconds=600
            )
        except HttpError as exc:
            failed += 1
            print(f"  failed for {token}: {exc}", file=sys.stderr)
            if failed > 20:
                _write(cache / "history.json", history)
                raise SystemExit(
                    "too many failures, stopping; run again to pick up from here"
                ) from exc
            continue
        history[token] = [[int(moment.timestamp()), price] for moment, price in points]
        if done % 200 == 0:
            _write(cache / "history.json", history)
            print(f"  {done} of {len(missing)}", flush=True)
        time.sleep(pause)
    _write(cache / "history.json", history)
    print(f"done: {len(markets)} markets, {len(history)} price histories, {failed} failed")


def _read(path: Path, default: Any) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value))


# --- one row per market --------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """A closed market, read through its first outcome."""

    game: str
    kind: str
    team: str | None
    #: The sportsbook-anchored probability of the first outcome.
    fair: float
    #: Standard deviation, in points, of what the market is about.
    sd: float
    #: +1 when a higher price for the first outcome means more points (or a
    #: bigger home margin), -1 when it means fewer.
    sign: float
    volume: float
    #: Minutes before tip-off at which the market was listed.
    listed: float | None
    #: Price of the first outcome at each lead in ``LEADS``; None where there
    #: was no fresh price.
    prices: Mapping[int, float | None]
    #: Whether the first outcome won, as Polymarket resolved it and as the
    #: final score says; None where either is unknown.
    resolved: bool | None
    scored: bool | None

    @property
    def group(self) -> tuple[str, str | None]:
        """What shares a centre with this market: the game, or the team in it."""
        return (self.game, self.team if self.kind == "team_total" else None)


def price_at(
    history: Sequence[Sequence[float]], moment: float, max_age: timedelta = MAX_AGE
) -> float | None:
    """The last price at or before ``moment`` (a timestamp), if it is fresh enough."""
    last = None
    for stamp, price in history:
        if stamp > moment:
            break
        last = (stamp, price)
    if last is None or moment - last[0] > max_age.total_seconds():
        return None
    return float(last[1])


def resolution(raw: Mapping[str, Any], token_id: str) -> bool | None:
    """Whether Polymarket paid out the outcome with this token; None if it is not settled."""
    tokens, prices = _listed(raw.get("clobTokenIds")), _listed(raw.get("outcomePrices"))
    if token_id not in tokens or len(prices) != len(tokens):
        return None
    paid = float(prices[tokens.index(token_id)])
    return True if paid > 0.99 else False if paid < 0.01 else None


def _listed(value: Any) -> list[Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return list(value) if isinstance(value, (list, tuple)) else []


def _moment(value: Any) -> datetime | None:
    text = str(value or "").strip().replace("Z", "+00:00").replace(" ", "T")
    if text.endswith("+00"):
        text += ":00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def build_rows(
    raws: Iterable[Mapping[str, Any]],
    history: Mapping[str, Sequence[Sequence[float]]],
    games: Sequence[EspnGame],
    *,
    simulations: int = 200_000,
) -> tuple[list[Row], list[str]]:
    """A row for every market of a game the database has a closing line for.

    Also returns what was left out and why.
    """
    by_game: dict[str, list[tuple[Market, Mapping[str, Any]]]] = defaultdict(list)
    left_out: list[str] = []
    for raw in raws:
        try:
            market = parse_market(raw)
        except UnsupportedMarket as exc:
            left_out.append(f"{raw.get('slug')}: {exc}")
            continue
        by_game[market.game.slug].append((market, raw))

    rows: list[Row] = []
    for slug, entries in sorted(by_game.items()):
        game, start = entries[0][0].game, entries[0][0].start
        found = next(
            (
                g
                for g in games
                if (g.away, g.home) == (game.away, game.home)
                and (start is None or abs(g.start - start) <= MAX_START_GAP)
            ),
            None,
        )
        line = found.line if found is not None else None
        if (
            found is None
            or line is None
            or line.home_spread is None
            or line.total is None
            or start is None
        ):
            left_out.append(f"{slug}: no closing line on record ({len(entries)} markets)")
            continue
        model = implied_by_lines(line.home_spread, line.total)
        sample = simulate(model, n=simulations, seed=0)
        tip = start.timestamp()
        final = (found.home_score, found.away_score)
        for market, raw in entries:
            first = market.outcomes[0]
            if market.kind == "spread":
                sd, sign = model.margin_sd, 1.0 if first.team == "home" else -1.0
            else:
                over = 1.0 if first.direction == "over" else -1.0
                if market.kind == "total":
                    sd, sign = model.total_sd, over
                else:
                    sd = model.sd_home if first.team == "home" else model.sd_away
                    sign = over
            created = _moment(raw.get("createdAt"))
            points = history.get(first.token_id)
            rows.append(
                Row(
                    game=slug,
                    kind=market.kind,
                    team=first.team,
                    fair=outcome_probability(sample, first).win,
                    sd=sd,
                    sign=sign,
                    volume=float(raw.get("volumeNum") or raw.get("volume") or 0.0),
                    listed=None if created is None else (start - created).total_seconds() / 60.0,
                    prices={
                        lead: None if points is None else price_at(points, tip - lead * 60)
                        for lead in LEADS
                    },
                    resolved=resolution(raw, first.token_id),
                    scored=(
                        None
                        if final[0] is None or final[1] is None
                        else came_true(first, final[0], final[1])
                    ),
                )
            )
    return rows, left_out


# --- what the rows say ---------------------------------------------------------------


def central_gaps(rows: Iterable[Row], kind: str, lead: int) -> list[float]:
    """Polymarket's centre minus the sportsbook's, in points, one value per game (or team).

    Each line priced near the middle gives one reading of where Polymarket
    puts the centre; the median reading of a game is taken, as ``scan`` does.
    """
    readings: dict[tuple[str, str | None], list[float]] = defaultdict(list)
    for row in rows:
        price = row.prices.get(lead)
        if row.kind != kind or price is None or not CENTRAL[0] <= price <= CENTRAL[1]:
            continue
        readings[row.group].append(row.sign * row.sd * (_Z(price) - _Z(_inside(row.fair))))
    return [median(values) for values in readings.values()]


def ladder_slope(rows: Iterable[Row], kind: str, lead: int = 5) -> tuple[float, float, int] | None:
    """How steeply Polymarket's prices fall along a ladder, relative to the fair values.

    The slope of z(price) on z(fair value) within each game, over traded
    markets, with its standard error and the number of markets. Above 1,
    Polymarket's distribution is narrower than this package's: its standard
    deviation is ours divided by the slope.
    """
    groups: dict[tuple[str, str | None], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        price = row.prices.get(lead)
        if row.kind != kind or row.volume <= 0 or price is None or not 0.03 <= price <= 0.97:
            continue
        groups[row.group].append((_Z(_inside(row.fair)), _Z(price)))
    sxx = sxy = syy = 0.0
    used = fitted = 0
    for points in groups.values():
        if len(points) < 3:
            continue
        mean_x = sum(x for x, _ in points) / len(points)
        mean_y = sum(y for _, y in points) / len(points)
        sxx += sum((x - mean_x) ** 2 for x, _ in points)
        sxy += sum((x - mean_x) * (y - mean_y) for x, y in points)
        syy += sum((y - mean_y) ** 2 for _, y in points)
        used += len(points)
        fitted += 1
    spare = used - fitted - 1
    if sxx <= 0 or spare <= 0:
        return None
    slope = sxy / sxx
    residual = max(0.0, syy - slope * sxy)
    return slope, math.sqrt(residual / spare / sxx), used


def _inside(probability: float) -> float:
    return min(max(probability, 1e-4), 1.0 - 1e-4)


def percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _sd(values: Sequence[float]) -> float:
    centre = _mean(values)
    return math.sqrt(sum((value - centre) ** 2 for value in values) / len(values))


def _table(header: Sequence[str], body: Iterable[Sequence[str]]) -> list[str]:
    def row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    return [row(header), row(["---"] * len(header)), *(row(cells) for cells in body)]


def report(rows: Sequence[Row], left_out: Sequence[str]) -> str:
    """Everything the rows say, as Markdown."""
    games = sorted({row.game for row in rows})
    dates = sorted({game[-10:] for game in games})
    out = [
        "# Polymarket 盘口核对",
        "",
        f"{dates[0]} 到 {dates[-1]} 的 {len(games)} 场已结束比赛，共 {len(rows)} 个盘口。"
        "公平值按数据库里博彩公司的收盘线计算，两边各按 50% 算。",
    ]
    if left_out:
        out += ["", f"没有纳入的有 {len(left_out)} 项："]
        out += [f"- {item}" for item in left_out[:20]]

    out += ["", "## 盘口能不能正确读取", ""]
    body = []
    for kind in KINDS:
        mine = [row for row in rows if row.kind == kind]
        settled = [row for row in mine if row.resolved is not None and row.scored is not None]
        agree = sum(1 for row in settled if row.resolved == row.scored)
        body.append([KIND_NAMES[kind], str(len(mine)), str(len(settled)), str(agree)])
    out += _table(["盘口", "读取的盘口数", "已结算且有比分的", "结算结果和比分一致的"], body)

    out += ["", "## 挂出时间和成交量", ""]
    body = []
    for kind in KINDS:
        mine = [row for row in rows if row.kind == kind]
        leads = [row.listed for row in mine if row.listed is not None]
        volumes = [row.volume for row in mine]
        if not leads:
            continue
        per_game: dict[str, float] = {}
        for row in mine:
            if row.listed is not None:
                per_game[row.game] = max(per_game.get(row.game, row.listed), row.listed)
        body.append(
            [
                KIND_NAMES[kind],
                f"{len(mine) / len({row.game for row in mine}):.0f}",
                f"{median(per_game.values()) / 60:.1f} 小时",
                f"{percentile(leads, 0.9) / 60:.1f} / {median(leads) / 60:.1f} / "
                f"{percentile(leads, 0.1) / 60:.1f} 小时",
                f"{sum(1 for volume in volumes if volume <= 0) / len(volumes):.0%}",
                f"${median(volumes):,.0f}",
                f"${percentile(volumes, 0.9):,.0f}",
            ]
        )
    out += _table(
        [
            "盘口",
            "每场盘口数",
            "每场最早挂出（中位数）",
            "各盘口挂出时间：早 10% / 中位 / 晚 10%",
            "从未成交的比例",
            "成交量中位数",
            "成交量 90 分位",
        ],
        body,
    )
    out += ["", "挂出时间都是相对开赛时间提前多久。"]

    out += ["", "## 主盘位置和博彩公司差多少分", ""]
    body = []
    for kind in KINDS:
        for lead in LEADS:
            gaps = central_gaps(rows, kind, lead)
            if len(gaps) < 5:
                continue
            body.append(
                [
                    KIND_NAMES[kind],
                    f"{lead} 分钟" if lead < 60 else f"{lead // 60} 小时",
                    str(len(gaps)),
                    f"{_mean(gaps):+.2f}",
                    f"{_sd(gaps):.2f}",
                    f"{sum(1 for gap in gaps if abs(gap) > 1.0) / len(gaps):.0%}",
                    f"{sum(1 for gap in gaps if abs(gap) > 1.5) / len(gaps):.0%}",
                    f"{max(abs(gap) for gap in gaps):.1f}",
                ]
            )
    out += _table(
        ["盘口", "开赛前", "样本数", "平均差", "标准差", "超过 1 分", "超过 1.5 分", "最大"], body
    )
    out += [
        "",
        "差值是 Polymarket 减博彩公司，单位是分；让分按主队净胜分算，样本是比赛（单队大小分是球队）。"
        "只用价格在 0.30 到 0.70 之间、30 分钟内有更新的盘口。"
        "比较对象始终是收盘线，所以越早的时间点差得越多，其中一部分是博彩公司自己后来也动了。",
    ]

    out += ["", "## 远离主盘的价格", ""]
    body = []
    for kind in KINDS:
        fit = ladder_slope(rows, kind)
        if fit is None:
            continue
        slope, error, used = fit
        ours = _mean([row.sd for row in rows if row.kind == kind])
        body.append(
            [
                KIND_NAMES[kind],
                str(used),
                f"{slope:.3f} ± {error:.3f}",
                f"{ours:.2f}",
                f"{ours / slope:.2f}",
            ]
        )
    out += _table(
        [
            "盘口",
            "有成交的盘口数",
            "价格随盘口变化的斜率",
            "我们的标准差",
            "Polymarket 隐含的标准差",
        ],
        body,
    )
    out += [
        "",
        "斜率大于 1 表示 Polymarket 的分布比我们的窄，远端的冷门结果在它那里更便宜。",
        "",
    ]
    body = []
    for kind in KINDS:
        for low, high in ((0.02, 0.10), (0.10, 0.25), (0.25, 0.40), (0.40, 0.50)):
            diffs = []
            for row in rows:
                price = row.prices.get(5)
                if row.kind != kind or row.volume <= 0 or price is None:
                    continue
                # Read from the less likely side of the market.
                fair, quote = (row.fair, price) if row.fair <= 0.5 else (1 - row.fair, 1 - price)
                if low <= fair < high or (high == 0.50 and fair == 0.50):
                    diffs.append(quote - fair)
            if len(diffs) < 10:
                continue
            body.append(
                [
                    KIND_NAMES[kind],
                    f"{low:.0%} 到 {high:.0%}",
                    str(len(diffs)),
                    f"{median(diffs) * 100:+.1f} 点",
                    f"{_mean(diffs) * 100:+.1f} 点",
                    f"{_mean([abs(diff) for diff in diffs]) * 100:.1f} 点",
                ]
            )
    out += _table(
        [
            "盘口",
            "较冷一边的公平概率",
            "盘口数",
            "价格减公平值（中位数）",
            "价格减公平值（平均）",
            "平均偏离",
        ],
        body,
    )
    out += [
        "",
        "开赛前 5 分钟、有成交的盘口。价格是盘口中间价附近的显示价，不是能买到的价格。"
        "买卖价差很宽的盘口，显示价可以离谱到十几个点，单队大小分的远端尤其多，"
        "所以平均值和中位数差得多的那几行只看中位数。",
    ]
    return "\n".join(out)


# --- the score distribution against results -------------------------------------------

MARGIN_STEPS = (3, 6, 9, 12, 15, 18, 21, 25)
TOTAL_STEPS = (4, 8, 12, 16, 20, 24, 28, 34)
TEAM_STEPS = (3, 6, 9, 12, 15, 18, 21)


def calibrate(games: Sequence[EspnGame], *, simulations: int = 120_000, **shape: float) -> str:
    """How often results land beyond each distance from the closing line, real and simulated.

    ``shape`` overrides the distribution's parameters (``sd_home``, ``sd_away``,
    ``rho``, ``margin_kurtosis``) to try other values against the same games.
    """
    usable = [
        game
        for game in games
        if game.line is not None
        and game.line.home_spread is not None
        and game.line.total is not None
        and game.home_score is not None
        and game.away_score is not None
    ]
    if not usable:
        return "数据库里没有带收盘线的已完赛比赛。"
    # Games with the same spread and nearly the same total share one simulation.
    groups: dict[tuple[float, float], list[EspnGame]] = defaultdict(list)
    for game in usable:
        groups[(game.line.home_spread, round(game.line.total / 4) * 4 + 0.5)].append(game)
    model = {
        "margin": [0.0] * len(MARGIN_STEPS),
        "total": [0.0] * len(TOTAL_STEPS),
        "team": [0.0] * len(TEAM_STEPS),
    }
    for (spread, total), members in groups.items():
        sample = simulate(implied_by_lines(spread, total, **shape), n=simulations, seed=1)
        weight = len(members) / len(usable)
        for index, step in enumerate(MARGIN_STEPS):
            beyond = (
                sample.cover("home", spread - step).win + sample.cover("away", -spread - step).win
            )
            model["margin"][index] += weight * beyond
        for index, step in enumerate(TOTAL_STEPS):
            beyond = sample.total_over(total + step).win + sample.total_under(total - step).win
            model["total"][index] += weight * beyond
        expected = {"home": (total - spread) / 2, "away": (total + spread) / 2}
        for index, step in enumerate(TEAM_STEPS):
            beyond = sum(
                sample.team_total_over(team, expected[team] + step).win
                + sample.team_total_under(team, expected[team] - step).win
                for team in ("home", "away")
            )
            model["team"][index] += weight * beyond / 2
    real = {
        "margin": [g.home_score - g.away_score + g.line.home_spread for g in usable],
        "total": [g.home_score + g.away_score - g.line.total for g in usable],
        "team": [
            miss
            for g in usable
            for miss in (
                g.home_score - (g.line.total - g.line.home_spread) / 2,
                g.away_score - (g.line.total + g.line.home_spread) / 2,
            )
        ],
    }
    seasons = sorted({game.season for game in usable})
    out = [
        "# 比分分布核对",
        "",
        f"{len(usable)} 场带收盘线的已完赛比赛（赛季：{'、'.join(str(s) for s in seasons)}）。"
        "每个距离上，实际比赛结果偏离收盘线超过它的比例，和模拟的比例相比。",
    ]
    if shape:
        tried = "，".join(f"{name} = {value:g}" for name, value in sorted(shape.items()))
        out += ["", f"试用的参数：{tried}。"]
    for key, title, steps in (
        ("margin", "最终分差相对让分", MARGIN_STEPS),
        ("total", "最终总分相对大小分", TOTAL_STEPS),
        ("team", "单队得分相对盘口隐含的预期", TEAM_STEPS),
    ):
        body = []
        # Two team scores a game are not two independent observations.
        count = len(usable)
        for step, simulated in zip(steps, model[key]):
            share = sum(1 for miss in real[key] if abs(miss) > step) / len(real[key])
            error = math.sqrt(share * (1 - share) / count)
            distance = (share - simulated) / error if error > 0 else 0.0
            body.append(
                [
                    f"{step} 分",
                    f"{share:.1%} ± {error:.1%}",
                    f"{simulated:.1%}",
                    f"{(share - simulated) * 100:+.1f} 点",
                    f"{distance:+.1f}",
                ]
            )
        out += ["", f"## {title}", ""]
        out += _table(["偏离超过", "实际", "模拟", "差", "差是几个标准误差"], body)
    return "\n".join(out)


# --- command line --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("fetch", help="下载已结束比赛的盘口和价格历史")
    fetching.add_argument("--days", type=int, default=7, help="往回取多少天（默认 7）")
    fetching.add_argument("--cache", type=Path, default=Path("data/market_check"))
    reporting = commands.add_parser("report", help="和数据库里的收盘线、比分对比")
    reporting.add_argument("--db", default="data/nbapoly.sqlite")
    reporting.add_argument("--cache", type=Path, default=Path("data/market_check"))
    calibrating = commands.add_parser("calibrate", help="比分分布和实际结果对比")
    calibrating.add_argument("--db", default="data/nbapoly.sqlite")
    calibrating.add_argument("--season", type=int, default=None, help="只看这个赛季（结束年份）")
    calibrating.add_argument("--team-sd", type=float, default=None, help="试用别的单队得分标准差")
    calibrating.add_argument("--rho", type=float, default=None, help="试用别的两队得分相关系数")
    calibrating.add_argument("--kurtosis", type=float, default=None, help="试用别的分差超额峰度")
    args = parser.parse_args(argv)

    if args.command == "fetch":
        if args.days < 1:
            parser.error("--days 必须至少是 1")
        fetch(args.days, args.cache)
        return 0
    if not Path(args.db).exists():
        out(f"{args.db} 不存在，先运行 python -m nbapoly ingest。")
        return 1
    with Store(args.db) as store:
        if args.command == "calibrate":
            games = store.games(season=args.season, completed=True, season_types=(2,))
            shape = {}
            if args.team_sd is not None:
                shape["sd_home"] = shape["sd_away"] = args.team_sd
            if args.rho is not None:
                shape["rho"] = args.rho
            if args.kurtosis is not None:
                shape["margin_kurtosis"] = args.kurtosis
            out(calibrate(games, **shape))
            return 0
        games = store.games(completed=True)
    markets = _read(args.cache / "markets.json", {})
    if not markets:
        out(f"{args.cache} 里还没有盘口，先运行 fetch。")
        return 1
    rows, left_out = build_rows(markets.values(), _read(args.cache / "history.json", {}), games)
    if not rows:
        out("这些盘口对应的比赛在数据库里都没有收盘线，先运行 python -m nbapoly ingest。")
        return 1
    out(report(rows, left_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
