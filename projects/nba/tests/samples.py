"""Payloads observed on Polymarket on 2026-12-06 (token ids shortened)."""

#: Body of GET clob.polymarket.com/book for the "Over" token of
#: "Suns vs. Rockets: O/U 220.5", about 14 hours before tip-off. The API lists
#: each side with the best price last and sends numbers as strings.
SUNS_ROCKETS_OVER_BOOK = {
    "bids": [
        {"price": "0.46", "size": "674.22"},
        {"price": "0.47", "size": "5"},
        {"price": "0.48", "size": "726"},
        {"price": "0.49", "size": "3159.08"},
        {"price": "0.50", "size": "4034.49"},
        {"price": "0.51", "size": "3408.23"},
    ],
    "asks": [
        {"price": "0.57", "size": "912.96"},
        {"price": "0.56", "size": "185.28"},
        {"price": "0.55", "size": "1017"},
        {"price": "0.54", "size": "4860.15"},
        {"price": "0.53", "size": "3839.05"},
        {"price": "0.52", "size": "3171.68"},
    ],
    "tick_size": "0.01",
    "min_order_size": "5",
}

FEE_FIELDS = {
    "feesEnabled": True,
    "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True, "rebateRate": 0.15},
    "acceptingOrders": True,
    "orderMinSize": 5,
    "orderPriceMinTickSize": 0.01,
}

SPREAD_AWAY = {
    "slug": "nba-lal-okc-2026-12-06-spread-away-2pt5",
    "question": "Spread: Lakers (-2.5)",
    "sportsMarketType": "spreads",
    "line": -2.5,
    "outcomes": '["Lakers", "Thunder"]',
    "outcomePrices": '["0.495", "0.505"]',
    "clobTokenIds": '["1001", "1002"]',
    "bestBid": 0.49,
    "bestAsk": 0.5,
    "gameStartTime": "2026-12-07 00:00:00+00",
    **FEE_FIELDS,
}

SPREAD_HOME = {
    "slug": "nba-sas-mem-2026-12-08-spread-home-20pt5",
    "question": "Spread: Grizzlies (-20.5)",
    "sportsMarketType": "spreads",
    "line": -20.5,
    "outcomes": '["Grizzlies", "Spurs"]',
    "outcomePrices": '["0.495", "0.505"]',
    "clobTokenIds": '["2001", "2002"]',
    "gameStartTime": "2026-12-09 02:30:00+00",
    **FEE_FIELDS,
}

TOTAL = {
    "slug": "nba-phx-hou-2026-12-06-total-220pt5",
    "question": "Suns vs. Rockets: O/U 220.5",
    "sportsMarketType": "totals",
    "line": 220.5,
    "outcomes": '["Over", "Under"]',
    "outcomePrices": '["0.515", "0.485"]',
    "clobTokenIds": '["3001", "3002"]',
    "bestBid": 0.51,
    "bestAsk": 0.52,
    "gameStartTime": "2026-12-06 20:30:00+00",
    **FEE_FIELDS,
}

TEAM_TOTAL_AWAY = {
    "slug": "nba-mem-por-2026-12-05-team-total-mem-109pt5",
    "question": "Grizzlies Team Total: O/U 109.5",
    "sportsMarketType": "team_totals",
    "line": 109.5,
    "outcomes": '["Over", "Under"]',
    "outcomePrices": '["0", "1"]',
    "clobTokenIds": '["4001", "4002"]',
    "gameStartTime": "2026-12-06 03:00:00+00",
    **FEE_FIELDS,
}

TEAM_TOTAL_HOME = {
    "slug": "nba-mem-por-2026-12-05-team-total-por-114pt5",
    "question": "Trail Blazers Team Total: O/U 114.5",
    "sportsMarketType": "team_totals",
    "line": 114.5,
    "outcomes": '["Over", "Under"]',
    "outcomePrices": '["0", "1"]',
    "clobTokenIds": '["5001", "5002"]',
    "gameStartTime": "2026-12-06 03:00:00+00",
    **FEE_FIELDS,
}


def espn_event(
    espn_id: str,
    date: str,
    away_id: int,
    home_id: int,
    *,
    away_periods: list[int] | None = None,
    home_periods: list[int] | None = None,
    status: str = "STATUS_SCHEDULED",
    season_type: int = 2,
    odds: list | None = None,
    neutral: bool = False,
) -> dict:
    """A scoreboard event shaped like ESPN's, reduced to the fields that are read."""
    completed = status == "STATUS_FINAL"

    def side(where: str, team_id: int, periods: list[int] | None) -> dict:
        out = {"homeAway": where, "team": {"id": str(team_id)}, "score": "0"}
        if periods is not None:
            out["score"] = str(sum(periods))
            out["linescores"] = [{"value": float(points)} for points in periods]
        return out

    return {
        "id": espn_id,
        "date": date,
        "shortName": f"{away_id} @ {home_id}",
        "season": {"year": 2027, "type": season_type, "slug": "regular-season"},
        "competitions": [
            {
                "neutralSite": neutral,
                "status": {"type": {"name": status, "completed": completed}},
                "competitors": [
                    side("home", home_id, home_periods),
                    side("away", away_id, away_periods),
                ],
                "odds": odds,
            }
        ],
    }


#: DraftKings' line for Suns at Rockets as ESPN showed it on 2026-12-06.
SUNS_ROCKETS_ODDS = [
    {
        "provider": {"id": "100", "name": "DraftKings"},
        "details": "HOU -9.5",
        "overUnder": 221.5,
        "spread": -9.5,
        "pointSpread": {
            "home": {
                "close": {"line": "-9.5", "odds": "-111"},
                "open": {"line": "-8.5", "odds": "-115"},
            },
            "away": {
                "close": {"line": "+9.5", "odds": "-108"},
                "open": {"line": "+8.5", "odds": "-105"},
            },
        },
        "total": {
            "over": {
                "close": {"line": "o221.5", "odds": "-107"},
                "open": {"line": "o220.5", "odds": "-110"},
            },
            "under": {
                "close": {"line": "u221.5", "odds": "-113"},
                "open": {"line": "u220.5", "odds": "-110"},
            },
        },
    }
]

#: Celtics 117 at Pistons 103 on 2026-12-05 (US date), a regulation game.
CELTICS_PISTONS_FINAL = espn_event(
    "401909452",
    "2026-12-06T00:30Z",
    away_id=2,
    home_id=8,
    away_periods=[25, 26, 38, 28],
    home_periods=[28, 31, 23, 21],
    status="STATUS_FINAL",
)

#: Suns at Rockets, not yet played, with the sportsbook line.
SUNS_ROCKETS_UPCOMING = espn_event(
    "401909460", "2026-12-06T20:30Z", away_id=21, home_id=10, odds=SUNS_ROCKETS_ODDS
)

#: The summary of the Celtics-Pistons game, reduced to the line and a short box score.
CELTICS_PISTONS_SUMMARY = {
    "pickcenter": [
        {
            "provider": {"id": "100", "name": "DraftKings"},
            "details": "BOS -5.5",
            "overUnder": 205.5,
            "spread": 5.5,
            "pointSpread": {
                "home": {
                    "close": {"line": "+5.5", "odds": "-115"},
                    "open": {"line": "+1.5", "odds": "-110"},
                },
                "away": {
                    "close": {"line": "-5.5", "odds": "-105"},
                    "open": {"line": "-1.5", "odds": "-110"},
                },
            },
            "total": {
                "over": {
                    "close": {"line": "o205.5", "odds": "-110"},
                    "open": {"line": "o212.5", "odds": "-110"},
                },
                "under": {
                    "close": {"line": "u205.5", "odds": "-110"},
                    "open": {"line": "u212.5", "odds": "-110"},
                },
            },
        }
    ],
    "boxscore": {
        "teams": [
            {
                "team": {"id": "2", "abbreviation": "BOS"},
                "statistics": [
                    {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "45-84"},
                    {
                        "name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
                        "displayValue": "11-29",
                    },
                    {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "16-21"},
                    {"name": "offensiveRebounds", "displayValue": "11"},
                    {"name": "defensiveRebounds", "displayValue": "35"},
                    {"name": "assists", "displayValue": "27"},
                    {"name": "steals", "displayValue": "6"},
                    {"name": "blocks", "displayValue": "6"},
                    {"name": "turnovers", "displayValue": "14"},
                    {"name": "totalTurnovers", "displayValue": "17"},
                    {"name": "fouls", "displayValue": "14"},
                ],
            },
            {
                "team": {"id": "8", "abbreviation": "DET"},
                "statistics": [
                    {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "40-87"},
                    {
                        "name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
                        "displayValue": "13-33",
                    },
                    {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "10-14"},
                    {"name": "offensiveRebounds", "displayValue": "8"},
                    {"name": "defensiveRebounds", "displayValue": "23"},
                    {"name": "assists", "displayValue": "24"},
                    {"name": "steals", "displayValue": "12"},
                    {"name": "blocks", "displayValue": "5"},
                    {"name": "turnovers", "displayValue": "9"},
                    {"name": "totalTurnovers", "displayValue": "9"},
                    {"name": "fouls", "displayValue": "24"},
                ],
            },
        ],
        "players": [
            {
                "team": {"id": "2"},
                "statistics": [
                    {
                        "keys": [
                            "minutes",
                            "points",
                            "fieldGoalsMade-fieldGoalsAttempted",
                            "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
                            "freeThrowsMade-freeThrowsAttempted",
                            "rebounds",
                            "assists",
                            "turnovers",
                            "steals",
                            "blocks",
                            "offensiveRebounds",
                            "defensiveRebounds",
                            "fouls",
                            "plusMinus",
                        ],
                        "athletes": [
                            {
                                "athlete": {"id": "4065648", "displayName": "Jayson Tatum"},
                                "starter": True,
                                "didNotPlay": False,
                                "stats": [
                                    "37",
                                    "27",
                                    "10-20",
                                    "4-6",
                                    "3-4",
                                    "6",
                                    "6",
                                    "3",
                                    "0",
                                    "3",
                                    "2",
                                    "4",
                                    "0",
                                    "+10",
                                ],
                            },
                            {
                                "athlete": {"id": "3195", "displayName": "Mike Conley"},
                                "starter": False,
                                "didNotPlay": True,
                                "reason": "COACH'S DECISION",
                                "stats": [],
                            },
                            {
                                "athlete": {"id": "5142621", "displayName": "Chris Cenac Jr."},
                                "starter": False,
                                "didNotPlay": False,
                                "stats": [
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                    "--",
                                ],
                            },
                        ],
                    }
                ],
            }
        ],
    },
}


def espn_injury(
    athlete_id: str,
    name: str,
    status: str,
    *,
    date: str = "2026-12-05T23:10Z",
    body_part: str | None = None,
    detail: str | None = None,
    return_date: str | None = None,
    fantasy: str = "OUT",
    comment: str | None = None,
) -> dict:
    """One entry of ESPN's injury list, reduced to the fields that are read."""
    slug = name.lower().replace(" ", "-")
    return {
        "id": f"-{athlete_id}",
        "status": status,
        "date": date,
        "shortComment": comment,
        "athlete": {
            "displayName": name,
            # ESPN gives no id here; it is only inside the links.
            "links": [
                {
                    "rel": ["playercard"],
                    "href": f"https://www.espn.com/nba/player/_/id/{athlete_id}/{slug}",
                },
                {
                    "rel": ["stats"],
                    "href": f"https://www.espn.com/nba/player/stats/_/id/{athlete_id}/{slug}",
                },
            ],
        },
        "details": {
            "type": body_part,
            "detail": detail,
            "returnDate": return_date,
            "fantasyStatus": {"description": fantasy, "abbreviation": fantasy},
        },
    }


#: Part of ESPN's injury list on 2026-12-06: the Rockets and the Suns.
INJURIES = {
    "timestamp": "2026-12-06T08:23:58Z",
    "injuries": [
        {
            "id": "10",
            "displayName": "Houston Rockets",
            "injuries": [
                espn_injury(
                    "4433137",
                    "Tari Eason",
                    "Day-To-Day",
                    body_part="Illness",
                    return_date="2026-12-06",
                    fantasy="GTD",
                    comment="Eason (illness) is questionable for Sunday's game against the Suns.",
                ),
                espn_injury(
                    "2991230",
                    "Fred VanVleet",
                    "Out",
                    date="2026-09-22T17:00Z",
                    body_part="Knee",
                    detail="Surgery",
                    return_date="2027-07-01",
                    fantasy="OFS",
                ),
            ],
        },
        {
            "id": "21",
            "displayName": "Phoenix Suns",
            "injuries": [
                # Shown as "Out", flagged a game-time decision: out so far, due back.
                espn_injury(
                    "3907497",
                    "Dejounte Murray",
                    "Out",
                    date="2026-12-05T23:29Z",
                    body_part="Not Injury Related",
                    detail="Not Specified",
                    return_date="2026-12-06",
                    fantasy="GTD",
                    comment="Murray is questionable for Sunday's game against the Rockets due "
                    "to return to competition reconditioning.",
                ),
            ],
        },
    ],
}


def espn_article(
    article_id: int,
    headline: str,
    published: str,
    *,
    kind: str = "HeadlineNews",
    teams: tuple[int, ...] = (),
    athletes: tuple[tuple[int, str], ...] = (),
    description: str | None = None,
    link: str | None = None,
) -> dict:
    """One article of ESPN's news feed, reduced to the fields that are read."""
    categories: list[dict] = [{"type": "league", "description": "NBA", "leagueId": 46}]
    categories += [{"type": "team", "teamId": team_id} for team_id in teams]
    categories += [
        {"type": "athlete", "athleteId": athlete_id, "description": name}
        for athlete_id, name in athletes
    ]
    article = {
        "id": article_id,
        "type": kind,
        "headline": headline,
        "description": description,
        "published": published,
        "lastModified": published,
        "categories": categories,
    }
    if link is not None:
        article["links"] = {"web": {"href": link}, "mobile": {"href": link}}
    return article


#: The trade that took Dejounte Murray to Phoenix, as ESPN reported it.
MURRAY_TRADE = espn_article(
    50670615,
    "Sources: Suns trading Jalen Green to Pelicans for Dejounte Murray",
    "2026-12-03T21:17:50Z",
    teams=(3, 21),
    athletes=((3907497, "Dejounte Murray"), (4437244, "Jalen Green")),
    description="The Suns are trading Jalen Green to the Pelicans for Dejounte Murray, "
    "a second-round pick and a second-round swap, sources told ESPN.",
    link="https://www.espn.com/nba/story/_/id/50670615/sources-suns-trading-jalen-green",
)
