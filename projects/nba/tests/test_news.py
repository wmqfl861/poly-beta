from datetime import datetime, timedelta, timezone

import pytest

from nbapoly.espn import Injury, NewsItem
from nbapoly.news import MAX_AGE, PER_GAME, Headline, headlines, topic
from nbapoly.polymarket import Game
from nbapoly.scan import GameScan, Scan
from nbapoly.store import PlayerUsage

NOW = datetime(2026, 12, 6, 11, 0, tzinfo=timezone.utc)

SUNS_ROCKETS = Game("nba-phx-hou-2026-12-06", "phx", "hou", "2026-12-06")
WOLVES_CLIPPERS = Game("nba-lac-min-2026-12-06", "lac", "min", "2026-12-06")
BLAZERS_JAZZ = Game("nba-por-uta-2026-12-06", "por", "uta", "2026-12-06")


def scan_of(*games: Game) -> Scan:
    return Scan(taken_at=NOW, games=[GameScan(game, None, None, None) for game in games])


def item(
    item_id: str,
    headline: str,
    *,
    hours_ago: float = 5.0,
    kind: str = "HeadlineNews",
    teams: tuple[str, ...] = (),
    athletes: tuple[tuple[str, str], ...] = (),
) -> NewsItem:
    return NewsItem(
        id=item_id,
        kind=kind,
        headline=headline,
        published=NOW - timedelta(hours=hours_ago),
        teams=teams,
        athletes=athletes,
    )


def plays(athlete_id: str, name: str, team: str, minutes: float = 32.0) -> PlayerUsage:
    return PlayerUsage(athlete_id, name, team, games=20, minutes=minutes, points=minutes / 2)


def usage_of(*players: PlayerUsage) -> dict[str, PlayerUsage]:
    return {player.athlete_id: player for player in players}


AVDIJA = ("4683021", "Deni Avdija")
EDWARDS = ("4594268", "Anthony Edwards")
MURRAY = ("3907497", "Dejounte Murray")
GREEN = ("4437244", "Jalen Green")

AVDIJA_OUT = item(
    "1",
    "Trail Blazers rule star Deni Avdija out vs. Timberwolves with sore foot",
    teams=("por", "min"),
    athletes=(AVDIJA,),
)
TRADE = item(
    "2",
    "Sources: Suns trading Jalen Green to Pelicans for Dejounte Murray",
    hours_ago=61.0,
    teams=("nop", "phx"),
    athletes=(MURRAY, GREEN),
)


# --- what a headline is about ---------------------------------------------------

#: Headlines ESPN ran between 2026-11-03 and 2026-12-06.
REAL_HEADLINES = [
    ("Pistons' Cade Cunningham ruled out for NBA Cup game vs. Celtics", "availability"),
    ("Timberwolves rule LaMelo Ball (ankle) out for third straight game", "availability"),
    (
        "Spurs rule Victor Wembanyama, De'Aaron Fox out 90 minutes before win over Kings",
        "availability",
    ),
    ("Timberwolves downgrade star LaMelo Ball to out with ankle sprain", "availability"),
    ("76ers' Jaylen Brown, Dean Wade out, Tyrese Maxey starting vs. Bucks", "availability"),
    ("Jaylen Brown out against Pacers; Joel Embiid (illness) questionable", "availability"),
    (
        "Shannon carries Wolves with Edwards out, Ball struggling in show of versatility",
        "availability",
    ),
    ("Pacers' Quenton Jackson out 10-12 weeks with foot fracture", "availability"),
    ("Raptors say Kawhi Leonard progressing but out at least another week", "availability"),
    ("76ers' Joel Embiid (illness) sits out loss to Trail Blazers", "availability"),
    ("Sixers' Joel Embiid, Jaylen Brown, LeBron James miss win over Nuggets", "availability"),
    ("Grizzlies' GG Jackson to miss time with left foot fracture", "availability"),
    ("Hawks' Lu Dort exits NBA Cup quarterfinal win with left shoulder contusion", "availability"),
    ("Timberwolves' LaMelo Ball limps off vs. OKC after hurting left ankle", "availability"),
    (
        "Tight ankle kept Kings G Monk from entering Christie's penultimate game as coach",
        "availability",
    ),
    ("Heat pull Bam Adebayo (hip) early in win, don't expect long-term issue", "availability"),
    ("Hawks lose guard CJ McCollum for at least 4 weeks with calf strain", "availability"),
    ("Grizzlies' Cameron Boozer (ankle) to be reevaluated in 4 weeks", "availability"),
    ("MRI on 76ers star Jaylen Brown's left hamstring showed no new injury", "availability"),
    ("Nuggets upgrade starters to probable vs. Rockets after delayed arrival", "availability"),
    ("Sources: Warriors expect Stephen Curry back vs. Pelicans on Monday", "availability"),
    ("Stephen Curry back at Warriors practice as he nears return", "availability"),
    ("Tyrese Haliburton returns, plays 1st half of Pacers' win vs. Cavs", "availability"),
    ("Cavs' Evan Mobley cleared, expected to return in 1-2 weeks", "availability"),
    (
        "Lakers' Austin Reaves available vs. Spurs after missing 5 games with heel bruise",
        "availability",
    ),
    ("Austin Reaves rejoins Lakers for full practice, no call yet on facing Spurs", "availability"),
    ("Sources: Wolves' Donte DiVincenzo eyes New Year's for season debut", "availability"),
    ("Timberwolves' Edwards has 'no clue' on when he will return", "availability"),
    ("Rockets' Marcus Smart suspended three games for punch", "discipline"),
    ("Rockets' Marcus Smart ejected for throwing punch at Warriors' Charles Bassey", "discipline"),
    (
        "G League bans Felix Okpara 5 games for punching ex-lottery pick Rob Dillingham",
        "discipline",
    ),
    ("Sources: Suns trading Jalen Green to Pelicans for Dejounte Murray", "move"),
    ("Dejounte Murray wants trade from Pelicans; both sides working on resolution", "move"),
    ("Thunder get Nique Clifford in trade with Kings", "move"),
    ("Sources: Jazz signing free agent guard Cam Thomas to 2-year deal", "move"),
    ("Ex-Bucks guard Kevin Porter Jr. signs with Magic", "move"),
    ("Ex-lottery pick Doug McDermott retires after 12 NBA seasons", "move"),
    ("Kings fire Doug Christie after NBA-worst 2-19 start to season", "coach"),
    ("Kings GM Scott Perry cites underperformance for Doug Christie firing", "coach"),
    ("Wizards interim Adam Caporn encouraged by team's effort despite losing debut", "coach"),
    ("Wizards prez cites lack of effort, accountability as reason for coaching change", "coach"),
    # A big night, a record, a fine, an argument: none of it moves a line.
    ("Luka Doncic makes NBA history with 45-point triple-double as Lakers rally to win", None),
    ("Klay Thompson passes Ray Allen for third on NBA's career 3-pointers list", None),
    ("Cam Spencer fined $25K for booting water bottle into stands after Grizzlies' loss", None),
    ("Giannis Antetokounmpo comes off bench in win, says he needed extra warm-up time", None),
    ("Trail Blazers president of business operations Dewayne Hankins to step down", None),
    # Words that only look like the ones above.
    ("Zion Williamson calls out Pelicans for another 'unacceptable' blowout loss", None),
    ("Klay Thompson blows out shoe in Heat's win over Thunder", None),
    ("Warriors blow out Pelicans by 51 points for 8th straight win", None),
    ("Lillard scores 33 in return to Milwaukee, lifts Blazers past Bucks", None),
    ("Draymond Green swats back at online critics, fuels Warriors' win over Celtics", None),
    ("Sources: Doncic contacted Spurs fan, urged NBA not to ban him for shove", None),
    ("Doc Rivers: Giannis 'didn't want to be the bad guy' when seeking Bucks exit", None),
    ("Randle sounds off after Bulls rout Nets: 'That was embarrassing'", None),
]


@pytest.mark.parametrize("headline, expected", REAL_HEADLINES)
def test_topic_is_read_off_the_headline(headline, expected):
    assert topic(item("1", headline)) == expected


@pytest.mark.parametrize(
    "headline, expected",
    [
        ("Knicks catch fire from deep, fired up crowd sees 20 threes", None),
        ("Celtics show signs of life in second half", None),
        ("Hawks hire Sam Cassell as head coach", "coach"),
        ("Bucks coach Doc Rivers resigns", "coach"),
        ("Nets waive guard after buyout talks", "move"),
        ("Clippers' Kawhi Leonard to undergo season-ending knee surgery", "availability"),
        ("Suns shut down Devin Booker for rest of regular season", "availability"),
    ],
)
def test_topic_of_wordings_not_yet_seen_in_the_feed(headline, expected):
    assert topic(item("1", headline)) == expected


def test_a_firing_or_a_trade_is_named_before_the_injury_words_beside_it():
    fired = "Kings fire Doug Christie; Monk questionable with tight ankle"
    traded = "Suns trade injured Jalen Green to Pelicans"
    assert topic(item("1", fired)) == "coach"
    assert topic(item("2", traded)) == "move"


@pytest.mark.parametrize("kind", ["Recap", "Preview", "Media", "Story", ""])
def test_only_reporting_has_a_topic(kind):
    recap = "Timberwolves rule LaMelo Ball (ankle) out for third straight game"
    assert topic(item("1", recap, kind=kind)) is None


# --- which game a headline bears on -----------------------------------------------


def test_news_of_a_players_fitness_belongs_to_his_team_not_to_the_opponent_it_names():
    usage = usage_of(plays(*AVDIJA, "por"), plays(*EDWARDS, "min"))
    found = headlines(scan_of(WOLVES_CLIPPERS, BLAZERS_JAZZ), [AVDIJA_OUT], usage=usage)
    assert found == [Headline(BLAZERS_JAZZ, AVDIJA_OUT, "availability", (AVDIJA,))]


def test_news_of_a_player_who_hardly_plays_is_left_out():
    usage = usage_of(plays(*AVDIJA, "por", minutes=11.0))
    assert headlines(scan_of(BLAZERS_JAZZ), [AVDIJA_OUT], usage=usage) == []
    regular = usage_of(plays(*AVDIJA, "por", minutes=15.0))
    assert len(headlines(scan_of(BLAZERS_JAZZ), [AVDIJA_OUT], usage=regular)) == 1


def test_a_player_the_box_scores_have_not_seen_counts_once_the_injury_list_places_him():
    back = item(
        "3", "Sources: Wolves' Donte DiVincenzo eyes New Year's for season debut",
        teams=("min",), athletes=(("3934673", "Donte DiVincenzo"),),
    )  # fmt: skip
    listed = [Injury("min", "3934673", "Donte DiVincenzo", "Out")]
    game = scan_of(WOLVES_CLIPPERS)

    (found,) = headlines(game, [back], injuries=listed, usage=usage_of(plays(*EDWARDS, "min")))
    assert found.players == (("3934673", "Donte DiVincenzo"),)
    # Nobody knows whose player he is: the headline is about no one on either team.
    assert headlines(game, [back], usage=usage_of(plays(*EDWARDS, "min"))) == []


def test_the_injury_list_says_where_a_traded_player_is_now():
    doubt = item(
        "4", "Dejounte Murray questionable for Suns debut", teams=("phx",), athletes=(MURRAY,)
    )
    usage = usage_of(plays(*MURRAY, "nop"))  # his box scores are all with New Orleans
    listed = [Injury("phx", MURRAY[0], MURRAY[1], "Out", game_time=True)]
    assert headlines(scan_of(SUNS_ROCKETS), [doubt], usage=usage) == []
    (found,) = headlines(scan_of(SUNS_ROCKETS), [doubt], usage=usage, injuries=listed)
    assert (found.topic, found.players) == ("availability", (MURRAY,))


def test_a_trade_belongs_to_every_team_it_is_filed_under():
    usage = usage_of(plays(*MURRAY, "nop"), plays(*GREEN, "phx"))
    pelicans = Game("nba-nop-gsw-2026-12-07", "nop", "gsw", "2026-12-07")
    found = headlines(scan_of(SUNS_ROCKETS, pelicans, BLAZERS_JAZZ), [TRADE], usage=usage)
    assert [(h.game, h.topic) for h in found] == [(SUNS_ROCKETS, "move"), (pelicans, "move")]
    # Both players are named for both games, whichever side they were on.
    assert all(h.players == (MURRAY, GREEN) for h in found)


def test_news_of_a_coach_names_no_player_and_goes_by_the_team():
    fired = item("5", "Kings fire Doug Christie after NBA-worst 2-19 start", teams=("sac",))
    kings = Game("nba-sac-den-2026-12-06", "sac", "den", "2026-12-06")
    (found,) = headlines(
        scan_of(kings, SUNS_ROCKETS), [fired], usage=usage_of(plays(*GREEN, "phx"))
    )
    assert (found.game, found.topic, found.players) == (kings, "coach", ())


def test_without_rosters_a_headline_goes_by_the_teams_it_is_filed_under():
    found = headlines(scan_of(WOLVES_CLIPPERS, BLAZERS_JAZZ), [AVDIJA_OUT])
    assert [h.game for h in found] == [WOLVES_CLIPPERS, BLAZERS_JAZZ]
    assert all(h.players == () for h in found)


def test_stale_news_and_news_dated_after_the_scan_are_left_out():
    usage = usage_of(plays(*AVDIJA, "por"))
    hours = MAX_AGE.total_seconds() / 3600

    def at(hours_ago: float) -> NewsItem:
        return item(
            "1", AVDIJA_OUT.headline, hours_ago=hours_ago, teams=("por",), athletes=(AVDIJA,)
        )

    def listed(hours_ago: float) -> bool:
        return bool(headlines(scan_of(BLAZERS_JAZZ), [at(hours_ago)], usage=usage))

    assert listed(hours - 0.1) and listed(0.0)
    assert not listed(hours + 0.1)
    assert not listed(-0.1)
    assert listed(100.0) is False
    assert headlines(scan_of(BLAZERS_JAZZ), [at(100.0)], usage=usage, max_age=timedelta(hours=120))


def test_news_without_a_topic_is_left_out():
    big_night = item(
        "6", "Deni Avdija scores 40 as Blazers rally past Jazz", teams=("por",), athletes=(AVDIJA,)
    )
    assert (
        headlines(scan_of(BLAZERS_JAZZ), [big_night], usage=usage_of(plays(*AVDIJA, "por"))) == []
    )


def test_newest_first_and_no_more_than_a_few_for_one_game():
    usage = usage_of(plays(*AVDIJA, "por"))
    many = [
        item(
            str(number), f"Blazers' Deni Avdija out at least {number} more games",
            hours_ago=float(number), teams=("por",), athletes=(AVDIJA,),
        )
        for number in (4, 9, 1, 7, 3, 8, 2, 6, 5)
    ]  # fmt: skip
    found = headlines(scan_of(BLAZERS_JAZZ, WOLVES_CLIPPERS), many, usage=usage)
    assert [h.item.id for h in found] == [str(n) for n in range(1, PER_GAME + 1)]
    assert len(headlines(scan_of(BLAZERS_JAZZ), many, usage=usage, per_game=2)) == 2


def test_an_article_met_in_two_feeds_is_listed_once():
    usage = usage_of(plays(*AVDIJA, "por"))
    found = headlines(scan_of(BLAZERS_JAZZ), [AVDIJA_OUT, AVDIJA_OUT], usage=usage)
    assert len(found) == 1
