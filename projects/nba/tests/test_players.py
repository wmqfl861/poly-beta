from dataclasses import replace
from datetime import date, datetime, timezone

import pytest
from boxes import (
    EXACT,
    SCORER_QUALITY,
    SHORT_HANDED_QUALITY,
    SHORT_HANDED_SCORING,
    ids,
    line,
    night,
    settled,
)

from nbapoly.espn import Injury
from nbapoly.players import (
    ACTIVE_WITHIN,
    MARGIN_PER_QUALITY,
    TOTAL_PER_SCORING,
    PlayerSettings,
    Rotations,
    Shift,
    fit_to_play,
    margin_effect,
    team_absences,
    total_effect,
)

STAR, SECOND, *_ = ids("hou")


# --- reading box scores and the injury list ------------------------------------------


def test_playing_or_sitting_by_choice_both_mean_he_was_available():
    assert fit_to_play(line("hou", "1", 31, 12))
    assert fit_to_play(line("hou", "1", 0, 0))  # coach's decision
    assert fit_to_play(line("hou", "1", 0, 0, reason="DNP - Coach's Decision"))
    assert not fit_to_play(line("hou", "1", 0, 0, reason="RIGHT ANKLE SPRAIN"))
    assert not fit_to_play(replace(line("hou", "1", 0, 0), reason=None))


# --- what is learned about a player --------------------------------------------------


def test_usual_minutes_are_right_from_the_first_game():
    rotations = settled("hou", games=1)
    star = rotations.player("hou", STAR)
    assert (star.usual, star.role, star.games) == (pytest.approx(30.0), 30.0, 1)
    assert star.rate == pytest.approx(1.0)
    assert star.points == pytest.approx(30.0)
    assert rotations.player("hou", SECOND).rate == pytest.approx(0.4)
    assert rotations.player("hou", "nobody") is None
    assert rotations.player("lal", STAR) is None


def test_a_missed_game_lowers_the_usual_minutes_but_not_the_role():
    rotations = settled("hou", games=4)
    rotations.update("hou", night("hou", missing=(STAR,)))
    star = rotations.player("hou", STAR)
    # Four games of 30 minutes and then none: the average leans on the latest.
    assert star.usual == pytest.approx(30 * 0.95 * (1 - 0.95**4) / (1 - 0.95**5))
    assert star.usual == pytest.approx(23.4, abs=0.1)
    assert star.role == 30.0
    assert star.games == 4
    # His minutes went to the others, whose usual minutes and roles rose.
    second = rotations.player("hou", SECOND)
    assert second.usual > 30.0
    assert second.role == pytest.approx(30 + 0.2 * (240 / 7 - 30))


def test_an_injured_player_on_the_bench_counts_as_missing():
    rotations = settled("hou", games=4)
    box = night("hou", missing=(STAR,)) + [line("hou", STAR, 0, 0, reason="LEFT KNEE SORENESS")]
    rotations.update("hou", box)
    assert rotations.player("hou", STAR).role == 30.0


def test_sitting_by_the_coachs_decision_shrinks_the_role():
    rotations = settled("hou", games=4)
    rotations.update("hou", night("hou", missing=(STAR,)) + [line("hou", STAR, 0, 0)])
    assert rotations.player("hou", STAR).role == pytest.approx(24.0)


def test_scoring_rate_is_pulled_toward_the_league_until_he_has_played_enough():
    rotations = settled("hou", games=1, settings=PlayerSettings(prior_minutes=150.0))
    league = (114 + 0.47 * 240) / 480  # one game seen, one game's worth assumed beforehand
    assert rotations.rate("nobody") == pytest.approx(league)
    assert rotations.rate(STAR) == pytest.approx((30 + 150 * league) / 180)
    for _ in range(40):
        rotations.update("hou", night("hou"))
    assert rotations.rate(STAR) == pytest.approx(1.0, abs=0.07)


def test_a_traded_players_scoring_follows_him_but_his_role_starts_again():
    rotations = settled("hou", "phx", games=5)
    rotations.update("phx", night("phx") + [line("phx", STAR, 12, 12)])
    moved = rotations.player("phx", STAR)
    assert moved.rate == pytest.approx(1.0)
    assert (moved.role, moved.games) == (12.0, 1)
    assert rotations.player("hou", STAR).role == 30.0  # until the Rockets play without him


def test_players_are_listed_with_the_biggest_usual_minutes_first():
    rotations = settled("hou", games=3)
    rotations.update("hou", night("hou", missing=(STAR,)))
    listed = rotations.players("hou")
    assert len(listed) == 8
    assert listed[-1].athlete_id == STAR
    assert rotations.players("lal") == []


@pytest.mark.parametrize(
    "settings",
    [
        {"usual_rate": 0.0},
        {"role_rate": 1.5},
        {"prior_minutes": -1.0},
        {"minutes_cap": 0.0},
    ],
)
def test_settings_that_make_no_sense_are_rejected(settings):
    with pytest.raises(ValueError):
        PlayerSettings(**settings)


# --- who is with the team ------------------------------------------------------------


def test_a_player_stays_active_through_a_short_absence_only():
    rotations = settled("hou", games=4)
    for missed in range(1, ACTIVE_WITHIN + 1):
        rotations.update("hou", night("hou", missing=(STAR,)))
        assert (STAR in rotations.active("hou")) is (missed < ACTIVE_WITHIN)
    assert SECOND in rotations.active("hou")
    rotations.update("hou", night("hou"))
    assert STAR in rotations.active("hou")


def test_a_reserve_the_coach_does_not_use_is_still_with_the_team():
    rotations = settled("hou", games=2)
    for _ in range(5):
        rotations.update("hou", night("hou") + [line("hou", "reserve", 0, 0)])
    assert "reserve" in rotations.active("hou")
    assert rotations.active("lal") == set()


# --- projected minutes ---------------------------------------------------------------


def test_with_everyone_available_each_plays_his_role():
    rotations = settled("hou")
    minutes = rotations.minutes("hou", ids("hou"))
    assert minutes == {athlete_id: pytest.approx(30.0) for athlete_id in ids("hou")}


def test_a_missing_players_minutes_are_shared_equally():
    rotations = settled("hou")
    available = [athlete_id for athlete_id in ids("hou") if athlete_id != STAR]
    minutes = rotations.minutes("hou", available)
    assert STAR not in minutes
    assert sum(minutes.values()) == pytest.approx(240.0)
    assert all(played == pytest.approx(30 + 30 / 7) for played in minutes.values())


def test_a_reserve_who_never_plays_is_projected_for_nothing():
    rotations = settled("hou")
    rotations.update("hou", night("hou") + [line("hou", "reserve", 0, 0)])
    minutes = rotations.minutes("hou", [*ids("hou")[1:], "reserve", "stranger"])
    assert "reserve" not in minutes and "stranger" not in minutes
    assert sum(minutes.values()) == pytest.approx(240.0)


def test_nobody_is_projected_beyond_the_cap():
    rotations = settled("hou", settings=PlayerSettings(prior_minutes=0.0, minutes_cap=33.0))
    minutes = rotations.minutes("hou", ids("hou")[1:])
    assert set(minutes.values()) == {33.0}  # 231 minutes: the rest cannot be filled


def test_the_cap_passes_what_is_left_to_those_below_it():
    rotations = Rotations(EXACT)
    box = [line("hou", "a", 40, 20), line("hou", "b", 40, 20), line("hou", "c", 20, 5)]
    box += [line("hou", f"r{n}", 28, 10) for n in range(5)]  # 240 in all
    rotations.update("hou", box)
    minutes = rotations.minutes("hou", ["a", "b", "c", "r0", "r1", "r2", "r3"])
    # 28 minutes short between seven players is 4 each, but the two at 40 can take only 2.
    assert minutes["a"] == minutes["b"] == 42.0
    assert sum(minutes.values()) == pytest.approx(240.0)
    assert minutes["c"] == pytest.approx(20 + 4 + 4 / 5)


def test_an_overfull_rotation_is_trimmed_equally_and_never_below_zero():
    rotations = settled("hou")
    rotations.update("hou", night("hou") + [line("hou", "extra", 4, 1)])
    for _ in range(30):  # his role settles at four minutes while the others keep thirty
        rotations.update("hou", night("hou") + [line("hou", "extra", 4, 1)])
    minutes = rotations.minutes("hou", [*ids("hou"), "extra"])
    assert sum(minutes.values()) == pytest.approx(240.0)
    assert minutes["extra"] == pytest.approx(4 - 4 / 9)
    assert minutes[STAR] == pytest.approx(30 - 4 / 9)
    assert rotations.minutes("lal", ["x"]) == {}


# --- what a line-up is worth ---------------------------------------------------------


def test_the_usual_line_up_shifts_nothing():
    rotations = settled("hou")
    shift = rotations.shift("hou", ids("hou"))
    assert shift.quality == pytest.approx(0.0, abs=1e-9)
    assert shift.scoring == pytest.approx(0.0, abs=1e-9)


def test_losing_the_scorer_costs_quality_and_scoring():
    rotations = settled("hou")
    shift = rotations.shift("hou", ids("hou")[1:])
    # He scores 30 in his 30 minutes; the seven who share them score 12 a game each.
    assert shift.quality == pytest.approx(-30 * 30 / 48 + 12 * 30 / 48)
    assert shift.scoring == pytest.approx(-30 * 1.0 + 30 * 0.4)
    cost = rotations.absence("hou", STAR, ids("hou"))
    assert cost == (
        pytest.approx(MARGIN_PER_QUALITY * 11.25),
        pytest.approx(TOTAL_PER_SCORING * -18.0),
    )
    # Whether or not he is named among the others makes no difference.
    assert rotations.absence("hou", STAR, ids("hou")[1:]) == cost


def test_losing_a_light_scorer_is_never_counted_as_a_gain():
    rotations = settled("hou")
    margin, total = rotations.absence("hou", SECOND, ids("hou"))
    assert margin == 0.0
    assert total > 0  # his minutes go partly to the scorer


def test_a_player_without_minutes_on_record_has_no_known_cost():
    rotations = settled("hou")
    assert rotations.absence("hou", "newcomer", ids("hou")) is None
    assert rotations.absence("lal", STAR, []) is None


def test_a_long_absence_is_already_in_the_usual_line_up():
    rotations = settled("hou")
    before = rotations.shift("hou", ids("hou")[1:])
    for _ in range(60):
        rotations.update("hou", night("hou", missing=(STAR,)))
    after = rotations.shift("hou", ids("hou")[1:])
    assert abs(after.quality) < 0.1 * abs(before.quality)
    # And his return would now be a gain over what the team has been.
    assert rotations.shift("hou", ids("hou")).quality > 5.0


def test_effects_on_margin_and_total():
    home, away = Shift(quality=-10.0, scoring=-16.0), Shift(quality=2.0, scoring=1.0)
    assert margin_effect(home, away) == pytest.approx(MARGIN_PER_QUALITY * -12.0)
    assert total_effect(home, away) == pytest.approx(TOTAL_PER_SCORING * -15.0)


# --- players with no minutes for their team ------------------------------------------


def test_a_newcomer_is_put_on_the_books_in_the_role_he_had_with_his_last_team():
    rotations = settled("hou", "phx")
    joined = rotations.joined_by("hou", {"phx1": "Suns Star", "nobody": "Nobody", STAR: "Star"})
    newcomer = joined.player("hou", "phx1")
    assert (newcomer.name, newcomer.team) == ("Suns Star", "hou")
    assert (newcomer.usual, newcomer.role, newcomer.games) == (0.0, 30.0, 0)
    assert newcomer.rate == pytest.approx(1.0)  # his scoring comes with him
    assert "phx1" in joined.active("hou")
    assert joined.player("hou", "nobody") is None
    assert joined.player("hou", STAR) == rotations.player("hou", STAR)
    # The rotations asked are left as they were, and so is the team he left.
    assert rotations.player("hou", "phx1") is None
    assert joined.player("phx", "phx1") == rotations.player("phx", "phx1")
    # With nobody to add, they are handed back as they are.
    assert rotations.joined_by("hou", {"nobody": "Nobody", STAR: "Star"}) is rotations
    assert rotations.joined_by("lal", {}) is rotations


def test_a_newcomer_adds_to_the_usual_line_up_what_he_scores_less_what_he_takes():
    joined = settled("hou", "phx").joined_by("hou", {"phx1": "Suns Star"})
    assert joined.shift("hou", ids("hou")).quality == pytest.approx(0.0, abs=1e-9)
    # Nine men at thirty minutes each is thirty too many: every one gives up 30/9 of them.
    cut = 30 / 9
    shift = joined.shift("hou", [*ids("hou"), "phx1"])
    assert shift.quality == pytest.approx((30 * (30 - cut) - 30 * cut - 7 * 12 * cut) / 48)
    assert shift.scoring == pytest.approx((30 - cut) - cut - 7 * 0.4 * cut)
    assert joined.absence("hou", "phx1", ids("hou")) == (
        pytest.approx(MARGIN_PER_QUALITY * 8.75),
        pytest.approx(TOTAL_PER_SCORING * -14.0),
    )


def test_the_role_carried_over_is_the_one_he_had_where_he_last_played():
    rotations = settled("bos", "phx", "hou")

    def carried() -> float:
        return rotations.joined_by("hou", {"bos1": "Traveller"}).player("hou", "bos1").role

    assert carried() == 30.0
    # He leaves Boston for Phoenix and plays twenty minutes a night there.
    for _ in range(3):
        rotations.update("phx", night("phx") + [line("phx", "bos1", 20, 20)])
    assert carried() == 20.0
    # Boston playing on without him changes nothing; his playing for them again would.
    rotations.update("bos", night("bos", missing=("bos1",)))
    assert carried() == 20.0
    rotations.update("bos", night("bos"))
    assert carried() == 30.0


def test_only_a_player_never_fit_to_play_for_the_team_is_given_his_old_role():
    rotations = settled("hou", "phx")
    hurt = line("hou", "phx1", 0, 0, reason="LEFT KNEE SORENESS")
    benched = line("hou", "phx2", 0, 0)  # the coach's decision
    rotations.update("hou", night("hou") + [hurt, benched])
    joined = rotations.joined_by("hou", {"phx1": "Suns Star", "phx2": "Suns Second"})
    assert joined.player("hou", "phx1").role == 30.0
    # The Rockets' coach has shown what he thinks of the other: no minutes, and no value.
    assert joined.player("hou", "phx2").role == 0.0
    assert joined.absence("hou", "phx2", ids("hou")) is None


def test_a_player_out_all_season_is_given_the_part_he_took_the_season_before():
    last_season = settled("hou", "phx")
    this_season = Rotations(EXACT, earlier=last_season)
    for _ in range(10):
        this_season.update("hou", night("hou", missing=(STAR,)))
        # One of the Suns plays less, and scores less, than he did last season.
        others = [played for played in night("phx") if played.athlete_id != "phx2"]
        this_season.update("phx", others + [line("phx", "phx2", 20, 4)])
    assert this_season.player("hou", STAR) is None
    joined = this_season.joined_by("hou", {STAR: "Star", "phx2": "Sun", "nobody": "Nobody"})
    star = joined.player("hou", STAR)
    assert (star.usual, star.role, star.games) == (0.0, 30.0, 0)
    assert star.rate == pytest.approx(1.0)  # last season's, there being none of this one's
    # Whoever has played this season is known by this season alone.
    sun = joined.player("hou", "phx2")
    assert (sun.role, sun.rate) == (20.0, pytest.approx(0.2))
    assert joined.player("hou", "nobody") is None
    # Nothing was written into the rotations asked: there he is still a stranger.
    assert this_season.rate(STAR) == this_season.rate("nobody") != joined.rate(STAR)
    # ``fit`` passes the earlier season on; without one there is nowhere to look.
    fresh = Rotations.fit([], {}, EXACT, earlier=last_season)
    assert fresh.joined_by("hou", {STAR: "Star"}).player("hou", STAR).role == 30.0
    bare = Rotations(EXACT)
    assert bare.joined_by("hou", {STAR: "Star"}) is bare


# --- the injury list, valued ---------------------------------------------------------


def test_listed_players_are_valued_with_the_ruled_out_missing():
    rotations = settled("hou", "phx")
    third = ids("hou")[2]
    injuries = [
        Injury("hou", third, "Third", "Out"),
        Injury("hou", STAR, "Star", "Day-To-Day"),
        Injury("hou", "newcomer", "Newcomer", "Out"),
        Injury("phx", "phx1", "Suns Star", "Out"),
    ]
    star, third_, newcomer = team_absences(rotations, "hou", injuries)
    assert [a.injury.name for a in (star, third_, newcomer)] == ["Star", "Third", "Newcomer"]
    assert (star.undecided, third_.undecided, newcomer.undecided) == (True, False, False)
    # With one man already out, seven share the game when the scorer plays and six when he
    # does not: he plays 240/7 minutes, and each of the six plays 40 without him.
    share = 240 / 7
    assert star.margin == pytest.approx(
        MARGIN_PER_QUALITY * (30 * share - 6 * 12 * (40 - share)) / 48
    )
    assert star.total == pytest.approx(TOTAL_PER_SCORING * (-share + 6 * 0.4 * (40 - share)))
    assert star.form.role == 30.0
    assert third_.margin == 0.0
    assert (newcomer.form, newcomer.margin, newcomer.total) == (None, None, None)
    assert [a.injury.name for a in team_absences(rotations, "phx", injuries)] == ["Suns Star"]
    assert team_absences(rotations, "lal", injuries) == []


SUNDAY = date(2026, 12, 6)
WRITTEN = datetime(2026, 12, 5, 22, 0, tzinfo=timezone.utc)  # Saturday evening in New York


def news(athlete_id: str, name: str, status: str, comment: str, **fields) -> Injury:
    return Injury("hou", athlete_id, name, status, updated=WRITTEN, comment=comment, **fields)


def test_news_of_the_game_outranks_the_status_when_players_are_counted_in_and_out():
    rotations = settled("hou")
    third, fourth = ids("hou")[2:4]
    injuries = [
        # Shown as out, but due back and questionable for this game: he may play.
        news(STAR, "Star", "Out", "Star is questionable for Sunday's game.", game_time=True),
        # Shown as day-to-day, but ruled out of this game.
        news(third, "Third", "Day-To-Day", "Third has been ruled out for Sunday's game."),
        news(fourth, "Fourth", "Day-To-Day", "Fourth is doubtful for Sunday's game."),
        news(SECOND, "Second", "Day-To-Day", "Second is probable for Sunday's game."),
    ]
    star, *others = team_absences(rotations, "hou", injuries, SUNDAY)
    by_name = {a.injury.name: a for a in (star, *others)}
    assert {name: a.standing for name, a in by_name.items()} == {
        "Star": "questionable", "Third": "out", "Fourth": "doubtful", "Second": "probable",
    }  # fmt: skip
    assert [name for name, a in by_name.items() if a.undecided] == ["Star"]
    # Two men are counted out, so six share the game with the scorer and five without him.
    share = 240 / 6
    assert star.margin == pytest.approx(
        MARGIN_PER_QUALITY * (30 * share - 5 * 12 * (42 - share)) / 48
    )
    # Asked about another day's game, the same list says what its statuses say.
    monday = team_absences(rotations, "hou", injuries, date(2026, 12, 7))
    assert {a.injury.name: a.standing for a in monday} == {
        "Star": "open", "Third": "open", "Fourth": "open", "Second": "open",
    }  # fmt: skip
    plain = team_absences(rotations, "hou", injuries)
    assert {a.injury.name: a.standing for a in plain} == {a.injury.name: "open" for a in monday}


def test_a_listed_player_counts_as_with_the_team_however_long_he_has_been_out():
    rotations = settled("hou")
    for _ in range(ACTIVE_WITHIN + 2):
        rotations.update("hou", night("hou", missing=(STAR,)))
    assert STAR not in rotations.active("hou")
    (star,) = team_absences(rotations, "hou", [Injury("hou", STAR, "Star", "Day-To-Day")])
    assert star.margin > 2.0


def test_a_player_listed_with_another_team_no_longer_counts_as_with_this_one():
    rotations = settled("hou", "phx")
    star_alone = [Injury("hou", STAR, "Star", "Day-To-Day")]
    (star,) = team_absences(rotations, "hou", star_alone)
    assert star.margin == pytest.approx(MARGIN_PER_QUALITY * SCORER_QUALITY)
    # The Rockets' second man turns up on the Suns' list: traded. Seven Rockets are left, who
    # share the game between them when the scorer plays and between six when he does not.
    traded = [*star_alone, Injury("phx", SECOND, "Second", "Day-To-Day")]
    (star,) = team_absences(rotations, "hou", traded)
    assert star.margin == pytest.approx(MARGIN_PER_QUALITY * SHORT_HANDED_QUALITY)
    assert star.total == pytest.approx(TOTAL_PER_SCORING * SHORT_HANDED_SCORING)
    assert not star.carried
    # The Suns have him in the role he had in Houston. A light scorer taking minutes from a
    # full team is no gain, and a few more points come of his sitting.
    (second,) = team_absences(rotations, "phx", traded)
    assert second.carried and second.undecided
    assert (second.form.team, second.form.usual, second.form.role) == ("phx", 0.0, 30.0)
    cut = 30 / 9
    assert second.margin == 0.0
    assert second.total == pytest.approx(
        TOTAL_PER_SCORING * (cut + 7 * 0.4 * cut - 0.4 * (30 - cut))
    )


def test_a_listed_newcomer_is_valued_and_the_team_he_left_is_valued_without_him():
    rotations = settled("hou", "phx")
    injuries = [
        Injury("hou", "phx1", "Suns Star", "Day-To-Day"),  # the Suns' scorer, now a Rocket
        Injury("phx", "phx2", "Suns Second", "Day-To-Day"),
    ]
    (newcomer,) = team_absences(rotations, "hou", injuries)
    assert newcomer.carried
    assert (newcomer.form.usual, newcomer.form.role, newcomer.form.games) == (0.0, 30.0, 0)
    assert newcomer.margin == pytest.approx(MARGIN_PER_QUALITY * 8.75)
    assert newcomer.total == pytest.approx(TOTAL_PER_SCORING * -14.0)
    # With their scorer gone the Suns are seven men who score alike: whichever of them sits,
    # the game's points stay the same. Were the scorer still counted on, a seventh of the
    # minutes freed would go to him and the total would rise.
    (second,) = team_absences(rotations, "phx", injuries)
    assert second.total == pytest.approx(0.0, abs=1e-9)
    (second,) = team_absences(rotations, "phx", injuries[1:])
    freed = 30 / 7
    assert second.total == pytest.approx(TOTAL_PER_SCORING * (freed + 6 * 0.4 * freed - 12))


def test_a_player_due_back_from_a_season_out_is_valued_by_the_season_before():
    rotations = Rotations(EXACT, earlier=settled("hou"))
    for _ in range(10):
        rotations.update("hou", night("hou", missing=(STAR,)))
    due_back = [Injury("hou", STAR, "Star", "Out", game_time=True)]
    (star,) = team_absences(rotations, "hou", due_back)
    assert star.carried and star.undecided
    # Seven Rockets have shared every game, 240/7 minutes each. With him back in a role of
    # thirty there are thirty minutes too many, and each of the eight gives up 30/8.
    cut = 30 / 8
    assert star.margin == pytest.approx(
        MARGIN_PER_QUALITY * (30 * (30 - cut) - 7 * (240 / 7 * 0.4) * cut) / 48
    )
    assert star.total == pytest.approx(TOTAL_PER_SCORING * -((30 - cut) - 7 * 0.4 * cut))
    # Without last season's box scores nothing is known of him.
    rotations.earlier = None
    (star,) = team_absences(rotations, "hou", due_back)
    assert (star.form, star.margin, star.carried) == (None, None, False)
