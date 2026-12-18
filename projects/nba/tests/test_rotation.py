import pytest

from nbapoly import rotation


def test_usual_minutes_weigh_recent_games_more():
    weights = [0.5 ** (2 / 3), 0.5 ** (1 / 3), 1.0]
    expected = (10 * weights[0] + 20 * weights[1] + 30 * weights[2]) / sum(weights)
    assert rotation.usual([10, 20, 30]) == pytest.approx(expected)
    assert rotation.usual([]) is None
    # Only the last GAMES games count.
    assert rotation.usual([100.0] * 5 + [20.0] * rotation.GAMES) == pytest.approx(20.0)


ROSTER = {
    "g1": 34.0, "g2": 30.0, "g3": 22.0, "g4": 12.0, "f1": 32.0, "f2": 26.0, "f3": 16.0,
    "c1": 30.0, "c2": 18.0, "c3": 8.0,
}  # fmt: skip
POSITIONS = {a: {"g": "G", "f": "F", "c": "C"}[a[0]] for a in ROSTER}


def test_the_minutes_of_a_player_out_go_to_the_rest_and_add_up_to_240():
    playing = {a: m for a, m in ROSTER.items() if a != "c1"}
    minutes = rotation.share_out(playing, POSITIONS, {"c1": ROSTER["c1"]})
    assert sum(minutes.values()) == pytest.approx(240.0)
    assert all(minutes[a] >= playing[a] for a in playing)
    # The other centres take most of a centre's minutes, each up to his cap.
    assert minutes["c2"] == pytest.approx(min(rotation.CEILING, rotation.MAX_RISE * 18.0))
    assert minutes["c3"] == pytest.approx(rotation.MAX_RISE * 8.0)
    assert minutes["c2"] - 18.0 > minutes["f1"] - 32.0
    assert all(m <= rotation.CEILING + 1e-9 for m in minutes.values())


def test_nobody_goes_past_the_ceiling_while_others_have_room():
    playing = {"a": 37.0, **{x: 20.0 for x in "bcdefgh"}}
    minutes = rotation.share_out(playing)
    assert sum(minutes.values()) == pytest.approx(240.0)
    assert minutes["a"] == pytest.approx(rotation.CEILING)
    assert all(minutes[x] == pytest.approx(minutes["b"]) for x in "cdefgh")


def test_a_side_too_thin_to_fill_240_minutes_goes_past_the_caps_in_proportion():
    playing = {"a": 30.0, "b": 20.0, "c": 20.0, "d": 20.0, "e": 10.0}
    minutes = rotation.share_out(playing)
    assert sum(minutes.values()) == pytest.approx(240.0)
    assert minutes["a"] / minutes["e"] == pytest.approx(38.0 / 20.0)


def test_too_many_minutes_are_scaled_down():
    playing = {f"p{i}": 30.0 for i in range(10)}  # 300 minutes for 240
    minutes = rotation.share_out(playing)
    assert minutes == {a: pytest.approx(24.0) for a in playing}


def test_positions_group_into_guards_forwards_and_centres():
    assert [rotation.group(p) for p in ("PG", "SG", "G", "SF", "PF", "F", "C", "", None)] == [
        "G", "G", "G", "F", "F", "F", "C", "F", "F",
    ]  # fmt: skip
