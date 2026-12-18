import pytest

from nbapoly import blend_with_market, kelly_fraction, stake_fraction


def test_kelly_for_the_worked_example_in_the_design_doc():
    # Final probability 56%, all-in cost 0.5125: full Kelly is 9.7% of bankroll.
    assert kelly_fraction(0.56, 0.5125) == pytest.approx(0.0475 / 0.4875)
    assert kelly_fraction(0.56, 0.5125) == pytest.approx(0.0974, abs=1e-4)


def test_no_edge_means_no_stake():
    assert kelly_fraction(0.50, 0.5125) == 0
    assert kelly_fraction(0.5125, 0.5125) == 0
    assert stake_fraction(0.40, 0.5125) == 0


def test_quarter_kelly_is_capped_per_bet():
    # A quarter of 9.7% is 2.4%, cut to the 2% cap.
    assert stake_fraction(0.56, 0.5125) == pytest.approx(0.02)
    # A smaller edge stays under the cap: a quarter of 0.03 / 0.4875.
    assert stake_fraction(0.5425, 0.5125) == pytest.approx(0.25 * 0.03 / 0.4875)


def test_sizing_parameters_are_respected():
    assert stake_fraction(0.56, 0.5125, kelly_multiplier=1.0, max_fraction=1.0) == pytest.approx(
        kelly_fraction(0.56, 0.5125)
    )
    assert stake_fraction(0.56, 0.5125, kelly_multiplier=0.5, max_fraction=0.01) == 0.01


@pytest.mark.parametrize("prob, cost", [(1.2, 0.5), (-0.1, 0.5), (0.5, 0.0), (0.5, 1.0)])
def test_kelly_rejects_impossible_inputs(prob, cost):
    with pytest.raises(ValueError):
        kelly_fraction(prob, cost)


def test_blend_weight_zero_is_the_market_and_one_is_the_model():
    assert blend_with_market(0.62, 0.495, 0.0) == pytest.approx(0.495)
    assert blend_with_market(0.62, 0.495, 1.0) == pytest.approx(0.62)


def test_blend_lies_between_model_and_market():
    blended = blend_with_market(0.62, 0.495, 0.5)
    assert 0.495 < blended < 0.62
    assert blended == pytest.approx(0.5584, abs=1e-4)


def test_blend_treats_both_sides_of_a_market_alike():
    # Shrinking "over" and shrinking "under" must give complementary answers.
    over = blend_with_market(0.62, 0.495, 0.3)
    under = blend_with_market(0.38, 0.505, 0.3)
    assert over + under == pytest.approx(1.0)


def test_blend_survives_a_model_probability_of_zero_or_one():
    assert 0.5 < blend_with_market(1.0, 0.5, 0.5) < 1.0
    assert 0.0 < blend_with_market(0.0, 0.5, 0.5) < 0.5


def test_blend_rejects_bad_weights():
    with pytest.raises(ValueError):
        blend_with_market(0.6, 0.5, 1.5)
