"""Tests for Kelly-criterion staking."""

import pytest

from wcbet.strategy.kelly import kelly_fraction, kelly_stake


def test_even_money_with_edge():
    # b=1 (odds 2.0), p=0.6 -> f = (1*0.6 - 0.4)/1 = 0.20
    assert kelly_fraction(prob=0.6, odds=2.0) == pytest.approx(0.20)


def test_no_edge_gives_zero_stake():
    # Fair odds: p == 1/odds -> Kelly fraction is exactly 0.
    assert kelly_fraction(prob=0.5, odds=2.0) == pytest.approx(0.0)


def test_negative_edge_is_clamped_to_zero():
    # p below fair value -> never bet (no shorting a single back bet).
    assert kelly_fraction(prob=0.4, odds=2.0) == 0.0


def test_fractional_kelly_scales_linearly():
    full = kelly_fraction(prob=0.6, odds=2.0, fraction=1.0)
    half = kelly_fraction(prob=0.6, odds=2.0, fraction=0.5)
    assert half == pytest.approx(full * 0.5)
    assert half == pytest.approx(0.10)


def test_higher_odds_with_same_edge():
    # odds 3.0 (b=2), p=0.4: f = (2*0.4 - 0.6)/2 = 0.10
    assert kelly_fraction(prob=0.4, odds=3.0) == pytest.approx(0.10)


def test_kelly_stake_is_fraction_times_bankroll():
    assert kelly_stake(prob=0.6, odds=2.0, bankroll=1000.0) == pytest.approx(200.0)
    assert kelly_stake(
        prob=0.6, odds=2.0, bankroll=1000.0, fraction=0.25
    ) == pytest.approx(50.0)


def test_invalid_probability_raises():
    with pytest.raises(ValueError):
        kelly_fraction(prob=1.5, odds=2.0)


def test_invalid_odds_raises():
    with pytest.raises(ValueError):
        kelly_fraction(prob=0.6, odds=1.0)  # decimal odds must be > 1
