"""Tests for converting decimal odds to fair probabilities (overround removal)."""

import math

import pytest

from wcbet.common.types import Outcome
from wcbet.models.market_implied import (
    booksum,
    implied_probabilities_raw,
    remove_overround,
)


FAIR_BOOK = {Outcome.HOME_WIN: 2.0, Outcome.DRAW: 4.0, Outcome.AWAY_WIN: 4.0}
# Symmetric 5.26% overround: 1/1.9 + 2*(1/3.8) = 1.05263...
VIG_BOOK = {Outcome.HOME_WIN: 1.9, Outcome.DRAW: 3.8, Outcome.AWAY_WIN: 3.8}


def test_raw_implied_probabilities_are_reciprocal_of_odds():
    raw = implied_probabilities_raw(VIG_BOOK)
    assert raw[Outcome.HOME_WIN] == pytest.approx(1 / 1.9)
    assert raw[Outcome.DRAW] == pytest.approx(1 / 3.8)
    assert raw[Outcome.AWAY_WIN] == pytest.approx(1 / 3.8)


def test_booksum_measures_overround():
    assert booksum(FAIR_BOOK) == pytest.approx(1.0)
    assert booksum(VIG_BOOK) == pytest.approx(1.0 / 1.9 + 2.0 / 3.8)
    assert booksum(VIG_BOOK) > 1.0  # bookmaker margin present


def test_basic_method_normalizes_to_known_distribution():
    probs = remove_overround(VIG_BOOK, method="basic")
    # Symmetric book: divide raw by booksum -> exact 0.5 / 0.25 / 0.25
    assert probs.home_win == pytest.approx(0.5)
    assert probs.draw == pytest.approx(0.25)
    assert probs.away_win == pytest.approx(0.25)
    assert probs.total == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["basic", "power", "shin"])
def test_all_methods_sum_to_one(method):
    probs = remove_overround(VIG_BOOK, method=method)
    assert probs.total == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("method", ["basic", "power", "shin"])
def test_fair_book_is_unchanged(method):
    """A book with no overround should return its raw probabilities."""
    probs = remove_overround(FAIR_BOOK, method=method)
    assert probs.home_win == pytest.approx(0.5, abs=1e-6)
    assert probs.draw == pytest.approx(0.25, abs=1e-6)
    assert probs.away_win == pytest.approx(0.25, abs=1e-6)


def test_power_method_differs_from_basic_favouring_the_favourite():
    """Power method down-weights longshots, so the favourite gets > basic share."""
    basic = remove_overround(VIG_BOOK, method="basic")
    power = remove_overround(VIG_BOOK, method="power")
    assert power.home_win > basic.home_win
    assert power.draw < basic.draw


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        remove_overround(VIG_BOOK, method="nope")
