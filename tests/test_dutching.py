"""Tests for Dutching: split one stake across outcomes for an equal payout."""

import pytest

from wcbet.common.types import Outcome
from wcbet.strategy.dutching import (
    dutch_payout,
    dutch_profit,
    dutch_stakes,
    is_arbitrage,
)

FAIR = {Outcome.HOME_WIN: 2.0, Outcome.DRAW: 4.0, Outcome.AWAY_WIN: 4.0}
ARB = {Outcome.HOME_WIN: 2.1, Outcome.DRAW: 4.2, Outcome.AWAY_WIN: 4.5}


def test_stakes_are_proportional_to_implied_probability():
    stakes = dutch_stakes(FAIR, total_stake=100.0)
    assert stakes[Outcome.HOME_WIN] == pytest.approx(50.0)
    assert stakes[Outcome.DRAW] == pytest.approx(25.0)
    assert stakes[Outcome.AWAY_WIN] == pytest.approx(25.0)


def test_stakes_sum_to_total():
    stakes = dutch_stakes(ARB, total_stake=100.0)
    assert sum(stakes.values()) == pytest.approx(100.0)


def test_payout_is_equal_whichever_outcome_wins():
    stakes = dutch_stakes(ARB, total_stake=100.0)
    returns = [stakes[o] * ARB[o] for o in ARB]
    # Every outcome returns the same amount -> a true Dutch.
    assert returns[0] == pytest.approx(returns[1])
    assert returns[1] == pytest.approx(returns[2])
    assert returns[0] == pytest.approx(dutch_payout(ARB, 100.0))


def test_fair_full_book_breaks_even():
    assert dutch_profit(FAIR, total_stake=100.0) == pytest.approx(0.0)
    assert not is_arbitrage(FAIR)


def test_arbitrage_book_locks_guaranteed_profit():
    assert is_arbitrage(ARB)
    # booksum = 1/2.1 + 1/4.2 + 1/4.5 = 0.936507...; payout = 100/booksum
    assert dutch_payout(ARB, 100.0) == pytest.approx(100.0 / (1/2.1 + 1/4.2 + 1/4.5))
    assert dutch_profit(ARB, 100.0) > 0.0


def test_overround_book_is_not_arbitrage():
    vig = {Outcome.HOME_WIN: 1.9, Outcome.DRAW: 3.8, Outcome.AWAY_WIN: 3.8}
    assert not is_arbitrage(vig)
    assert dutch_profit(vig, 100.0) < 0.0  # backing the whole over-round book loses
