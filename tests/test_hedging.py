"""Tests for green-up hedging: lay an existing back to lock equal profit."""

import pytest

from wcbet.strategy.hedging import green_up_lay_stake, hedge_profit, locked_profit


def test_green_up_lay_stake_formula():
    # lay_stake = back_stake * back_odds / lay_odds
    assert green_up_lay_stake(back_stake=10.0, back_odds=2.0, lay_odds=1.5) == pytest.approx(
        10.0 * 2.0 / 1.5
    )


def test_locked_profit_when_odds_shorten():
    # Backed at 2.0, selection now favourite at 1.5 -> lock profit.
    # profit = back_stake * (back_odds - lay_odds) / lay_odds = 10*(0.5)/1.5
    assert locked_profit(10.0, back_odds=2.0, lay_odds=1.5) == pytest.approx(10.0 * 0.5 / 1.5)


def test_profit_is_equal_in_both_outcomes_after_green_up():
    back_stake, back_odds, lay_odds = 10.0, 2.0, 1.5
    lay_stake = green_up_lay_stake(back_stake, back_odds, lay_odds)
    if_win, if_lose = hedge_profit(back_stake, back_odds, lay_stake, lay_odds)
    assert if_win == pytest.approx(if_lose)
    assert if_win == pytest.approx(locked_profit(back_stake, back_odds, lay_odds))


def test_odds_drift_against_locks_a_loss():
    # Backed at 2.0 but selection drifts to 3.0 -> green-up locks a loss.
    profit = locked_profit(10.0, back_odds=2.0, lay_odds=3.0)
    assert profit < 0.0
    assert profit == pytest.approx(10.0 * (2.0 - 3.0) / 3.0)


def test_no_move_locks_zero():
    assert locked_profit(10.0, back_odds=2.0, lay_odds=2.0) == pytest.approx(0.0)


def test_commission_reduces_positive_locked_profit():
    gross = locked_profit(10.0, back_odds=2.0, lay_odds=1.5, commission=0.0)
    net = locked_profit(10.0, back_odds=2.0, lay_odds=1.5, commission=0.05)
    assert net == pytest.approx(gross * 0.95)


def test_commission_not_applied_to_a_locked_loss():
    # Commission is charged on net winnings only; a locked loss is unchanged.
    loss = locked_profit(10.0, back_odds=2.0, lay_odds=3.0, commission=0.05)
    assert loss == pytest.approx(10.0 * (2.0 - 3.0) / 3.0)
