"""Tests for the paper-trading broker (position tracking and settlement P&L)."""

import pytest

from wcbet.common.types import Outcome
from wcbet.execution.paper_broker import PaperBroker


def test_single_back_wins_and_loses():
    b = PaperBroker(commission=0.0)
    b.back(Outcome.HOME_WIN, stake=10.0, odds=2.0)
    assert b.settle(Outcome.HOME_WIN) == pytest.approx(10.0)   # profit = stake*(odds-1)
    assert b.settle(Outcome.DRAW) == pytest.approx(-10.0)      # back loses


def test_single_lay_wins_and_loses():
    b = PaperBroker(commission=0.0)
    b.lay(Outcome.HOME_WIN, stake=10.0, odds=2.0)
    assert b.settle(Outcome.HOME_WIN) == pytest.approx(-10.0)  # liability = stake*(odds-1)
    assert b.settle(Outcome.DRAW) == pytest.approx(10.0)       # lay wins -> keep stake


def test_green_up_locks_equal_profit_across_outcomes():
    b = PaperBroker(commission=0.0)
    b.back(Outcome.HOME_WIN, stake=10.0, odds=2.0)
    # Price shortened to 1.5; green-up lay stake = 10*2/1.5 = 13.333
    b.lay(Outcome.HOME_WIN, stake=10.0 * 2.0 / 1.5, odds=1.5)
    pnl_home = b.settle(Outcome.HOME_WIN)
    pnl_draw = b.settle(Outcome.DRAW)
    pnl_away = b.settle(Outcome.AWAY_WIN)
    assert pnl_home == pytest.approx(pnl_draw)
    assert pnl_draw == pytest.approx(pnl_away)
    assert pnl_home == pytest.approx(10.0 * (2.0 - 1.5) / 1.5)  # ~3.333


def test_commission_applied_to_net_winnings_only():
    b = PaperBroker(commission=0.05)
    b.back(Outcome.HOME_WIN, stake=10.0, odds=2.0)
    assert b.settle(Outcome.HOME_WIN) == pytest.approx(10.0 * 0.95)  # winnings taxed
    assert b.settle(Outcome.DRAW) == pytest.approx(-10.0)            # loss untaxed


def test_settlement_does_not_consume_positions():
    # settle() is a pure what-if over recorded bets; can be called repeatedly.
    b = PaperBroker(commission=0.0)
    b.back(Outcome.HOME_WIN, stake=5.0, odds=3.0)
    assert b.settle(Outcome.HOME_WIN) == pytest.approx(10.0)
    assert b.settle(Outcome.HOME_WIN) == pytest.approx(10.0)


def test_worst_and_best_case_pnl():
    b = PaperBroker(commission=0.0)
    b.back(Outcome.HOME_WIN, stake=10.0, odds=2.0)
    assert b.worst_case_pnl() == pytest.approx(-10.0)
    assert b.best_case_pnl() == pytest.approx(10.0)
