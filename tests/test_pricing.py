"""Tests for exchange fair-price estimation and edge / expected-value math."""

import pytest

from wcbet.common.types import (
    MarketSnapshot,
    Outcome,
    PriceLevel,
    Probabilities,
    RunnerPrice,
)
from wcbet.pricing.fair_price import fair_probability, fair_odds
from wcbet.pricing.edge import back_ev, value_backs


def _runner(back, lay, back_size=100.0, lay_size=100.0):
    return RunnerPrice(
        best_back=PriceLevel(back, back_size),
        best_lay=PriceLevel(lay, lay_size),
    )


def test_fair_probability_is_between_back_and_lay_implied():
    rp = _runner(back=2.0, lay=2.1)
    fp = fair_probability(rp)
    assert 1 / 2.1 < fp < 1 / 2.0  # lay implies lower prob, back higher


def test_equal_size_fair_probability_is_simple_mid():
    rp = _runner(back=2.0, lay=2.0, back_size=50, lay_size=50)
    assert fair_probability(rp) == pytest.approx(0.5)
    assert fair_odds(rp) == pytest.approx(2.0)


def test_size_weighting_pulls_toward_the_heavier_side():
    # Much more size available to lay (back side thin) -> price pulled to lay implied.
    rp = _runner(back=2.0, lay=2.2, back_size=1.0, lay_size=1000.0)
    fp = fair_probability(rp)
    assert fp == pytest.approx(1 / 2.2, abs=0.01)


def test_back_ev_per_unit_stake():
    assert back_ev(prob=0.6, odds=2.0) == pytest.approx(0.2)
    assert back_ev(prob=0.5, odds=2.0) == pytest.approx(0.0)
    assert back_ev(prob=0.4, odds=2.0) == pytest.approx(-0.2)


def test_value_backs_finds_outcomes_where_model_beats_the_price():
    # Model thinks home is 0.60; best back 2.0 -> EV +0.2 (value). Draw/away priced fair.
    model = Probabilities(home_win=0.60, draw=0.25, away_win=0.15)
    market = MarketSnapshot(
        timestamp=0.0,
        runners={
            Outcome.HOME_WIN: _runner(2.0, 2.02),
            Outcome.DRAW: _runner(4.0, 4.1),
            Outcome.AWAY_WIN: _runner(6.6, 6.8),
        },
    )
    backs = value_backs(model, market, min_ev=0.01)
    assert [b.outcome for b in backs] == [Outcome.HOME_WIN]
    assert backs[0].ev == pytest.approx(0.20, abs=1e-6)
    assert backs[0].odds == pytest.approx(2.0)


def test_value_backs_empty_when_no_edge():
    model = Probabilities(home_win=0.5, draw=0.25, away_win=0.25)
    market = MarketSnapshot(
        timestamp=0.0,
        runners={
            Outcome.HOME_WIN: _runner(2.0, 2.02),
            Outcome.DRAW: _runner(4.0, 4.1),
            Outcome.AWAY_WIN: _runner(4.0, 4.1),
        },
    )
    assert value_backs(model, market, min_ev=0.01) == []
