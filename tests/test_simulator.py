"""Tests for the synthetic in-play match simulator."""

import numpy as np
import pytest

from wcbet.common.types import Outcome
from wcbet.models.market import MarketImpliedModel
from wcbet.models.poisson import inplay_outcome_probabilities
from wcbet.backtest.simulator import MarketConfig, simulate_match


def test_simulation_is_deterministic_for_a_given_seed():
    m1 = simulate_match(1.8, 1.0, np.random.default_rng(42), MarketConfig())
    m2 = simulate_match(1.8, 1.0, np.random.default_rng(42), MarketConfig())
    assert m1.result == m2.result
    assert (m1.final_home, m1.final_away) == (m2.final_home, m2.final_away)
    assert len(m1.ticks) == len(m2.ticks)


def test_result_matches_final_score():
    m = simulate_match(2.0, 0.8, np.random.default_rng(7), MarketConfig())
    if m.final_home > m.final_away:
        assert m.result == Outcome.HOME_WIN
    elif m.final_home == m.final_away:
        assert m.result == Outcome.DRAW
    else:
        assert m.result == Outcome.AWAY_WIN


def test_efficient_market_devigs_to_the_true_probabilities():
    mu_h, mu_a = 1.7, 1.1
    m = simulate_match(mu_h, mu_a, np.random.default_rng(3), MarketConfig(overround=0.06))
    model = MarketImpliedModel()
    tick = m.ticks[len(m.ticks) // 2]
    devig = model.predict(tick)
    frac = (90 - tick.state.minute) / 90
    true = inplay_outcome_probabilities(
        mu_h * frac, mu_a * frac, tick.state.home_score, tick.state.away_score
    )
    assert devig.home_win == pytest.approx(true.home_win, abs=1e-6)
    assert devig.draw == pytest.approx(true.draw, abs=1e-6)
    assert devig.away_win == pytest.approx(true.away_win, abs=1e-6)


def test_overround_makes_back_book_sum_above_one():
    m = simulate_match(1.5, 1.5, np.random.default_rng(1), MarketConfig(overround=0.08))
    tick = m.ticks[0]
    booksum = sum(1.0 / r.best_back.price for r in tick.market.runners.values())
    assert booksum > 1.0


def test_bias_shifts_market_away_from_truth():
    mu_h, mu_a = 1.5, 1.2
    bias = {Outcome.HOME_WIN: 1.4, Outcome.DRAW: 1.0, Outcome.AWAY_WIN: 1.0}
    m = simulate_match(
        mu_h, mu_a, np.random.default_rng(9), MarketConfig(overround=0.05, bias=bias)
    )
    model = MarketImpliedModel()
    tick = m.ticks[0]
    devig = model.predict(tick)
    frac = (90 - tick.state.minute) / 90
    true = inplay_outcome_probabilities(
        mu_h * frac, mu_a * frac, tick.state.home_score, tick.state.away_score
    )
    # Market over-rates the home team relative to the truth.
    assert devig.home_win > true.home_win


def test_strong_home_team_wins_more_often_over_many_matches():
    rng = np.random.default_rng(2024)
    wins = sum(
        simulate_match(2.5, 0.5, rng, MarketConfig()).result == Outcome.HOME_WIN
        for _ in range(300)
    )
    assert wins / 300 > 0.6
