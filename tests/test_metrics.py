"""Tests for forecast-evaluation metrics (Brier, log-loss, calibration)."""

import math

import pytest

from wcbet.common.types import Outcome, Probabilities
from wcbet.backtest.metrics import (
    brier_score,
    log_loss,
    mean_brier,
    mean_log_loss,
    reliability,
)


def test_brier_perfect_prediction_is_zero():
    p = Probabilities(1.0, 0.0, 0.0)
    assert brier_score(p, Outcome.HOME_WIN) == pytest.approx(0.0)


def test_brier_uniform_prediction_known_value():
    p = Probabilities(1 / 3, 1 / 3, 1 / 3)
    # (1-1/3)^2 + (1/3)^2 + (1/3)^2 = 6/9
    assert brier_score(p, Outcome.HOME_WIN) == pytest.approx(6 / 9)


def test_brier_worst_case_is_two():
    p = Probabilities(0.0, 0.0, 1.0)  # certain on the wrong outcome
    assert brier_score(p, Outcome.HOME_WIN) == pytest.approx(2.0)


def test_log_loss_perfect_is_zero():
    p = Probabilities(1.0, 0.0, 0.0)
    assert log_loss(p, Outcome.HOME_WIN) == pytest.approx(0.0, abs=1e-9)


def test_log_loss_even_chance_known_value():
    p = Probabilities(0.5, 0.5, 0.0)
    assert log_loss(p, Outcome.HOME_WIN) == pytest.approx(math.log(2.0))


def test_log_loss_clips_zero_probability():
    p = Probabilities(0.0, 0.5, 0.5)  # assigned 0 to the actual outcome
    # Should be large but finite, not inf.
    val = log_loss(p, Outcome.HOME_WIN)
    assert math.isfinite(val)
    assert val > 10.0


def test_lower_brier_for_the_better_forecaster():
    sharp = [Probabilities(0.8, 0.1, 0.1), Probabilities(0.1, 0.1, 0.8)]
    vague = [Probabilities(0.34, 0.33, 0.33), Probabilities(0.33, 0.33, 0.34)]
    outcomes = [Outcome.HOME_WIN, Outcome.AWAY_WIN]
    assert mean_brier(sharp, outcomes) < mean_brier(vague, outcomes)
    assert mean_log_loss(sharp, outcomes) < mean_log_loss(vague, outcomes)


def test_reliability_well_calibrated_home_prob():
    # Predict home_win = 0.5 every time; home actually wins half the time.
    preds = [Probabilities(0.5, 0.25, 0.25) for _ in range(10)]
    outcomes = [Outcome.HOME_WIN if i % 2 == 0 else Outcome.DRAW for i in range(10)]
    bins = reliability(preds, outcomes, Outcome.HOME_WIN, n_bins=10)
    populated = [b for b in bins if b.count > 0]
    assert len(populated) == 1
    b = populated[0]
    assert b.predicted_mean == pytest.approx(0.5)
    assert b.observed_freq == pytest.approx(0.5)
    assert b.count == 10
