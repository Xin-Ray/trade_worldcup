"""Tests for the Poisson goal model and in-play win/draw/loss conditioning."""

import math

import pytest

from wcbet.models.poisson import (
    inplay_outcome_probabilities,
    scoreline_matrix,
)


def test_scoreline_matrix_sums_to_one():
    m = scoreline_matrix(lambda_home=1.5, lambda_away=1.2, max_goals=12)
    total = sum(sum(row) for row in m)
    assert total == pytest.approx(1.0, abs=1e-6)


def test_scoreline_zero_zero_probability_is_product_of_poisson_zeros():
    # Independent Poisson (no correction): P(0-0) = e^-lh * e^-la
    m = scoreline_matrix(lambda_home=1.5, lambda_away=1.2, max_goals=15, rho=0.0)
    assert m[0][0] == pytest.approx(math.exp(-1.5) * math.exp(-1.2), abs=1e-6)


def test_inplay_endpoint_no_time_left_uses_current_score():
    # No remaining goals -> outcome fully determined by current score.
    lead = inplay_outcome_probabilities(0.0, 0.0, score_home=1, score_away=0)
    assert lead.home_win == pytest.approx(1.0)
    assert lead.draw == pytest.approx(0.0)
    assert lead.away_win == pytest.approx(0.0)

    level = inplay_outcome_probabilities(0.0, 0.0, score_home=1, score_away=1)
    assert level.draw == pytest.approx(1.0)


def test_inplay_one_sided_remaining_intensity_known_answer():
    # Only home can still score (rem_away = 0), level at 0-0, rem_home = 1.0:
    #   home_win = P(h>=1) = 1 - e^-1 ;  draw = P(h=0) = e^-1
    probs = inplay_outcome_probabilities(1.0, 0.0, score_home=0, score_away=0)
    assert probs.home_win == pytest.approx(1.0 - math.exp(-1.0), abs=1e-6)
    assert probs.draw == pytest.approx(math.exp(-1.0), abs=1e-6)
    assert probs.away_win == pytest.approx(0.0, abs=1e-9)


def test_inplay_probabilities_sum_to_one():
    probs = inplay_outcome_probabilities(0.8, 0.7, score_home=1, score_away=1)
    assert probs.total == pytest.approx(1.0, abs=1e-6)


def test_symmetric_rates_and_level_score_are_symmetric():
    probs = inplay_outcome_probabilities(1.0, 1.0, score_home=0, score_away=0)
    assert probs.home_win == pytest.approx(probs.away_win, abs=1e-9)
    assert probs.draw > 0.0


def test_leader_has_majority_win_probability_late():
    # 1-0 up with little time left (small remaining intensities) -> > 50% win.
    probs = inplay_outcome_probabilities(0.2, 0.2, score_home=1, score_away=0)
    assert probs.home_win > 0.5
    assert probs.home_win > probs.away_win


def test_more_time_helps_the_trailing_team():
    # Trailing 0-1; with more remaining intensity the comeback (draw+win) grows.
    little = inplay_outcome_probabilities(0.3, 0.3, score_home=0, score_away=1)
    lots = inplay_outcome_probabilities(2.0, 2.0, score_home=0, score_away=1)
    comeback_little = little.home_win + little.draw
    comeback_lots = lots.home_win + lots.draw
    assert comeback_lots > comeback_little
