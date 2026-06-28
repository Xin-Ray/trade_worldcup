"""Poisson goal model and in-play win/draw/loss conditioning.

Two pieces:

  - :func:`scoreline_matrix` — a pre-match joint distribution over scorelines
    from home/away goal expectations, with the **Dixon-Coles low-score
    correction** ``rho`` (which adjusts 0-0 / 1-0 / 0-1 / 1-1, where independent
    Poisson misfits real football).

  - :func:`inplay_outcome_probabilities` — the heart of the in-play model
    (Dixon & Robinson style): given the **remaining** goal intensities for the
    rest of the match and the **current score**, integrate additional goals as
    independent Poisson and collapse the resulting final scorelines into
    win/draw/loss. As time runs out the remaining intensities shrink toward 0
    and the current score dominates.

The remaining intensities are supplied by the caller (e.g. pre-match rate x
fraction-of-match-remaining, adjusted for red cards); this module is the pure
probability kernel.
"""

from __future__ import annotations

import math

from wcbet.common.types import Probabilities


def poisson_pmf(k: int, lam: float) -> float:
    """P(X = k) for X ~ Poisson(lam). Handles the degenerate lam == 0 case."""
    if k < 0:
        return 0.0
    if lam == 0.0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * lam ** k / math.factorial(k)


def _dixon_coles_tau(x: int, y: int, lh: float, la: float, rho: float) -> float:
    """Low-score dependence correction factor."""
    if x == 0 and y == 0:
        return 1.0 - lh * la * rho
    if x == 0 and y == 1:
        return 1.0 + lh * rho
    if x == 1 and y == 0:
        return 1.0 + la * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def scoreline_matrix(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 10,
    rho: float = 0.0,
) -> list[list[float]]:
    """Joint scoreline probabilities ``m[i][j] = P(home=i, away=j)``.

    With ``rho == 0`` this is an independent bivariate Poisson summing to 1
    (up to truncation at ``max_goals``). A non-zero ``rho`` applies the
    Dixon-Coles correction to the four lowest scorelines.
    """
    return [
        [
            poisson_pmf(i, lambda_home)
            * poisson_pmf(j, lambda_away)
            * _dixon_coles_tau(i, j, lambda_home, lambda_away, rho)
            for j in range(max_goals + 1)
        ]
        for i in range(max_goals + 1)
    ]


def inplay_outcome_probabilities(
    rem_lambda_home: float,
    rem_lambda_away: float,
    score_home: int,
    score_away: int,
    max_extra_goals: int = 15,
) -> Probabilities:
    """Win/draw/loss probabilities given remaining intensities and current score.

    Additional goals for each side are modelled as independent Poisson with the
    given remaining means; the outcome is decided by the final (current + extra)
    score.
    """
    home_pmf = [poisson_pmf(i, rem_lambda_home) for i in range(max_extra_goals + 1)]
    away_pmf = [poisson_pmf(j, rem_lambda_away) for j in range(max_extra_goals + 1)]

    p_home = p_draw = p_away = 0.0
    for i, ph in enumerate(home_pmf):
        if ph == 0.0:
            continue
        final_home = score_home + i
        for j, pa in enumerate(away_pmf):
            if pa == 0.0:
                continue
            final_away = score_away + j
            joint = ph * pa
            if final_home > final_away:
                p_home += joint
            elif final_home == final_away:
                p_draw += joint
            else:
                p_away += joint

    return Probabilities(p_home, p_draw, p_away).normalized()
