"""Estimate a fair price for an exchange runner from its best back/lay.

On the exchange the back/lay spread brackets a near-fair probability. We take a
**size-weighted blend of the back- and lay-implied probabilities**: each side's
implied probability (``1/odds``) is weighted by the size resting on that side,
so when far more money is queued on (say) the lay side the fair estimate is
pulled toward the lay-implied probability. With equal sizes this is the simple
mid of the two implied probabilities.
"""

from __future__ import annotations

from wcbet.common.types import RunnerPrice


def fair_probability(runner: RunnerPrice) -> float:
    """Size-weighted fair probability implied by best back/lay."""
    back, lay = runner.best_back, runner.best_lay
    if back is None and lay is None:
        raise ValueError("runner has neither a back nor a lay price")
    if back is None:
        return 1.0 / lay.price
    if lay is None:
        return 1.0 / back.price

    p_back, p_lay = 1.0 / back.price, 1.0 / lay.price
    w = back.size + lay.size
    if w <= 0.0:
        return 0.5 * (p_back + p_lay)
    return (p_back * back.size + p_lay * lay.size) / w


def fair_odds(runner: RunnerPrice) -> float:
    """Fair decimal odds = 1 / :func:`fair_probability`."""
    p = fair_probability(runner)
    if p <= 0.0:
        raise ValueError("non-positive fair probability")
    return 1.0 / p
