"""Convert bookmaker/exchange decimal odds into fair probabilities.

Raw implied probability is ``1 / decimal_odds``. Summed across the three 1X2
outcomes these exceed 1 — the excess is the bookmaker **overround** (vig). To
recover a fair distribution we strip the overround. Three methods, increasing
sophistication:

  - ``basic``  : multiplicative — divide each raw prob by the booksum. Spreads
                 the margin proportionally; ignores favourite-longshot bias.
  - ``power``  : raise each raw prob to a power ``k`` chosen so they sum to 1.
                 Down-weights longshots; usually beats ``basic``.
  - ``shin``   : models the margin as a proportion ``z`` of insider money;
                 penalises longshots via a closed-form per-outcome adjustment.

For the **Betfair exchange** itself the margin is tiny (it is really the
back/lay spread, not a bookmaker vig); prefer the back/lay mid as the fair
price there (see :mod:`wcbet.pricing.fair_price`). These methods matter most for
normalising *external bookmaker* odds.
"""

from __future__ import annotations

import math
from typing import Mapping

from scipy.optimize import brentq

from wcbet.common.types import Outcome, Probabilities

_FAIR_TOL = 1e-9


def implied_probabilities_raw(odds: Mapping[Outcome, float]) -> dict[Outcome, float]:
    """Raw implied probabilities (``1/odds``); these sum to >= 1 with overround."""
    return {outcome: 1.0 / price for outcome, price in odds.items()}


def booksum(odds: Mapping[Outcome, float]) -> float:
    """Sum of raw implied probabilities. ``booksum - 1`` is the overround."""
    return sum(1.0 / price for price in odds.values())


def _to_probabilities(d: Mapping[Outcome, float]) -> Probabilities:
    return Probabilities(
        home_win=d[Outcome.HOME_WIN],
        draw=d[Outcome.DRAW],
        away_win=d[Outcome.AWAY_WIN],
    )


def _basic(raw: Mapping[Outcome, float]) -> dict[Outcome, float]:
    total = sum(raw.values())
    return {o: p / total for o, p in raw.items()}


def _power(raw: Mapping[Outcome, float]) -> dict[Outcome, float]:
    outcomes = list(raw)
    values = [raw[o] for o in outcomes]  # each in (0, 1)

    def f(k: float) -> float:
        return sum(v ** k for v in values) - 1.0

    # f is strictly decreasing in k; f(small) ~ n-1 > 0, f(large) -> -1 < 0.
    k = brentq(f, 1e-6, 100.0)
    return {o: raw[o] ** k for o in outcomes}


def _shin(raw: Mapping[Outcome, float]) -> dict[Outcome, float]:
    outcomes = list(raw)
    b = sum(raw.values())
    r = [raw[o] for o in outcomes]

    def p_of_z(z: float) -> list[float]:
        return [
            (math.sqrt(z * z + 4.0 * (1.0 - z) * ri * ri / b) - z)
            / (2.0 * (1.0 - z))
            for ri in r
        ]

    def f(z: float) -> float:
        return sum(p_of_z(z)) - 1.0

    z = brentq(f, 0.0, 0.999999)
    probs = p_of_z(z)
    return {o: probs[i] for i, o in enumerate(outcomes)}


_METHODS = {"basic": _basic, "power": _power, "shin": _shin}


def remove_overround(
    odds: Mapping[Outcome, float], method: str = "basic"
) -> Probabilities:
    """Return a fair :class:`Probabilities` from decimal ``odds``.

    ``method`` is one of ``"basic"``, ``"power"``, ``"shin"``.
    """
    if method not in _METHODS:
        raise ValueError(
            f"unknown method {method!r}; expected one of {sorted(_METHODS)}"
        )
    raw = implied_probabilities_raw(odds)
    # A fair book (no overround) needs no adjustment; this also avoids
    # degenerate root-finding for power/shin when booksum == 1.
    if abs(sum(raw.values()) - 1.0) < _FAIR_TOL:
        return _to_probabilities(raw)
    return _to_probabilities(_METHODS[method](raw))
