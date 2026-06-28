"""Kelly-criterion staking.

For a single back bet at decimal ``odds`` with win probability ``prob``::

    b = odds - 1            # net odds (profit per unit staked)
    q = 1 - prob            # lose probability
    f* = (b * prob - q) / b # fraction of bankroll to stake

``f*`` maximises long-run logarithmic (geometric) growth of the bankroll. A
negative ``f*`` means there is no value — we clamp to 0 (you cannot "short" a
single back bet). Because in-play probabilities are *estimates*, full Kelly
over-bets badly when the edge is overestimated, so callers should use
``fraction < 1`` (½ or ¼ Kelly) to cut variance and absorb model error.

Note: this is the *fixed-odds* Kelly. On a peer-to-peer exchange you must also
account for commission, lay liability and limited liquidity at a price — see
the exchange-adjusted staking in :mod:`wcbet.strategy.engine` (later phase).
"""

from __future__ import annotations


def kelly_fraction(prob: float, odds: float, fraction: float = 1.0) -> float:
    """Fraction of bankroll to stake on a back bet (clamped to >= 0).

    Args:
        prob: your estimated win probability, in (0, 1).
        odds: decimal odds, must be > 1.
        fraction: Kelly multiplier (1.0 = full, 0.5 = half Kelly).
    """
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"prob must be in [0, 1], got {prob}")
    if odds <= 1.0:
        raise ValueError(f"decimal odds must be > 1, got {odds}")
    if fraction < 0.0:
        raise ValueError(f"fraction must be >= 0, got {fraction}")

    b = odds - 1.0
    q = 1.0 - prob
    f_star = (b * prob - q) / b
    if f_star <= 0.0:
        return 0.0
    return fraction * f_star


def kelly_stake(
    prob: float, odds: float, bankroll: float, fraction: float = 1.0
) -> float:
    """Absolute stake = :func:`kelly_fraction` * ``bankroll``."""
    if bankroll < 0.0:
        raise ValueError(f"bankroll must be >= 0, got {bankroll}")
    return kelly_fraction(prob, odds, fraction) * bankroll
