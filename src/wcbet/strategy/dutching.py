"""Dutching: split a single stake across several backed outcomes so the payout
is the same whichever of them wins.

Allocate stake in proportion to each outcome's implied probability
(``1/odds``)::

    stake_i  = total * (1/odds_i) / sum_j(1/odds_j)
    payout   = total / sum_j(1/odds_j)          # equal for every backed outcome

When the backed set covers **all** outcomes and ``sum_j(1/odds_j) < 1`` the
payout exceeds the outlay regardless of result — a guaranteed-profit
**arbitrage** (a Dutch across the whole book). Otherwise it is just an
equal-return allocation and you still carry the risk of an un-backed outcome.

This is the formal version of the user's example: spreading money across
home/draw/away at differing odds.
"""

from __future__ import annotations

from typing import Mapping

from wcbet.common.types import Outcome


def _booksum(odds: Mapping[Outcome, float]) -> float:
    return sum(1.0 / price for price in odds.values())


def dutch_stakes(
    odds: Mapping[Outcome, float], total_stake: float
) -> dict[Outcome, float]:
    """Allocate ``total_stake`` across ``odds`` for an equal payout."""
    if total_stake < 0.0:
        raise ValueError(f"total_stake must be >= 0, got {total_stake}")
    bs = _booksum(odds)
    return {o: total_stake * (1.0 / price) / bs for o, price in odds.items()}


def dutch_payout(odds: Mapping[Outcome, float], total_stake: float) -> float:
    """The (equal) gross return whichever backed outcome wins."""
    return total_stake / _booksum(odds)


def dutch_profit(odds: Mapping[Outcome, float], total_stake: float) -> float:
    """Net profit if a backed outcome wins (= payout - outlay)."""
    return dutch_payout(odds, total_stake) - total_stake


def is_arbitrage(odds: Mapping[Outcome, float]) -> bool:
    """True when backing the whole book guarantees profit (booksum < 1)."""
    return _booksum(odds) < 1.0
