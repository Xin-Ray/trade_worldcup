"""Edge / expected-value: compare a model's probabilities to market prices.

The expected profit per unit staked on a back bet at decimal ``odds`` when the
true win probability is ``prob`` is::

    EV = prob * odds - 1

Positive EV (equivalently ``prob > 1/odds`` — the model probability exceeds the
market-implied probability) is the only honest source of long-run profit. The
strategy engine only stakes on outcomes whose EV clears a threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

from wcbet.common.types import MarketSnapshot, Outcome, Probabilities


def back_ev(prob: float, odds: float) -> float:
    """Expected profit per unit stake for a back bet (``prob*odds - 1``)."""
    return prob * odds - 1.0


@dataclass(frozen=True)
class ValueBack:
    """A back opportunity where the model probability beats the offered price."""

    outcome: Outcome
    odds: float          # best back odds available
    model_prob: float    # model's probability for this outcome
    ev: float            # expected profit per unit stake


def value_backs(
    model: Probabilities, market: MarketSnapshot, min_ev: float = 0.0
) -> list[ValueBack]:
    """Outcomes whose best-back EV under ``model`` is at least ``min_ev``.

    Returned highest-EV first.
    """
    out: list[ValueBack] = []
    for outcome, runner in market.runners.items():
        if runner.best_back is None:
            continue
        odds = runner.best_back.price
        prob = model.get(outcome)
        ev = back_ev(prob, odds)
        if ev >= min_ev:
            out.append(ValueBack(outcome, odds, prob, ev))
    out.sort(key=lambda v: v.ev, reverse=True)
    return out
