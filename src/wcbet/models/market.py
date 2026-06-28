"""Market-implied baseline model.

Reads the exchange back/lay prices, converts each runner to a size-weighted
fair probability (:func:`wcbet.pricing.fair_price.fair_probability`) and
normalises across the three outcomes. This is the **honest baseline**: it does
not pretend to beat the market, it *is* the market. Any other model must
out-predict this to justify trading on an edge.
"""

from __future__ import annotations

from wcbet.common.types import GameTick, Outcome, Probabilities
from wcbet.pricing.fair_price import fair_probability


class MarketImpliedModel:
    def __init__(self, name: str = "market_implied") -> None:
        self.name = name

    def predict(self, tick: GameTick) -> Probabilities:
        runners = tick.market.runners
        raw = {o: fair_probability(runners[o]) for o in Outcome if o in runners}
        if set(raw) != set(Outcome):
            raise ValueError("market snapshot is missing one or more runners")
        return Probabilities(
            home_win=raw[Outcome.HOME_WIN],
            draw=raw[Outcome.DRAW],
            away_win=raw[Outcome.AWAY_WIN],
        ).normalized()
