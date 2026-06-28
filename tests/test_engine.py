"""Tests for the in-play value + green-up strategy engine."""

import pytest

from wcbet.common.types import (
    GameTick,
    MarketSnapshot,
    MatchState,
    Outcome,
    PriceLevel,
    Probabilities,
    RunnerPrice,
)
from wcbet.strategy.engine import InPlayValueStrategy, StrategyConfig


class ConstantModel:
    """Test double: returns a fixed probability regardless of the tick."""

    def __init__(self, probs, name="const"):
        self._p = probs
        self.name = name

    def predict(self, tick):
        return self._p


def _tick(minute, sh, sa, h, d, a):
    def rp(p):
        return RunnerPrice(
            best_back=PriceLevel(p, 200.0), best_lay=PriceLevel(round(p * 1.01, 4), 200.0)
        )

    market = MarketSnapshot(
        timestamp=float(minute),
        runners={Outcome.HOME_WIN: rp(h), Outcome.DRAW: rp(d), Outcome.AWAY_WIN: rp(a)},
    )
    state = MatchState(timestamp=float(minute), minute=minute, home_score=sh, away_score=sa)
    return GameTick(timestamp=float(minute), market=market, state=state)


def test_no_value_means_no_bet():
    # Model agrees with a fair-ish market -> no edge -> no trade.
    model = ConstantModel(Probabilities(0.5, 0.25, 0.25))
    ticks = [_tick(2, 0, 0, 2.0, 4.0, 4.0)]
    strat = InPlayValueStrategy(StrategyConfig(min_ev=0.03))
    broker, log = strat.run(ticks, model)
    assert not log.backed
    assert broker.settle(Outcome.HOME_WIN) == pytest.approx(0.0)


def test_backs_a_value_outcome():
    model = ConstantModel(Probabilities(0.75, 0.15, 0.10))
    ticks = [_tick(2, 0, 0, 1.55, 4.2, 7.5)]
    strat = InPlayValueStrategy(StrategyConfig(min_ev=0.03, kelly_fraction=0.25))
    broker, log = strat.run(ticks, model)
    assert log.backed
    assert log.back_outcome == Outcome.HOME_WIN
    assert log.stake > 0.0


def test_green_up_locks_profit_when_price_shortens():
    model = ConstantModel(Probabilities(0.85, 0.10, 0.05))
    ticks = [
        _tick(2, 0, 0, 1.55, 4.2, 7.5),     # back here
        _tick(20, 1, 0, 1.25, 6.0, 15.0),   # price shortens -> green-up
    ]
    strat = InPlayValueStrategy(
        StrategyConfig(min_ev=0.03, kelly_fraction=0.25, greenup_min_lock=0.2)
    )
    broker, log = strat.run(ticks, model)
    assert log.backed and log.hedged
    # Profit locked equally across all outcomes.
    pnls = [broker.settle(o) for o in Outcome]
    assert max(pnls) == pytest.approx(min(pnls))
    assert min(pnls) > 0.0


def test_disabling_green_up_keeps_the_naked_back():
    model = ConstantModel(Probabilities(0.85, 0.10, 0.05))
    ticks = [
        _tick(2, 0, 0, 1.55, 4.2, 7.5),
        _tick(20, 1, 0, 1.25, 6.0, 15.0),
    ]
    strat = InPlayValueStrategy(
        StrategyConfig(min_ev=0.03, enable_greenup=False)
    )
    broker, log = strat.run(ticks, model)
    assert log.backed and not log.hedged
    # Naked back: outcomes are not equalised.
    pnls = [broker.settle(o) for o in Outcome]
    assert max(pnls) != pytest.approx(min(pnls))
