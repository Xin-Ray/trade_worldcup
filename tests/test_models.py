"""Tests for ProbabilityModel implementations and the model registry."""

import pytest

from wcbet.common.types import (
    GameTick,
    MarketSnapshot,
    MatchState,
    Outcome,
    PriceLevel,
    RunnerPrice,
)
from wcbet.models.base import ModelRegistry
from wcbet.models.inplay import InPlayPoissonModel
from wcbet.models.market import MarketImpliedModel


def _tick(minute, sh, sa, home_red=0, away_red=0, market=None):
    state = MatchState(
        timestamp=float(minute),
        minute=minute,
        home_score=sh,
        away_score=sa,
        home_red_cards=home_red,
        away_red_cards=away_red,
    )
    if market is None:
        market = MarketSnapshot(timestamp=float(minute), runners={})
    return GameTick(timestamp=float(minute), market=market, state=state)


def _market(h_back, d_back, a_back):
    def rp(p):
        return RunnerPrice(best_back=PriceLevel(p, 100.0), best_lay=PriceLevel(p, 100.0))

    return MarketSnapshot(
        timestamp=0.0,
        runners={
            Outcome.HOME_WIN: rp(h_back),
            Outcome.DRAW: rp(d_back),
            Outcome.AWAY_WIN: rp(a_back),
        },
    )


# --- InPlayPoissonModel ---------------------------------------------------

def test_inplay_full_time_reflects_current_score():
    model = InPlayPoissonModel(mu_home=1.5, mu_away=1.1)
    probs = model.predict(_tick(minute=90, sh=1, sa=0))
    assert probs.home_win == pytest.approx(1.0)


def test_inplay_strong_favourite_leads_early():
    model = InPlayPoissonModel(mu_home=2.2, mu_away=0.5)
    probs = model.predict(_tick(minute=1, sh=0, sa=0))
    assert probs.home_win > 0.5
    assert probs.home_win > probs.away_win
    assert probs.total == pytest.approx(1.0)


def test_inplay_red_card_to_away_helps_home():
    model = InPlayPoissonModel(mu_home=1.3, mu_away=1.3)
    base = model.predict(_tick(minute=30, sh=0, sa=0))
    with_red = model.predict(_tick(minute=30, sh=0, sa=0, away_red=1))
    assert with_red.home_win > base.home_win


# --- MarketImpliedModel ---------------------------------------------------

def test_market_model_normalizes_and_orders_by_price():
    model = MarketImpliedModel()
    market = _market(1.9, 3.8, 4.5)  # home shortest -> most likely
    probs = model.predict(_tick(minute=10, sh=0, sa=0, market=market))
    assert probs.total == pytest.approx(1.0)
    assert probs.home_win > probs.draw
    assert probs.home_win > probs.away_win


# --- ModelRegistry --------------------------------------------------------

def test_registry_runs_all_models_on_one_tick():
    reg = ModelRegistry()
    reg.register(InPlayPoissonModel(mu_home=1.5, mu_away=1.0, name="poisson"))
    reg.register(MarketImpliedModel(name="market"))
    tick = _tick(minute=10, sh=0, sa=0, market=_market(2.0, 3.5, 4.0))
    results = reg.predict_all(tick)
    assert set(results) == {"poisson", "market"}
    for probs in results.values():
        assert probs.total == pytest.approx(1.0)


def test_registry_rejects_duplicate_names():
    reg = ModelRegistry()
    reg.register(MarketImpliedModel(name="market"))
    with pytest.raises(ValueError):
        reg.register(MarketImpliedModel(name="market"))
