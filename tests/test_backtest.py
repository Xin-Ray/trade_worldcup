"""Integration tests: the backtest must reproduce the honest market-efficiency law.

  - Efficient market  -> even a perfect (oracle) model finds NO value after the
    vig, so it never bets and P&L is exactly zero.
  - Mispriced market  -> the oracle has a genuine edge and is profitable.
"""

import numpy as np
import pytest

from wcbet.common.types import Outcome
from wcbet.models.inplay import InPlayPoissonModel
from wcbet.models.market import MarketImpliedModel
from wcbet.backtest.runner import run_backtest
from wcbet.backtest.simulator import MarketConfig, simulate_match
from wcbet.strategy.engine import StrategyConfig


def _make_matches(market_cfg, n=400, seed=123):
    rng = np.random.default_rng(seed)
    matches = []
    for _ in range(n):
        mu_h = float(rng.uniform(0.8, 2.6))
        mu_a = float(rng.uniform(0.6, 2.0))
        matches.append(simulate_match(mu_h, mu_a, rng, market_cfg))
    return matches


def _oracle(match):
    return InPlayPoissonModel(match.true_mu_home, match.true_mu_away)


def test_oracle_cannot_beat_an_efficient_market():
    matches = _make_matches(MarketConfig(overround=0.05))
    report = run_backtest(matches, _oracle, StrategyConfig(enable_greenup=False))
    assert report.n_bets == 0
    assert report.total_pnl == pytest.approx(0.0)


def test_oracle_profits_from_a_mispriced_market():
    # Market under-rates the draw -> generous draw odds -> the truth-knower wins.
    bias = {Outcome.HOME_WIN: 1.1, Outcome.DRAW: 0.7, Outcome.AWAY_WIN: 1.1}
    matches = _make_matches(MarketConfig(overround=0.05, bias=bias))
    report = run_backtest(matches, _oracle, StrategyConfig(enable_greenup=False))
    assert report.n_bets > 0
    assert report.total_pnl > 0.0
    assert report.roi > 0.0


def test_report_carries_calibration_metrics():
    matches = _make_matches(MarketConfig(), n=50)
    report = run_backtest(matches, lambda m: MarketImpliedModel(), StrategyConfig())
    assert 0.0 <= report.brier <= 2.0
    assert report.log_loss > 0.0
    assert report.n_matches == 50
