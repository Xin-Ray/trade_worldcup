"""Synthetic in-play match simulator.

Generates a full match (goal timeline + a sequence of in-play
:class:`GameTick`) so the whole pipeline can be validated and the model-vs-market
edge dynamics demonstrated **offline**, with no historical data or live feed.

The match outcome is simulated from the *true* goal expectations. The market
prices at each tick are built from the true in-play probabilities, optionally
**biased** away from the truth and inflated by an **overround** and a back/lay
**spread**:

  - ``MarketConfig()`` (default, no bias)  -> an *efficient* market: the de-vigged
    market exactly equals the truth, so even a perfect (oracle) model finds no
    value after the vig — the honest "you can't beat an efficient market" case.
  - ``MarketConfig(bias=...)``             -> a *mispriced* market: the de-vigged
    market differs from the truth, so a truth-knowing model has a real edge.

Determinism: pass a seeded ``numpy`` Generator; identical seeds reproduce the
match exactly (required for reproducible backtests).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from wcbet.common.types import (
    GameTick,
    MarketSnapshot,
    MatchState,
    Outcome,
    PriceLevel,
    RunnerPrice,
)
from wcbet.models.poisson import inplay_outcome_probabilities

_FULL = 90.0
_DEFAULT_SIZE = 200.0


@dataclass(frozen=True)
class MarketConfig:
    """How market prices deviate from the truth."""

    overround: float = 0.05                      # booksum = 1 + overround
    spread: float = 0.01                          # relative half-spread back<->lay
    noise_sd: float = 0.0                         # lognormal per-tick price noise
    bias: Optional[dict[Outcome, float]] = None   # multiplicative on true prob


@dataclass(frozen=True)
class SimMatch:
    ticks: list[GameTick]
    result: Outcome
    final_home: int
    final_away: int
    true_mu_home: float
    true_mu_away: float


def _result_from_score(home: int, away: int) -> Outcome:
    if home > away:
        return Outcome.HOME_WIN
    if home < away:
        return Outcome.AWAY_WIN
    return Outcome.DRAW


def _goal_minutes(mu: float, rng: np.random.Generator) -> list[int]:
    n = int(rng.poisson(mu))
    return sorted(int(x) for x in rng.integers(1, 91, size=n))


def _build_market(
    true_p: dict[Outcome, float],
    cfg: MarketConfig,
    timestamp: float,
    rng: np.random.Generator,
) -> MarketSnapshot:
    # 1) market's fair belief = true, optionally biased then renormalised
    bias = cfg.bias or {o: 1.0 for o in Outcome}
    fair = {o: true_p[o] * bias[o] for o in Outcome}
    if cfg.noise_sd > 0.0:
        fair = {o: fair[o] * math.exp(rng.normal(0.0, cfg.noise_sd)) for o in Outcome}
    s = sum(fair.values())
    fair = {o: v / s for o, v in fair.items()}

    # 2) overround inflates implied probs; spread separates back/lay around it
    runners: dict[Outcome, RunnerPrice] = {}
    for o in Outcome:
        center_implied = fair[o] * (1.0 + cfg.overround)
        back_implied = center_implied * (1.0 + cfg.spread)   # worse for backer
        lay_implied = center_implied * (1.0 - cfg.spread)
        runners[o] = RunnerPrice(
            best_back=PriceLevel(1.0 / back_implied, _DEFAULT_SIZE),
            best_lay=PriceLevel(1.0 / lay_implied, _DEFAULT_SIZE),
        )
    return MarketSnapshot(timestamp=timestamp, runners=runners)


def simulate_match(
    mu_home: float,
    mu_away: float,
    rng: np.random.Generator,
    market: MarketConfig = MarketConfig(),
    obs_every: int = 5,
) -> SimMatch:
    """Simulate one match and its in-play tick sequence."""
    home_goals = _goal_minutes(mu_home, rng)
    away_goals = _goal_minutes(mu_away, rng)

    minutes = [1] + list(range(obs_every, 90, obs_every))
    ticks: list[GameTick] = []
    for m in minutes:
        sh = sum(1 for g in home_goals if g <= m)
        sa = sum(1 for g in away_goals if g <= m)
        frac = (_FULL - m) / _FULL
        true_p = inplay_outcome_probabilities(
            mu_home * frac, mu_away * frac, sh, sa
        ).as_dict()
        snap = _build_market(true_p, market, timestamp=float(m), rng=rng)
        state = MatchState(timestamp=float(m), minute=m, home_score=sh, away_score=sa)
        ticks.append(GameTick(timestamp=float(m), market=snap, state=state))

    fh, fa = len(home_goals), len(away_goals)
    return SimMatch(
        ticks=ticks,
        result=_result_from_score(fh, fa),
        final_home=fh,
        final_away=fa,
        true_mu_home=mu_home,
        true_mu_away=mu_away,
    )
