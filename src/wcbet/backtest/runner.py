"""Backtest runner: evaluate a model (and a strategy) across many matches.

For each match it (1) collects the model's per-tick predictions to score
calibration (Brier / log-loss) against the realised result, and (2) runs the
in-play value + green-up strategy and settles the P&L. Results aggregate into a
:class:`ModelReport` — the artefact that answers "does this model actually have
an edge, and does trading it make money after commission?".

The model is supplied via a ``make_model(match) -> ProbabilityModel`` factory so
per-match models (e.g. an in-play model seeded with that match's team strengths)
work alongside stateless ones (e.g. the market baseline).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from wcbet.backtest.metrics import mean_brier, mean_log_loss
from wcbet.backtest.simulator import SimMatch
from wcbet.common.types import Probabilities
from wcbet.models.base import ProbabilityModel
from wcbet.strategy.engine import InPlayValueStrategy, StrategyConfig

MakeModel = Callable[[SimMatch], ProbabilityModel]


@dataclass(frozen=True)
class ModelReport:
    name: str
    n_matches: int
    brier: float
    log_loss: float
    n_bets: int
    total_staked: float
    total_pnl: float
    roi: float                 # total_pnl / total_staked (0.0 if nothing staked)
    avg_pnl_per_match: float
    max_drawdown: float        # largest peak-to-trough drop of cumulative P&L


def _max_drawdown(pnls: list[float]) -> float:
    peak = 0.0
    cum = 0.0
    worst = 0.0
    for x in pnls:
        cum += x
        peak = max(peak, cum)
        worst = min(worst, cum - peak)
    return -worst  # report as a positive magnitude


def run_backtest(
    matches: list[SimMatch],
    make_model: MakeModel,
    strategy_config: StrategyConfig = StrategyConfig(),
    name: str = "model",
) -> ModelReport:
    strat = InPlayValueStrategy(strategy_config)

    preds: list[Probabilities] = []
    pred_outcomes = []
    pnls: list[float] = []
    n_bets = 0
    total_staked = 0.0
    total_pnl = 0.0

    for match in matches:
        model = make_model(match)

        for tick in match.ticks:
            preds.append(model.predict(tick))
            pred_outcomes.append(match.result)

        broker, log = strat.run(match.ticks, model)
        pnl = broker.settle(match.result)
        pnls.append(pnl)
        total_pnl += pnl
        if log.backed:
            n_bets += 1
            total_staked += log.stake

    roi = total_pnl / total_staked if total_staked > 0.0 else 0.0
    return ModelReport(
        name=name,
        n_matches=len(matches),
        brier=mean_brier(preds, pred_outcomes),
        log_loss=mean_log_loss(preds, pred_outcomes),
        n_bets=n_bets,
        total_staked=total_staked,
        total_pnl=total_pnl,
        roi=roi,
        avg_pnl_per_match=total_pnl / len(matches) if matches else 0.0,
        max_drawdown=_max_drawdown(pnls),
    )
