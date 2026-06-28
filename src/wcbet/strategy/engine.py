"""In-play value + green-up strategy engine.

A deliberately simple, fully testable decision loop that captures the user's
idea end to end:

  1. **Enter** — when a model's probability beats the offered back price by at
     least ``min_ev``, back that outcome with a fraction-Kelly stake.
  2. **Lock** — once the backed price has shortened enough that a green-up would
     lock at least ``greenup_min_lock`` of profit, lay to hedge: the profit is
     then equal across every outcome, so a later swing (e.g. the opponent
     equalising) cannot turn the trade into a loss.

One position per match (the common in-play single-shot trade). Returns the
:class:`PaperBroker` (so the caller settles against the real result) plus a
:class:`TradeLog` describing what happened. Risk caps (max exposure, bankruptcy
guard) belong in a separate ``risk`` module; this engine focuses on entry/exit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from wcbet.common.types import GameTick, Outcome
from wcbet.execution.paper_broker import PaperBroker
from wcbet.models.base import ProbabilityModel
from wcbet.pricing.edge import value_backs
from wcbet.strategy.hedging import green_up_lay_stake, locked_profit
from wcbet.strategy.kelly import kelly_stake


@dataclass(frozen=True)
class StrategyConfig:
    bankroll: float = 100.0
    commission: float = 0.05
    kelly_fraction: float = 0.25
    min_ev: float = 0.03
    enable_greenup: bool = True
    greenup_min_lock: float = 0.5  # currency units of locked profit to trigger


@dataclass
class TradeLog:
    backed: bool = False
    back_outcome: Optional[Outcome] = None
    stake: float = 0.0
    back_odds: Optional[float] = None
    hedged: bool = False
    lay_stake: float = 0.0
    lay_odds: Optional[float] = None


class InPlayValueStrategy:
    def __init__(self, config: StrategyConfig = StrategyConfig()) -> None:
        self.cfg = config

    def run(
        self, ticks: list[GameTick], model: ProbabilityModel
    ) -> tuple[PaperBroker, TradeLog]:
        cfg = self.cfg
        broker = PaperBroker(bankroll=cfg.bankroll, commission=cfg.commission)
        log = TradeLog()

        for tick in ticks:
            probs = model.predict(tick)

            if not log.backed:
                backs = value_backs(probs, tick.market, min_ev=cfg.min_ev)
                if backs:
                    best = backs[0]
                    stake = kelly_stake(
                        best.model_prob, best.odds, cfg.bankroll, cfg.kelly_fraction
                    )
                    if stake > 0.0:
                        broker.back(best.outcome, stake, best.odds)
                        log.backed = True
                        log.back_outcome = best.outcome
                        log.stake = stake
                        log.back_odds = best.odds
                continue  # don't also hedge on the entry tick

            if cfg.enable_greenup and not log.hedged:
                runner = tick.market.runners.get(log.back_outcome)
                if runner is None or runner.best_lay is None:
                    continue
                lay_odds = runner.best_lay.price
                lock = locked_profit(
                    log.stake, log.back_odds, lay_odds, commission=cfg.commission
                )
                if lock >= cfg.greenup_min_lock and lock > 0.0:
                    lay_stake = green_up_lay_stake(log.stake, log.back_odds, lay_odds)
                    broker.lay(log.back_outcome, lay_stake, lay_odds)
                    log.hedged = True
                    log.lay_stake = lay_stake
                    log.lay_odds = lay_odds

        return broker, log
