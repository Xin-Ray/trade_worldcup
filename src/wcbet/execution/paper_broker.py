"""Paper-trading broker: record back/lay bets and compute settlement P&L.

This is the accounting core (no network, no real money). It records bets and,
for any hypothetical winning outcome, computes the net market P&L applying
exchange **commission on net winnings only**. ``settle`` is a pure what-if over
the recorded bets, so callers can probe every outcome (e.g. to show locked
profit after a green-up, or worst/best case exposure).

Limitations to keep honest (per the plan): this does *not* model the in-play
bet delay, queue position, or your own market impact. A live-faithful broker
adds those; here fills are assumed at the requested price.
"""

from __future__ import annotations

from dataclasses import dataclass

from wcbet.common.types import Outcome


@dataclass(frozen=True)
class Bet:
    side: str        # "BACK" or "LAY"
    outcome: Outcome
    stake: float     # backer's stake (for a lay, the amount backed against you)
    odds: float      # decimal odds


class PaperBroker:
    def __init__(self, bankroll: float = 1000.0, commission: float = 0.05) -> None:
        if not 0.0 <= commission < 1.0:
            raise ValueError(f"commission must be in [0, 1), got {commission}")
        self.bankroll = bankroll
        self.commission = commission
        self.bets: list[Bet] = []

    def back(self, outcome: Outcome, stake: float, odds: float) -> None:
        if stake < 0.0 or odds <= 1.0:
            raise ValueError("invalid back bet")
        self.bets.append(Bet("BACK", outcome, stake, odds))

    def lay(self, outcome: Outcome, stake: float, odds: float) -> None:
        if stake < 0.0 or odds <= 1.0:
            raise ValueError("invalid lay bet")
        self.bets.append(Bet("LAY", outcome, stake, odds))

    @staticmethod
    def _bet_pnl(bet: Bet, winner: Outcome) -> float:
        won = bet.outcome == winner
        if bet.side == "BACK":
            return bet.stake * (bet.odds - 1.0) if won else -bet.stake
        # LAY: you are the bookmaker for this selection.
        return -bet.stake * (bet.odds - 1.0) if won else bet.stake

    def settle(self, winner: Outcome) -> float:
        """Net market P&L if ``winner`` wins (commission on net winnings only)."""
        gross = sum(self._bet_pnl(b, winner) for b in self.bets)
        if gross > 0.0:
            return gross * (1.0 - self.commission)
        return gross

    def worst_case_pnl(self) -> float:
        return min(self.settle(o) for o in Outcome)

    def best_case_pnl(self) -> float:
        return max(self.settle(o) for o in Outcome)
