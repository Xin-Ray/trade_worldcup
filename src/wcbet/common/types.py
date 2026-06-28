"""Core data types shared across the system.

These are pure data containers (no business logic) describing the two feeds we
ingest and the unified state we trade on:

  - ``MatchState``      : live football state (score / minute / red cards) from
                          the football-data feed.
  - ``RunnerPrice`` /
    ``MarketSnapshot``  : Betfair exchange back/lay prices for the 1X2 market.
  - ``GameTick``        : a time-aligned (market + match-state) pair — the unit
                          the models and strategy engine consume.
  - ``Outcome``         : the three 1X2 selections (home win / draw / away win).
  - ``Probabilities``   : a normalised win/draw/loss distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Outcome(str, Enum):
    """The three selections of a football 1X2 (match-odds) market."""

    HOME_WIN = "HOME_WIN"
    DRAW = "DRAW"
    AWAY_WIN = "AWAY_WIN"


@dataclass(frozen=True)
class Probabilities:
    """A win/draw/loss probability distribution for the 1X2 market.

    Values are *not* auto-normalised on construction; use :meth:`normalized`
    when a proper distribution is required.
    """

    home_win: float
    draw: float
    away_win: float

    def as_dict(self) -> dict[Outcome, float]:
        return {
            Outcome.HOME_WIN: self.home_win,
            Outcome.DRAW: self.draw,
            Outcome.AWAY_WIN: self.away_win,
        }

    def get(self, outcome: Outcome) -> float:
        return self.as_dict()[outcome]

    @property
    def total(self) -> float:
        return self.home_win + self.draw + self.away_win

    def normalized(self) -> "Probabilities":
        t = self.total
        if t <= 0:
            raise ValueError("cannot normalize non-positive total probability")
        return Probabilities(self.home_win / t, self.draw / t, self.away_win / t)


@dataclass(frozen=True)
class PriceLevel:
    """A single price/size level on the exchange ladder."""

    price: float  # decimal odds
    size: float   # available stake (matched-able amount) at this price


@dataclass(frozen=True)
class RunnerPrice:
    """Best back/lay prices for one runner (selection).

    On a betting exchange you *back* (bet for) at the best back price and *lay*
    (bet against) at the best lay price. ``None`` means no price is offered on
    that side.
    """

    best_back: Optional[PriceLevel] = None
    best_lay: Optional[PriceLevel] = None


@dataclass(frozen=True)
class MarketSnapshot:
    """A point-in-time view of the 1X2 exchange market."""

    timestamp: float  # unix epoch seconds
    runners: dict[Outcome, RunnerPrice] = field(default_factory=dict)


@dataclass(frozen=True)
class MatchState:
    """Live football match state from the sports-data feed."""

    timestamp: float
    minute: int
    home_score: int
    away_score: int
    home_red_cards: int = 0
    away_red_cards: int = 0
    in_play: bool = True

    @property
    def total_minutes_remaining(self) -> float:
        """Naive regulation-time remaining (90 minutes baseline, clamped >= 0)."""
        return max(0.0, 90.0 - self.minute)


@dataclass(frozen=True)
class GameTick:
    """A time-aligned market snapshot plus the match state at that instant."""

    timestamp: float
    market: MarketSnapshot
    state: MatchState
