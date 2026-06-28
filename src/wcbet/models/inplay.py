"""In-play Poisson (Dixon-Robinson style) win/draw/loss model.

Seeded with each team's **full-match goal expectation** (``mu_home`` /
``mu_away`` — e.g. from an Elo or Dixon-Coles pre-match prior). For a given
tick it:

  1. scales the rates by the fraction of the match still to play
     (``minutes_remaining / 90``) to get the *remaining* goal intensities;
  2. adjusts those intensities for red cards (a sent-off team scores less, its
     opponent more);
  3. conditions on the **current score** via
     :func:`wcbet.models.poisson.inplay_outcome_probabilities`.

As the match winds down the remaining intensities shrink and the live score
dominates the probabilities — exactly the dynamic in the user's example
(a level score late lifts the draw probability).
"""

from __future__ import annotations

from wcbet.common.types import GameTick, Probabilities
from wcbet.models.poisson import inplay_outcome_probabilities

_FULL_MATCH_MINUTES = 90.0


class InPlayPoissonModel:
    def __init__(
        self,
        mu_home: float,
        mu_away: float,
        red_card_factor: float = 0.20,
        name: str = "inplay_poisson",
    ) -> None:
        if mu_home <= 0.0 or mu_away <= 0.0:
            raise ValueError("goal expectations must be positive")
        self.mu_home = mu_home
        self.mu_away = mu_away
        self.red_card_factor = red_card_factor
        self.name = name

    def _remaining_intensities(self, tick: GameTick) -> tuple[float, float]:
        frac = tick.state.total_minutes_remaining / _FULL_MATCH_MINUTES
        rem_home = self.mu_home * frac
        rem_away = self.mu_away * frac

        # Net red-card imbalance: each net card shifts intensity by the factor.
        net_home_down = tick.state.home_red_cards
        net_away_down = tick.state.away_red_cards
        rem_home *= (1.0 - self.red_card_factor) ** net_home_down
        rem_home *= (1.0 + self.red_card_factor) ** net_away_down
        rem_away *= (1.0 - self.red_card_factor) ** net_away_down
        rem_away *= (1.0 + self.red_card_factor) ** net_home_down
        return rem_home, rem_away

    def predict(self, tick: GameTick) -> Probabilities:
        rem_home, rem_away = self._remaining_intensities(tick)
        return inplay_outcome_probabilities(
            rem_home,
            rem_away,
            score_home=tick.state.home_score,
            score_away=tick.state.away_score,
        )
