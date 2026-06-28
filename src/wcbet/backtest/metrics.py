"""Forecast-evaluation metrics for probabilistic 1X2 predictions.

  - ``brier_score``  : multi-class Brier = sum over outcomes of (p - y)^2,
                       where y is 1 for the realised outcome else 0. Range [0, 2];
                       lower is better. A proper scoring rule.
  - ``log_loss``     : -log(probability assigned to the realised outcome), clipped
                       to keep it finite. Lower is better; punishes confident misses.
  - ``reliability``  : calibration curve for one outcome class — bins predictions
                       by forecast probability and reports observed frequency.

These drive the model-comparison report: a model only earns the right to be
traded if it beats the market baseline on these out-of-sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from wcbet.common.types import Outcome, Probabilities

_EPS = 1e-15


def brier_score(probs: Probabilities, outcome: Outcome) -> float:
    """Multi-class Brier score for a single prediction (lower is better)."""
    d = probs.as_dict()
    return sum((d[o] - (1.0 if o == outcome else 0.0)) ** 2 for o in Outcome)


def log_loss(probs: Probabilities, outcome: Outcome) -> float:
    """Negative log-likelihood of the realised outcome (clipped, lower better)."""
    p = max(_EPS, min(1.0, probs.get(outcome)))
    return -math.log(p)


def mean_brier(
    preds: Sequence[Probabilities], outcomes: Sequence[Outcome]
) -> float:
    if len(preds) != len(outcomes):
        raise ValueError("preds and outcomes must be the same length")
    if not preds:
        raise ValueError("need at least one prediction")
    return sum(brier_score(p, o) for p, o in zip(preds, outcomes)) / len(preds)


def mean_log_loss(
    preds: Sequence[Probabilities], outcomes: Sequence[Outcome]
) -> float:
    if len(preds) != len(outcomes):
        raise ValueError("preds and outcomes must be the same length")
    if not preds:
        raise ValueError("need at least one prediction")
    return sum(log_loss(p, o) for p, o in zip(preds, outcomes)) / len(preds)


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    predicted_mean: float  # mean forecast prob in the bin (nan if empty)
    observed_freq: float   # fraction that actually occurred (nan if empty)
    count: int


def reliability(
    preds: Sequence[Probabilities],
    outcomes: Sequence[Outcome],
    outcome: Outcome,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Calibration curve for ``outcome``: predicted prob vs observed frequency."""
    if len(preds) != len(outcomes):
        raise ValueError("preds and outcomes must be the same length")
    edges = [i / n_bins for i in range(n_bins + 1)]
    bins: list[ReliabilityBin] = []
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        ps, ys = [], []
        for p, o in zip(preds, outcomes):
            prob = p.get(outcome)
            # last bin is closed on the right so prob == 1.0 lands somewhere
            in_bin = lo <= prob < hi or (k == n_bins - 1 and prob == hi)
            if in_bin:
                ps.append(prob)
                ys.append(1.0 if o == outcome else 0.0)
        if ps:
            bins.append(
                ReliabilityBin(lo, hi, sum(ps) / len(ps), sum(ys) / len(ys), len(ps))
            )
        else:
            bins.append(ReliabilityBin(lo, hi, float("nan"), float("nan"), 0))
    return bins
