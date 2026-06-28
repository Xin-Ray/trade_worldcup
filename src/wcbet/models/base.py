"""ProbabilityModel interface and a registry to run several models per tick.

Every model takes a :class:`GameTick` (aligned market + match state) and returns
a normalised :class:`Probabilities`. The registry runs a panel of models on the
same tick so they can be compared head-to-head (calibration, edge, P&L) — the
core of the "which model actually helps" deliverable.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from wcbet.common.types import GameTick, Probabilities


@runtime_checkable
class ProbabilityModel(Protocol):
    """A named model producing 1X2 probabilities from a game tick."""

    name: str

    def predict(self, tick: GameTick) -> Probabilities: ...


class ModelRegistry:
    """Holds a panel of named models and evaluates them together."""

    def __init__(self) -> None:
        self._models: dict[str, ProbabilityModel] = {}

    def register(self, model: ProbabilityModel) -> None:
        if model.name in self._models:
            raise ValueError(f"model name already registered: {model.name!r}")
        self._models[model.name] = model

    @property
    def names(self) -> list[str]:
        return list(self._models)

    def predict_all(self, tick: GameTick) -> dict[str, Probabilities]:
        return {name: m.predict(tick) for name, m in self._models.items()}
