"""Green-up hedging: lay an existing back bet to lock equal profit/loss across
both states of a selection (it wins vs it loses).

Given a back bet of ``back_stake`` at ``back_odds``, laying at the current
``lay_odds`` with::

    lay_stake = back_stake * back_odds / lay_odds

equalises the result whichever way the selection goes. The locked figure is::

    profit = back_stake * (back_odds - lay_odds) / lay_odds   (pre-commission)

If the odds **shortened** since you backed (``lay_odds < back_odds``) you lock a
profit; if they **drifted** (``lay_odds > back_odds``) you lock a loss. This is
exactly the user's "after the price moves, take the profit across all outcomes"
move. On an exchange, ``commission`` (a fraction, e.g. 0.05) is charged on net
winnings only — a locked loss is unaffected.
"""

from __future__ import annotations


def _apply_commission(profit: float, commission: float) -> float:
    """Commission is charged on net winnings only; losses pass through."""
    if commission < 0.0 or commission >= 1.0:
        raise ValueError(f"commission must be in [0, 1), got {commission}")
    return profit * (1.0 - commission) if profit > 0.0 else profit


def green_up_lay_stake(back_stake: float, back_odds: float, lay_odds: float) -> float:
    """Lay stake that equalises profit across both outcomes of the selection."""
    if back_stake < 0.0:
        raise ValueError(f"back_stake must be >= 0, got {back_stake}")
    if back_odds <= 1.0 or lay_odds <= 1.0:
        raise ValueError("decimal odds must be > 1")
    return back_stake * back_odds / lay_odds


def hedge_profit(
    back_stake: float,
    back_odds: float,
    lay_stake: float,
    lay_odds: float,
    commission: float = 0.0,
) -> tuple[float, float]:
    """Return ``(profit_if_selection_wins, profit_if_selection_loses)``.

    Works for any ``lay_stake`` (not only the green-up amount), so the strategy
    engine can evaluate partial hedges.
    """
    if_win = back_stake * (back_odds - 1.0) - lay_stake * (lay_odds - 1.0)
    if_lose = lay_stake - back_stake
    return _apply_commission(if_win, commission), _apply_commission(if_lose, commission)


def locked_profit(
    back_stake: float, back_odds: float, lay_odds: float, commission: float = 0.0
) -> float:
    """Equal profit (or loss) locked by a full green-up at ``lay_odds``."""
    gross = back_stake * (back_odds - lay_odds) / lay_odds
    return _apply_commission(gross, commission)
