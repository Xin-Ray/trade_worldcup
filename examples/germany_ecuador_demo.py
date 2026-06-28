"""End-to-end demo reproducing the user's Germany-vs-Ecuador scenario.

It feeds a hand-crafted in-play sequence (synthetic odds + score path, standing
in for the live Betfair + football feeds) through the full pipeline:

    market+state tick -> models (in-play Poisson vs market baseline)
                      -> edge / expected value
                      -> strategy (value back, then green-up to lock profit)
                      -> paper broker P&L

Story: Germany are strong favourites. We find value and back them. They go 1-0
up and the price shortens, so we GREEN-UP (lay) to lock profit across all
outcomes. Ecuador then equalise to 1-1 — but our profit is already locked, so
the equaliser cannot turn the trade into a loss. The demo prints the locked
worst/best-case P&L at every tick and a final counterfactual showing what NOT
hedging would have cost.

Run:  python examples/germany_ecuador_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Windows consoles default to cp1252; force UTF-8 so the report renders.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from wcbet.common.types import (  # noqa: E402
    GameTick,
    MarketSnapshot,
    MatchState,
    Outcome,
    PriceLevel,
    RunnerPrice,
)
from wcbet.execution.paper_broker import PaperBroker  # noqa: E402
from wcbet.models.inplay import InPlayPoissonModel  # noqa: E402
from wcbet.models.market import MarketImpliedModel  # noqa: E402
from wcbet.pricing.edge import value_backs  # noqa: E402
from wcbet.strategy.hedging import green_up_lay_stake, locked_profit  # noqa: E402
from wcbet.strategy.kelly import kelly_stake  # noqa: E402

COMMISSION = 0.05
BANKROLL = 100.0
KELLY_FRACTION = 0.25          # quarter-Kelly to absorb model error
MIN_EV = 0.03                  # only back a >=3% edge
GREENUP_MIN_LOCK = 1.0         # green-up once locked profit clears this (currency)


def tick(minute, sh, sa, h, d, a, away_red=0):
    """Build a GameTick; h/d/a are best *back* odds (lay assumed 1% worse)."""
    def rp(price):
        return RunnerPrice(
            best_back=PriceLevel(price, 200.0),
            best_lay=PriceLevel(round(price * 1.01, 3), 200.0),
        )

    market = MarketSnapshot(
        timestamp=float(minute),
        runners={
            Outcome.HOME_WIN: rp(h),
            Outcome.DRAW: rp(d),
            Outcome.AWAY_WIN: rp(a),
        },
    )
    state = MatchState(
        timestamp=float(minute),
        minute=minute,
        home_score=sh,
        away_score=sa,
        away_red_cards=away_red,
    )
    return GameTick(timestamp=float(minute), market=market, state=state)


# Synthetic in-play path: (minute, home_score, away_score, H_back, D_back, A_back)
SEQUENCE = [
    tick(2,  0, 0, 1.55, 4.20, 7.50),   # kickoff: Germany strong favourite
    tick(20, 1, 0, 1.28, 5.50, 13.0),   # Germany score -> price shortens
    tick(58, 1, 1, 1.95, 3.40, 6.50),   # Ecuador equalise -> home drifts, draw shortens
    tick(90, 1, 1, 1.001, 1000.0, 1000.0),  # full time 1-1 (draw)
]
FINAL_RESULT = Outcome.DRAW  # the match ends 1-1


def fmt_probs(p):
    return f"H {p.home_win:5.1%}  D {p.draw:5.1%}  A {p.away_win:5.1%}"


def main():
    germany = InPlayPoissonModel(mu_home=2.1, mu_away=0.55, name="inplay_poisson")
    market_model = MarketImpliedModel()

    broker = PaperBroker(bankroll=BANKROLL, commission=COMMISSION)
    naive = PaperBroker(bankroll=BANKROLL, commission=COMMISSION)  # never hedges
    back_odds = None  # remember our open Germany back price
    hedged = False

    print("=" * 78)
    print(" 世界杯赛中纸面交易 demo — Germany (home) vs Ecuador (away)")
    print(f"  bankroll={BANKROLL}  commission={COMMISSION:.0%}  "
          f"stake={KELLY_FRACTION:g}-Kelly  min_edge={MIN_EV:.0%}")
    print("=" * 78)

    for t in SEQUENCE:
        if t.state.minute >= 90:
            break
        s = t.state
        model_p = germany.predict(t)
        mkt_p = market_model.predict(t)
        h_back = t.market.runners[Outcome.HOME_WIN].best_back.price
        h_lay = t.market.runners[Outcome.HOME_WIN].best_lay.price

        print(f"\n[{s.minute:>2}']  score {s.home_score}-{s.away_score}    "
              f"market(back)  H {h_back}  D {t.market.runners[Outcome.DRAW].best_back.price}"
              f"  A {t.market.runners[Outcome.AWAY_WIN].best_back.price}")
        print(f"        model   {fmt_probs(model_p)}")
        print(f"        market  {fmt_probs(mkt_p)}")

        action = "hold"
        # 1) Open a value back on Germany if we have none yet.
        if back_odds is None:
            backs = value_backs(model_p, t.market, min_ev=MIN_EV)
            home_value = next((b for b in backs if b.outcome == Outcome.HOME_WIN), None)
            if home_value is not None:
                stake = kelly_stake(
                    home_value.model_prob, home_value.odds, BANKROLL, KELLY_FRACTION
                )
                broker.back(Outcome.HOME_WIN, stake, home_value.odds)
                naive.back(Outcome.HOME_WIN, stake, home_value.odds)
                back_odds = home_value.odds
                action = (f"BACK Germany {stake:.2f} @ {home_value.odds}  "
                          f"(EV {home_value.ev:+.0%})")
        # 2) Green-up once the price has shortened enough to lock real profit.
        elif not hedged:
            lock = locked_profit(stake, back_odds, h_lay, commission=COMMISSION)
            if lock >= GREENUP_MIN_LOCK:
                lay_stake = green_up_lay_stake(stake, back_odds, h_lay)
                broker.lay(Outcome.HOME_WIN, lay_stake, h_lay)
                hedged = True
                action = (f"GREEN-UP: lay {lay_stake:.2f} @ {h_lay}  "
                          f"-> lock ~{lock:.2f} on every outcome")

        print(f"        action: {action}")
        print(f"        locked P&L now -> worst {broker.worst_case_pnl():+.2f} / "
              f"best {broker.best_case_pnl():+.2f}")

    # Settlement
    print("\n" + "=" * 78)
    print(f" FULL TIME 1-1  (result: {FINAL_RESULT.value})")
    print(f"  Hedged strategy   P&L: {broker.settle(FINAL_RESULT):+.2f}")
    print(f"  Naive (no hedge)  P&L: {naive.settle(FINAL_RESULT):+.2f}")
    print("=" * 78)
    print(
        "\n要点:进球后 green-up 把利润锁在所有结果上;厄瓜多尔扳平也无法把这笔交易变成亏损。\n"
        "不对冲的版本则把浮盈又吐了回去 —— 这正是'减少亏损概率'的来源。\n"
        "注意:真实盈利仍取决于模型是否真有 edge(此处 mu 是给定的;实盘需回测验证)。"
    )


if __name__ == "__main__":
    main()
