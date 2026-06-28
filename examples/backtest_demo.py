"""Backtest / model-comparison demo (Phase 3).

Runs many synthetic matches under two market regimes and compares an *oracle*
in-play model (which knows the true team strengths — the best any model could
hope to be) against the *market baseline* (which just re-quotes the book). It
prints calibration (Brier / log-loss) and trading results (bets, ROI, P&L,
max drawdown).

The honest lesson it makes concrete:
  * EFFICIENT market  -> nobody beats it; even the oracle never finds value and
    P&L is zero. Brier of oracle == Brier of market (both equal the truth).
  * MISPRICED market  -> only a model that genuinely differs from the book
    (the oracle) finds value and profits; the market baseline never bets because
    it cannot disagree with itself.

Run:  python examples/backtest_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from wcbet.common.types import Outcome  # noqa: E402
from wcbet.models.inplay import InPlayPoissonModel  # noqa: E402
from wcbet.models.market import MarketImpliedModel  # noqa: E402
from wcbet.backtest.runner import run_backtest  # noqa: E402
from wcbet.backtest.simulator import MarketConfig, simulate_match  # noqa: E402
from wcbet.strategy.engine import StrategyConfig  # noqa: E402

N_MATCHES = 600
SEED = 2026


def make_matches(market_cfg):
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(N_MATCHES):
        mu_h = float(rng.uniform(0.8, 2.6))
        mu_a = float(rng.uniform(0.6, 2.0))
        out.append(simulate_match(mu_h, mu_a, rng, market_cfg))
    return out


def oracle(match):
    return InPlayPoissonModel(match.true_mu_home, match.true_mu_away)


def market(_match):
    return MarketImpliedModel()


HEADER = f"{'model':<18}{'Brier':>8}{'logloss':>9}{'bets':>6}{'ROI':>9}{'P&L':>10}{'maxDD':>9}"


def show(title, matches):
    cfg = StrategyConfig(enable_greenup=False)  # measure raw edge
    print("\n" + title)
    print("-" * len(HEADER))
    print(HEADER)
    print("-" * len(HEADER))
    for name, factory in (("oracle_inplay", oracle), ("market_baseline", market)):
        r = run_backtest(matches, factory, cfg, name=name)
        roi = f"{r.roi:+.1%}" if r.n_bets else "    -"
        print(f"{r.name:<18}{r.brier:>8.4f}{r.log_loss:>9.4f}{r.n_bets:>6}"
              f"{roi:>9}{r.total_pnl:>10.2f}{r.max_drawdown:>9.2f}")


def main():
    print("=" * 78)
    print(f" 回测模型对比 — {N_MATCHES} 场合成比赛, 每场 stake=¼-Kelly, commission=5%")
    print("=" * 78)

    show("机制 A: 高效市场 (de-vig == 真实概率)", make_matches(MarketConfig(overround=0.05)))

    bias = {Outcome.HOME_WIN: 1.1, Outcome.DRAW: 0.7, Outcome.AWAY_WIN: 1.1}
    show("机制 B: 有偏市场 (市场低估平局 -> 平局赔率偏高)",
         make_matches(MarketConfig(overround=0.05, bias=bias)))

    print(
        "\n结论:\n"
        " • 高效市场:oracle 也找不到 value(0 bets, P&L=0)—— 抽水让'真实=市场'无利可图。\n"
        " • 有偏市场:oracle(真实概率)在被低估的平局上有 edge -> 正 ROI;市场基线永远不下注\n"
        "   (它无法跟自己分歧)。\n"
        " • 关键:能否盈利 = 你的模型能否系统性地偏离并战胜市场报价。这正是实盘要用真实\n"
        "   历史数据回测验证的东西(把 simulate_match 换成历史流回放即可)。"
    )


if __name__ == "__main__":
    main()
