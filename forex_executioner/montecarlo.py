"""Monte Carlo: reshuffle trade sequences to expose sequencing/tail risk.

Resamples the trade PnL list with replacement (and optionally perturbs costs),
rebuilds equity curves, and reports the distribution of final returns and max
drawdowns. The 5th-percentile outcome is the realistic worst case to plan for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MonteCarloResult:
    final_returns: np.ndarray      # per-sim total return
    max_drawdowns: np.ndarray      # per-sim max drawdown (negative)
    n_sims: int
    seed: int

    def summary(self, initial_equity: float = 10_000.0) -> str:
        fr, md = self.final_returns, self.max_drawdowns
        pct = lambda a, q: float(np.percentile(a, q))
        # Drawdowns are ≤ 0: the severe tail is the LOW percentile (p5).
        return (
            f"Monte Carlo ({self.n_sims} sims, seed {self.seed}):\n"
            f"  final equity  : median {initial_equity * (1 + pct(fr, 50)):,.0f} | "
            f"p5 {initial_equity * (1 + pct(fr, 5)):,.0f} | "
            f"p95 {initial_equity * (1 + pct(fr, 95)):,.0f}\n"
            f"  total return  : median {pct(fr, 50):.1%} | "
            f"p5 {pct(fr, 5):.1%} | p95 {pct(fr, 95):.1%}\n"
            f"  max drawdown  : median {pct(md, 50):.1%} | "
            f"p5 {pct(md, 5):.1%} (severe) | worst {md.min():.1%}\n"
            f"  P(return<0)   : {(fr < 0).mean():.1%} | "
            f"P(maxDD worse than -25%) : {(md < -0.25).mean():.1%}"
        )


def run_monte_carlo(
    trades: pd.DataFrame,
    n_sims: int = 2000,
    seed: int = 7,
    cost_shock_pips: float = 0.0,
    pip_size_val: float = 0.0001,
) -> MonteCarloResult:
    """Resample round-trip trade PnLs; optionally add extra cost per trade."""
    if trades is None or len(trades) == 0:
        raise ValueError("no trades to resample")
    pnl = trades["pnl"].to_numpy(dtype=float)
    units = (
        trades["units"].to_numpy(dtype=float)
        if "units" in trades.columns
        else np.ones(len(pnl))
    )
    extra = cost_shock_pips * pip_size_val * units  # USD shock per trade
    rng = np.random.default_rng(seed)
    base = float(trades.attrs.get("initial_equity", 10_000.0))

    n = len(pnl)
    finals = np.empty(n_sims)
    mdds = np.empty(n_sims)
    for s in range(n_sims):
        idx = rng.integers(0, n, size=n)
        path = pnl[idx] - extra[idx]
        # Equity curve starts at the account balance (never at 0 — drawdown
        # ratios against a zero/negative peak are meaningless).
        equity = base + np.concatenate([[0.0], np.cumsum(path)])
        peak = np.maximum.accumulate(equity)
        dd = equity / peak - 1.0
        finals[s] = path.sum()
        mdds[s] = float(dd.min()) if len(dd) else 0.0

    return MonteCarloResult(
        final_returns=finals / base,
        max_drawdowns=mdds,
        n_sims=n_sims,
        seed=seed,
    )
