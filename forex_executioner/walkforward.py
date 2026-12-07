"""Walk-forward optimization: train on IS windows, test on unseen OOS segments.

Rolling windows (fixed length, sliding forward) — the recommended mode for
regime-sensitive strategies. Parameter selection maximizes Calmar on the
in-sample window (not raw return — raw-return optimization finds blow-up-prone
sets). We report Walk-Forward Efficiency (mean OOS Sharpe / mean IS Sharpe);
> 0.5 is considered robust, < 0.3 a sign of overfitting.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Type

import numpy as np
import pandas as pd

from forex_executioner.backtest import BacktestEngine, BacktestResult, CostModel
from forex_executioner.metrics import compute_stats
from forex_executioner.risk import RiskConfig
from forex_executioner.strategies import Strategy


@dataclass
class WalkForwardFold:
    fold: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    best_params: dict
    is_stats: dict
    oos_stats: dict


@dataclass
class WalkForwardResult:
    folds: list[WalkForwardFold]
    oos_equity: pd.Series            # stitched OOS equity curve
    oos_stats: dict
    wfe: float                       # mean OOS Sharpe / mean IS Sharpe
    oos_profitable_folds: int
    n_folds: int
    summary: str = ""

    @property
    def robust(self) -> bool:
        return (
            self.wfe >= 0.5
            and self.oos_profitable_folds / max(self.n_folds, 1) >= 0.6
        )


def _grid_combos(grid: dict[str, list]) -> list[dict]:
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*grid.values())]


def optimize_params(
    df: pd.DataFrame,
    strategy_cls: Type[Strategy],
    grid: dict[str, list],
    engine: BacktestEngine,
    objective: str = "calmar",
    min_trades: int = 20,
) -> tuple[dict, dict]:
    """Grid-search params on df; maximize `objective` from IS stats."""
    best_params, best_stats, best_score = {}, {}, -np.inf
    for params in _grid_combos(grid):
        strat = strategy_cls(**params)
        try:
            result = engine.run(df, strat.targets(df), stop_atr=strat.stop_atr)
        except Exception:
            continue
        stats = result.stats
        n_trades = stats.get("n_trades", 0)
        if n_trades < min_trades:
            continue
        if stats.get("halted"):
            continue
        score = stats.get(objective, -np.inf)
        if not np.isfinite(score):
            score = -np.inf
        if score > best_score:
            best_params, best_stats, best_score = params, stats, score
    return best_params, best_stats


def walk_forward(
    df: pd.DataFrame,
    strategy_cls: Type[Strategy],
    grid: dict[str, list],
    pair: str = "EURUSD",
    costs: CostModel | None = None,
    risk: RiskConfig | None = None,
    initial_equity: float = 10_000.0,
    n_folds: int = 5,
    is_bars: int | None = None,
    oos_bars: int | None = None,
    objective: str = "calmar",
    min_trades: int = 15,
) -> WalkForwardResult:
    """Rolling walk-forward: IS window of `is_bars`, OOS of `oos_bars`, slide by OOS."""
    n = len(df)
    if oos_bars is None:
        oos_bars = max(n // (n_folds + 4), 50)
    if is_bars is None:
        is_bars = oos_bars * 4
    if is_bars + oos_bars > n:
        raise ValueError(
            f"not enough data: need is_bars({is_bars})+oos_bars({oos_bars}) ≤ {n}"
        )

    engine = BacktestEngine(
        pair=pair, costs=costs, risk=risk, initial_equity=initial_equity
    )
    folds: list[WalkForwardFold] = []
    oos_equity_parts: list[pd.Series] = []
    is_sharpes: list[float] = []
    oos_sharpes: list[float] = []
    oos_profitable = 0
    running_equity = initial_equity

    for k in range(n_folds):
        is_start_i = k * oos_bars
        is_end_i = is_start_i + is_bars
        oos_end_i = is_end_i + oos_bars
        if oos_end_i > n:
            break
        is_df = df.iloc[is_start_i:is_end_i]
        oos_df = df.iloc[is_end_i:oos_end_i]

        best_params, is_stats = optimize_params(
            is_df, strategy_cls, grid, engine, objective, min_trades
        )
        if not best_params:
            continue

        # Freeze params → OOS (equity starts at running equity for stitching).
        oos_engine = BacktestEngine(
            pair=pair, costs=costs, risk=risk, initial_equity=running_equity
        )
        strat = strategy_cls(**best_params)
        oos_result: BacktestResult = oos_engine.run(
                oos_df, strat.targets(oos_df), stop_atr=strat.stop_atr
            )
        oos_stats = oos_result.stats

        oos_equity_parts.append(oos_result.equity)
        running_equity = float(oos_result.equity.iloc[-1])
        is_sharpes.append(is_stats.get("sharpe", 0.0))
        oos_sharpes.append(oos_stats.get("sharpe", 0.0))
        if oos_stats.get("total_return", -np.inf) > 0:
            oos_profitable += 1

        folds.append(
            WalkForwardFold(
                fold=k,
                is_start=is_df.index[0],
                is_end=is_df.index[-1],
                oos_start=oos_df.index[0],
                oos_end=oos_df.index[-1],
                best_params=best_params,
                is_stats=is_stats,
                oos_stats=oos_stats,
            )
        )

    if not folds:
        raise RuntimeError("walk-forward produced no valid folds (grid too strict?)")

    stitched = (
        pd.concat(oos_equity_parts)
        if len(oos_equity_parts) > 1
        else oos_equity_parts[0]
    )
    stitched = stitched[~stitched.index.duplicated(keep="last")]
    oos_stats = compute_stats(stitched)
    mean_is = float(np.mean(is_sharpes))
    mean_oos = float(np.mean(oos_sharpes))
    wfe = mean_oos / mean_is if abs(mean_is) > 1e-9 else 0.0

    wf = WalkForwardResult(
        folds=folds,
        oos_equity=stitched,
        oos_stats=oos_stats,
        wfe=wfe,
        oos_profitable_folds=oos_profitable,
        n_folds=len(folds),
    )
    lines = [
        f"Walk-forward: {len(folds)} folds | WFE {wfe:.2f} "
        f"({'ROBUST' if wf.robust else 'WEAK/OVERFIT'}) | "
        f"OOS profitable folds {oos_profitable}/{len(folds)}",
        f"  stitched OOS: return {oos_stats.get('total_return', 0):.2%}, "
        f"Sharpe {oos_stats.get('sharpe', 0):.2f}, "
        f"maxDD {oos_stats.get('max_drawdown', 0):.2%}, "
        f"PF {oos_stats.get('profit_factor', float('nan')):.2f}"
        if np.isfinite(oos_stats.get("profit_factor", np.nan))
        else "",
        "  per-fold best params:",
    ]
    for f in folds:
        lines.append(
            f"    fold {f.fold}: {f.best_params} → OOS ret "
            f"{f.oos_stats.get('total_return', 0):.2%}, "
            f"Sharpe {f.oos_stats.get('sharpe', 0):.2f}"
        )
    wf.summary = "\n".join(l for l in lines if l)
    return wf
