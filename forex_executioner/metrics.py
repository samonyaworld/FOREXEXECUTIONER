"""Performance metrics for equity curves and trade lists."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forex_executioner.indicators import periods_per_year


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min()) if len(dd) else 0.0


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def compute_stats(
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
    ppy: float | None = None,
) -> dict:
    """Core statistics: return, Sharpe, Sortino, Calmar, drawdown, trade quality."""
    equity = equity.dropna()
    if len(equity) < 2:
        return {}
    ppy = ppy or periods_per_year(equity.index)
    rets = equity.pct_change().dropna()
    start, end = float(equity.iloc[0]), float(equity.iloc[-1])
    n_bars = len(equity)
    years = n_bars / ppy

    total_return = end / start - 1.0
    cagr = (end / start) ** (1.0 / years) - 1.0 if years > 0 and end > 0 else 0.0

    vol = float(rets.std(ddof=0)) * np.sqrt(ppy) if len(rets) > 1 else 0.0
    sharpe = (
        float(rets.mean() / rets.std(ddof=0) * np.sqrt(ppy))
        if len(rets) > 1 and rets.std(ddof=0) > 0
        else 0.0
    )
    downside = rets[rets < 0]
    down_dev = float(downside.std(ddof=0)) * np.sqrt(ppy) if len(downside) > 1 else 0.0
    sortino = float(rets.mean() * ppy / down_dev) if down_dev > 0 else 0.0

    mdd = max_drawdown(equity)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    recovery = (end - start) / abs(start * mdd) if mdd < 0 else 0.0

    stats: dict = {
        "start": equity.index[0],
        "end": equity.index[-1],
        "bars": n_bars,
        "initial_equity": start,
        "final_equity": end,
        "total_return": total_return,
        "cagr": cagr,
        "volatility_ann": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
        "recovery_factor": recovery,
    }

    if trades is not None and len(trades) > 0:
        pnl = trades["pnl"].astype(float)
        wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
        gross_win = float(wins.sum())
        gross_loss = float(-losses.sum())
        stats.update(
            n_trades=int(len(trades)),
            win_rate=float(len(wins) / len(trades)),
            profit_factor=gross_win / gross_loss if gross_loss > 0 else float("inf"),
            payoff_ratio=(
                float(wins.mean() / abs(losses.mean()))
                if len(wins) and len(losses) and losses.mean() != 0
                else float("nan")
            ),
            expectancy=float(pnl.mean()),
            avg_win=float(wins.mean()) if len(wins) else 0.0,
            avg_loss=float(losses.mean()) if len(losses) else 0.0,
            total_costs=float(trades["costs"].sum())
            if "costs" in trades.columns
            else float("nan"),
            avg_r=float(trades["r_multiple"].mean())
            if "r_multiple" in trades.columns
            else float("nan"),
        )
        if "bars_held" in trades.columns:
            stats["avg_hold_bars"] = float(trades["bars_held"].mean())
    return stats


def format_stats(stats: dict, title: str = "") -> str:
    if not stats:
        return f"{title}: no stats"
    pct = lambda x: f"{x * 100:.2f}%"
    lines = []
    if title:
        lines.append(f"=== {title} ===")
    lines += [
        f"  period            : {stats.get('start')} → {stats.get('end')}",
        f"  final equity      : {stats.get('final_equity', 0):,.2f} "
        f"({pct(stats.get('total_return', 0))} total, "
        f"CAGR {pct(stats.get('cagr', 0))})",
        f"  Sharpe / Sortino  : {stats.get('sharpe', 0):.2f} / {stats.get('sortino', 0):.2f}",
        f"  Calmar            : {stats.get('calmar', 0):.2f}",
        f"  max drawdown      : {pct(stats.get('max_drawdown', 0))}",
        f"  volatility (ann)  : {pct(stats.get('volatility_ann', 0))}",
    ]
    if "n_trades" in stats:
        pf = stats["profit_factor"]
        pf_s = "inf" if pf == float("inf") else f"{pf:.2f}"
        lines += [
            f"  trades            : {stats['n_trades']}  "
            f"(win {pct(stats.get('win_rate', 0))}, PF {pf_s}, "
            f"payoff {stats.get('payoff_ratio', float('nan')):.2f})",
            f"  expectancy/trade  : {stats.get('expectancy', 0):,.2f} USD  "
            f"(avg R {stats.get('avg_r', float('nan')):.2f})",
            f"  total costs       : {stats.get('total_costs', float('nan')):,.2f} USD",
        ]
    return "\n".join(lines)
