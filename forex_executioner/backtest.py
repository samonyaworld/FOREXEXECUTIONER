"""Backtest engine: next-bar-open execution, costs, stops, risk kill switches.

Correctness rules:
- Signals from bar i execute at bar i+1's OPEN (no look-ahead).
- Costs on every fill: half-spread + slippage adverse, plus commission/side.
- Stops are intrabar: if the stop level is breached within a bar, fill at
  min(open, stop) for longs (gap-aware) — the worst realistic fill.
- Trailing stop updates only after the bar closes (causal).
- Daily loss limit blocks new entries until the next day; max-drawdown kill
  switch flattens everything and halts the system.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forex_executioner.indicators import (
    add_common_indicators,
    atr as atr_fn,
    periods_per_year,
)
from forex_executioner.metrics import compute_stats
from forex_executioner.risk import RiskConfig, pip_size, quote_currency, size_units, usd_factor


@dataclass
class CostModel:
    spread_pips: float = 0.8         # EUR/USD-class round spread
    slippage_pips: float = 0.2       # per fill, conservative
    commission_per_lot: float = 3.5  # USD per 100k base per side

    def fill_adj(self, pair: str, fill_side: int) -> float:
        """Price adjustment for a fill.

        `fill_side` is the side being executed: +1 = buying, -1 = selling.
        Buy at ask = mid + half-cost; sell at bid = mid - half-cost.
        Returns quote-currency adjustment per base unit.
        """
        pip = pip_size(pair)
        half = (self.spread_pips / 2.0 + self.slippage_pips) * pip
        return fill_side * half

    def commission_usd(self, units: int) -> float:
        return (units / 100_000.0) * self.commission_per_lot


@dataclass
class Fill:
    time: pd.Timestamp
    pair: str
    side: int          # +1 buy / -1 sell (the executed side)
    units: int
    price: float       # executed price (incl. spread+slippage)
    commission: float  # USD
    kind: str          # 'entry' | 'exit'


@dataclass
class Trade:
    pair: str
    side: int
    units: int
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    stop_price: float | None = None
    pnl: float = 0.0            # net of ALL costs (spread, slippage, commission)
    costs: float = 0.0          # round-trip costs in USD vs mid fills
    r_multiple: float = 0.0     # pnl / initial planned risk
    exit_reason: str = ""
    bars_held: int = 0


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    stats: dict
    fills: list[Fill] = field(default_factory=list)
    halted: bool = False
    halt_reason: str = ""


class BacktestEngine:
    def __init__(
        self,
        pair: str = "EURUSD",
        costs: CostModel | None = None,
        risk: RiskConfig | None = None,
        initial_equity: float = 10_000.0,
    ):
        self.pair = pair
        self.costs = costs or CostModel()
        self.risk = risk or RiskConfig()
        self.initial_equity = initial_equity

    def run(
        self,
        df: pd.DataFrame,
        targets: pd.Series,
        stop_atr: float | None = None,
    ) -> BacktestResult:
        pair, costs, risk = self.pair, self.costs, self.risk
        stop_atr = stop_atr if stop_atr is not None else risk.default_stop_atr
        if not df.index.is_monotonic_increasing:
            raise ValueError("data index must be sorted ascending")
        if len(df) < 30:
            raise ValueError("not enough bars to backtest")

        prepared = add_common_indicators(df)
        atr = atr_fn(prepared, 14).to_numpy(dtype=float)
        o = prepared["open"].to_numpy(dtype=float)
        h = prepared["high"].to_numpy(dtype=float)
        l = prepared["low"].to_numpy(dtype=float)
        c = prepared["close"].to_numpy(dtype=float)
        t_index = prepared.index
        n = len(prepared)

        tgt = targets.reindex(t_index).fillna(0.0).to_numpy(dtype=float)
        pending = np.zeros(n, dtype=float)
        pending[1:] = tgt[:-1]  # signal from bar i-1 executes at bar i's open

        cash = self.initial_equity       # realized balance (no open position)
        peak = self.initial_equity
        units = 0
        pos_side = 0
        entry_price = 0.0
        entry_time = None
        entry_bar = 0
        entry_adj = 0.0
        stop = np.nan
        initial_risk_usd = 0.0

        trades: list[Trade] = []
        fills: list[Fill] = []
        equity_path = np.empty(n, dtype=float)

        day_start_equity = cash
        current_day = t_index[0].normalize()
        day_blocked = False
        halted = False
        halt_reason = ""
        # After a stop-out, block same-direction re-entries until the strategy
        # target goes flat (or flips). Without this, a stale ±1 target re-enters
        # immediately after every stop and clusters -1R losses.
        stopped_dir = 0

        def mark_equity(i: int) -> float:
            if units != 0:
                mtm = pos_side * units * (c[i] - entry_price) * usd_factor(pair, c[i])
                return cash + mtm
            return cash

        def close_pos(i: int, price_raw: float, reason: str) -> None:
            nonlocal units, pos_side, cash
            if units == 0 or pos_side == 0:
                return
            # Closing fill: long → sell (side -1), short → buy (side +1).
            adj = costs.fill_adj(pair, -pos_side)
            fill_price = price_raw + adj
            exit_commission = costs.commission_usd(units)
            gross = pos_side * units * (fill_price - entry_price) * usd_factor(
                pair, fill_price
            )
            # `gross` uses fills that already embed spread+slippage; the entry
            # commission was deducted from cash at entry, so equity gains `net`.
            net = gross - exit_commission
            cash += net

            # Full round-trip PnL for trade stats: both commissions included.
            trade_pnl = gross - costs.commission_usd(units) * 2.0
            # Costs vs hypothetical mid-to-mid fills (for reporting):
            reported_costs = (
                (abs(entry_adj) + abs(adj)) * units * usd_factor(pair, fill_price)
                + costs.commission_usd(units) * 2.0
            )

            trades.append(
                Trade(
                    pair=pair,
                    side=pos_side,
                    units=units,
                    entry_time=entry_time,
                    entry_price=entry_price,
                    exit_time=t_index[i],
                    exit_price=fill_price,
                    stop_price=stop if np.isfinite(stop) else None,
                    pnl=trade_pnl,
                    costs=max(reported_costs, 0.0),
                    r_multiple=(
                        trade_pnl / initial_risk_usd if initial_risk_usd > 0 else 0.0
                    ),
                    exit_reason=reason,
                    bars_held=i - entry_bar,
                )
            )
            fills.append(
                Fill(t_index[i], pair, -pos_side, units, fill_price,
                     costs.commission_usd(units), "exit")
            )
            units = 0
            pos_side = 0

        for i in range(n):
            day = t_index[i].normalize()
            if day != current_day:
                current_day = day
                day_start_equity = mark_equity(i) if units else cash
                day_blocked = False

            # --- 1) execute pending target at this bar's open ---
            if not halted:
                want = pending[i]
                desired = 1 if want > 0 else (-1 if want < 0 else 0)

                # Stop-out cooldown: require the target to reset before re-entry.
                if stopped_dir != 0:
                    if desired == 0 or desired == -stopped_dir:
                        stopped_dir = 0
                    else:
                        desired = 0  # same-direction re-entry blocked this bar

                if units != 0 and desired != pos_side:
                    close_pos(
                        i,
                        o[i],
                        "signal_exit" if desired == 0 else "signal_reversal",
                    )

                if units == 0 and desired != 0 and not day_blocked:
                    a = atr[i]
                    if not np.isfinite(a) or a <= 0:
                        a = abs(o[i]) * 0.001
                    stop_dist = stop_atr * a
                    adj = costs.fill_adj(pair, desired)  # buying or selling at open
                    fill_price = o[i] + adj
                    stop_price = fill_price - desired * stop_dist
                    u = size_units(cash, risk, pair, fill_price, stop_price)
                    if u > 0:
                        commission = costs.commission_usd(u)
                        cash -= commission
                        units, pos_side = u, desired
                        entry_price, entry_time, entry_bar = fill_price, t_index[i], i
                        entry_adj = adj
                        stop = stop_price
                        initial_risk_usd = (
                            u * abs(fill_price - stop_price)
                            * usd_factor(pair, fill_price)
                        )
                        fills.append(
                            Fill(t_index[i], pair, desired, u, fill_price,
                                 commission, "entry")
                        )

            # --- 2) intrabar stop check (conservative: stop first, gap-aware) ---
            if units != 0 and np.isfinite(stop):
                if pos_side == 1 and l[i] <= stop:
                    stopped_dir = 1
                    close_pos(i, min(o[i], stop), "stop")
                elif pos_side == -1 and h[i] >= stop:
                    stopped_dir = -1
                    close_pos(i, max(o[i], stop), "stop")

            # --- 3) trailing stop update after bar close (causal) ---
            if units != 0 and risk.trail_atr is not None and np.isfinite(atr[i]):
                trail = risk.trail_atr * atr[i]
                if pos_side == 1:
                    stop = max(stop, c[i] - trail)
                else:
                    stop = min(stop, c[i] + trail)

            # --- 4) mark-to-market equity ---
            eq = mark_equity(i)
            equity_path[i] = eq
            peak = max(peak, eq)

            # --- 5) risk switches ---
            if halted:
                continue
            if eq < day_start_equity * (1.0 - risk.max_daily_loss):
                if units != 0:
                    close_pos(i, c[i], "daily_loss_limit")
                day_blocked = True
                equity_path[i] = cash
            if eq < peak * (1.0 - risk.max_drawdown):
                if units != 0:
                    close_pos(i, c[i], "kill_switch")
                halted = True
                halt_reason = (
                    f"max drawdown {risk.max_drawdown:.0%} breached at {t_index[i]}"
                )
                equity_path[i] = cash

        if units != 0:
            close_pos(n - 1, c[-1], "end_of_data")
            equity_path[-1] = cash

        equity_series = pd.Series(equity_path, index=t_index, name="equity")
        trades_df = pd.DataFrame([t.__dict__ for t in trades])
        ppy = periods_per_year(t_index)
        stats = compute_stats(equity_series, trades_df, ppy=ppy)
        stats["halted"] = halted
        stats["halt_reason"] = halt_reason
        return BacktestResult(
            equity=equity_series,
            trades=trades_df,
            stats=stats,
            fills=fills,
            halted=halted,
            halt_reason=halt_reason,
        )
