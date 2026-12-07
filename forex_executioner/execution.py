"""Execution layer: broker interface, paper broker, OANDA REST adapter.

The live runner is deliberately conservative: it reuses the exact same
strategy/risk code paths as the backtest (same indicators, same sizing), so
what you validate is what you trade. Paper mode needs no broker account.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
import requests

from forex_executioner.indicators import add_common_indicators, atr as atr_fn
from forex_executioner.risk import RiskConfig, size_units, usd_factor
from forex_executioner.strategies import Strategy


# ------------------------------------------------------------- interface -----


@dataclass
class Position:
    pair: str
    units: int            # signed: + long / - short
    entry_price: float
    stop_price: float = float("nan")


@dataclass
class AccountState:
    balance: float
    equity: float
    positions: dict[str, Position] = field(default_factory=dict)


class Broker(Protocol):
    def get_account(self) -> AccountState: ...
    def get_candles(self, pair: str, granularity: str, count: int) -> pd.DataFrame: ...
    def market_order(self, pair: str, units: int) -> dict: ...
    def close_position(self, pair: str) -> dict: ...
    def set_stop(self, pair: str, price: float) -> dict: ...


# ------------------------------------------------------------ paper broker ----


class PaperBroker:
    """Fills at the latest close ± half spread + slippage; tracks balance/MTM."""

    def __init__(
        self,
        balance: float = 10_000.0,
        spread_pips: float = 0.8,
        slippage_pips: float = 0.2,
        commission_per_lot: float = 3.5,
        data: dict[str, pd.DataFrame] | None = None,
    ):
        self.balance = balance
        self.spread_pips = spread_pips
        self.slippage_pips = slippage_pips
        self.commission_per_lot = commission_per_lot
        self._data = data or {}       # {pair: OHLCV history} for candle serving
        self.positions: dict[str, Position] = {}

    # -- market data -------------------------------------------------------
    def get_candles(self, pair: str, granularity: str = "1h", count: int = 500) -> pd.DataFrame:
        if pair not in self._data:
            raise KeyError(f"no data loaded for {pair}")
        df = self._data[pair]
        return df.iloc[-count:]

    def load_data(self, pair: str, df: pd.DataFrame) -> None:
        self._data[pair] = df

    # -- trading -----------------------------------------------------------
    def _fill_price(self, pair: str, side: int, ref: float) -> float:
        pip = 0.01 if pair.endswith("JPY") else 0.0001
        half = (self.spread_pips / 2.0 + self.slippage_pips) * pip
        return ref + side * half  # side +1 buying, -1 selling

    def get_account(self) -> AccountState:
        equity = self.balance
        for p in self.positions.values():
            df = self._data.get(p.pair)
            if df is None:
                continue
            last = float(df["close"].iloc[-1])
            equity += p.units * (last - p.entry_price) * usd_factor(p.pair, last)
        return AccountState(balance=self.balance, equity=equity, positions=dict(self.positions))

    def market_order(self, pair: str, units: int) -> dict:
        if units == 0:
            return self.close_position(pair)
        df = self._data[pair]
        ref = float(df["close"].iloc[-1])
        existing = self.positions.get(pair)
        # Reduce/close first if opposite direction.
        if existing and np.sign(existing.units) != np.sign(units):
            self.close_position(pair)
            existing = None
        fill = self._fill_price(pair, 1 if units > 0 else -1, ref)
        commission = abs(units) / 100_000.0 * self.commission_per_lot
        self.balance -= commission
        if existing:  # same direction → add
            total = existing.units + units
            existing.entry_price = (
                existing.entry_price * existing.units + fill * units
            ) / total if total != existing.units else fill
            existing.units = total
        else:
            self.positions[pair] = Position(pair=pair, units=units, entry_price=fill)
        return {"status": "filled", "pair": pair, "units": units, "price": fill,
                "commission": commission}

    def close_position(self, pair: str) -> dict:
        pos = self.positions.pop(pair, None)
        if pos is None:
            return {"status": "no_position", "pair": pair}
        df = self._data[pair]
        ref = float(df["close"].iloc[-1])
        fill = self._fill_price(pair, -1 if pos.units > 0 else 1, ref)
        pnl = pos.units * (fill - pos.entry_price) * usd_factor(pair, fill)
        commission = abs(pos.units) / 100_000.0 * self.commission_per_lot
        self.balance += pnl - commission
        return {"status": "closed", "pair": pair, "pnl": pnl, "price": fill}

    def set_stop(self, pair: str, price: float) -> dict:
        pos = self.positions.get(pair)
        if pos:
            pos.stop_price = price
            return {"status": "ok", "pair": pair, "stop": price}
        return {"status": "no_position", "pair": pair}


# --------------------------------------------------------------- OANDA -------


class OandaBroker:
    """OANDA v20 REST adapter (practice or live).

    Requires env vars: OANDA_TOKEN, OANDA_ACCOUNT_ID, and optionally
    OANDA_ENV ('practice' default, or 'live').
    """

    _GRAN = {"1m": "M1", "5m": "M5", "15m": "M15", "1h": "H1",
             "4h": "H4", "1d": "D", "1w": "W"}

    def __init__(self, token: str | None = None, account_id: str | None = None,
                 env: str | None = None, timeout: float = 10.0):
        self.token = token or os.environ.get("OANDA_TOKEN", "")
        self.account_id = account_id or os.environ.get("OANDA_ACCOUNT_ID", "")
        env = (env or os.environ.get("OANDA_ENV", "practice")).lower()
        if not self.token or not self.account_id:
            raise RuntimeError(
                "OANDA credentials missing: set OANDA_TOKEN and OANDA_ACCOUNT_ID"
            )
        base = ("https://api-fxpractice.oanda.com" if env == "practice"
                else "https://api-fxtrade.oanda.com")
        self.base = f"{base}/v3"
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        })

    @staticmethod
    def _instrument(pair: str) -> str:
        return f"{pair[:3]}_{pair[3:]}"

    @staticmethod
    def _to_df(candles: list[dict]) -> pd.DataFrame:
        rows = [{
            "time": pd.to_datetime(c["time"], utc=True),
            "open": float(c["mid"]["o"]),
            "high": float(c["mid"]["h"]),
            "low": float(c["mid"]["l"]),
            "close": float(c["mid"]["c"]),
            "volume": float(c["volume"]),
        } for c in candles if c.get("complete", True)]
        df = pd.DataFrame(rows).set_index("time").sort_index()
        return df

    def get_candles(self, pair: str, granularity: str = "1h",
                    count: int = 500) -> pd.DataFrame:
        gran = self._GRAN.get(granularity, granularity)
        r = self.session.get(
            f"{self.base}/instruments/{self._instrument(pair)}/candles",
            params={"granularity": gran, "count": min(count, 5000), "price": "M"},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return self._to_df(r.json()["candles"])

    def get_account(self) -> AccountState:
        r = self.session.get(f"{self.base}/accounts/{self.account_id}/summary",
                             timeout=self.timeout)
        r.raise_for_status()
        acc = r.json()["account"]
        positions = {}
        for p in acc.get("positions", []):
            pair = p["instrument"].replace("_", "")
            long_u = int(float(p["long"]["units"]))
            short_u = int(float(p["short"]["units"]))
            units = long_u + short_u
            if units != 0:
                ep = float(p["long"]["averagePrice"] if units > 0
                           else p["short"]["averagePrice"])
                positions[pair] = Position(pair=pair, units=units, entry_price=ep)
        return AccountState(
            balance=float(acc["balance"]),
            equity=float(acc["NAV"]),
            positions=positions,
        )

    def market_order(self, pair: str, units: int) -> dict:
        body = {"order": {
            "type": "MARKET",
            "instrument": self._instrument(pair),
            "units": str(int(units)),
            "timeInForce": "FOK",
        }}
        r = self.session.post(
            f"{self.base}/accounts/{self.account_id}/orders",
            json=body, timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def close_position(self, pair: str) -> dict:
        r = self.session.put(
            f"{self.base}/accounts/{self.account_id}/positions/"
            f"{self._instrument(pair)}/close",
            json={"longUnits": "ALL", "shortUnits": "ALL"},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def set_stop(self, pair: str, price: float) -> dict:
        # Attach/replace stop-loss on the current position via a market order
        # amendment is account-config dependent; we use orders/dependent orders.
        body = {"order": {
            "type": "STOP",
            "instrument": self._instrument(pair),
            "price": f"{price:.5f}",
            "timeInForce": "GTC",
            "trigger": "DEFAULT",
        }}
        r = self.session.post(
            f"{self.base}/accounts/{self.account_id}/orders",
            json=body, timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()


# ----------------------------------------------------------- live runner -----


class LiveRunner:
    """Poll the market, recompute signals, reconcile positions via a broker.

    Uses the SAME sizing/risk rules as the backtest. In paper mode the broker
    is a PaperBroker fed by whatever data source you wire in (CSV updates,
    yfinance, etc.); with OandaBroker it trades a real (practice) account.
    """

    def __init__(
        self,
        broker: Broker,
        strategy: Strategy,
        pair: str = "EURUSD",
        risk: RiskConfig | None = None,
        granularity: str = "1h",
        warmup: int = 400,
        poll_seconds: float = 60.0,
        log=print,
    ):
        self.broker = broker
        self.strategy = strategy
        self.pair = pair
        self.risk = risk or RiskConfig()
        self.granularity = granularity
        self.warmup = warmup
        self.poll_seconds = poll_seconds
        self.log = log
        self._halted = False
        self._day_blocked = False
        self._day_start_equity: float | None = None
        self._current_day = None

    def step(self) -> dict:
        """One reconciliation cycle. Returns a status dict."""
        acct = self.broker.get_account()
        df = self.broker.get_candles(self.pair, self.granularity, self.warmup)

        # Daily risk bookkeeping.
        day = df.index[-1].normalize()
        if day != self._current_day:
            self._current_day = day
            self._day_start_equity = acct.equity
            self._day_blocked = False

        if self._halted:
            return {"status": "halted", "equity": acct.equity}

        if (self._day_start_equity is not None
                and acct.equity < self._day_start_equity * (1 - self.risk.max_daily_loss)):
            self._day_blocked = True
            if self.pair in acct.positions:
                self.broker.close_position(self.pair)
                self.log(f"[risk] daily loss limit → closed {self.pair}")
            return {"status": "day_blocked", "equity": acct.equity}

        # Signal: target from the LAST COMPLETED bar (causal: shift like backtest).
        targets = self.strategy.targets(df)
        want = float(targets.iloc[-2]) if len(targets) >= 2 else 0.0
        desired = 1 if want > 0 else (-1 if want < 0 else 0)
        pos = acct.positions.get(self.pair)
        current = np.sign(pos.units) if pos else 0

        actions = []
        if self._day_blocked:
            desired = 0 if desired != int(current) else desired
            if desired == 0 and pos:
                self.broker.close_position(self.pair)
                actions.append("day_block_close")
            return {"status": "day_blocked", "actions": actions, "equity": acct.equity}

        if pos and desired != int(current):
            self.broker.close_position(self.pair)
            actions.append("close")
            pos = None

        if not pos and desired != 0:
            prepared = add_common_indicators(df)
            a = float(atr_fn(prepared, 14).iloc[-1])
            ref = float(df["close"].iloc[-1])
            stop_mult = (
                self.strategy.stop_atr
                if self.strategy.stop_atr is not None
                else self.risk.default_stop_atr
            )
            stop_dist = stop_mult * a
            stop_price = ref - desired * stop_dist
            units = size_units(acct.equity, self.risk, self.pair, ref, stop_price)
            if units > 0:
                self.broker.market_order(self.pair, units * desired)
                self.broker.set_stop(self.pair, stop_price)
                actions.append(f"enter_{desired:+d}_{units}")

        # Kill switch: equity-based drawdown (peak tracked via balance high-water).
        peak = getattr(self, "_peak_equity", acct.equity)
        self._peak_equity = max(peak, acct.equity)
        if acct.equity < self._peak_equity * (1 - self.risk.max_drawdown):
            if self.pair in acct.positions:
                self.broker.close_position(self.pair)
            self._halted = True
            self.log(f"[risk] KILL SWITCH: drawdown limit hit at equity {acct.equity:,.2f}")

        return {"status": "ok", "actions": actions, "equity": acct.equity,
                "desired": desired}

    def run(self, max_steps: int | None = None) -> None:
        steps = 0
        self.log(f"[live] starting {self.strategy.describe()} on {self.pair} "
                 f"({self.granularity}), poll={self.poll_seconds}s")
        while max_steps is None or steps < max_steps:
            try:
                status = self.step()
                self.log(f"[live] {status}")
            except Exception as exc:  # keep the loop alive; log and retry
                self.log(f"[live] error: {exc}")
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
            time.sleep(self.poll_seconds)
