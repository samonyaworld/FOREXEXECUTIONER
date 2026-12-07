"""Risk management: position sizing, daily loss limit, drawdown kill switch.

Research defaults (see README): risk 0.5–2% of equity per trade, hard daily
loss limit, and a maximum-drawdown kill switch that flattens and stops trading.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade: float = 0.010          # fraction of equity risked to initial stop
    max_daily_loss: float = 0.030          # halt new entries for the rest of the day
    max_drawdown: float = 0.150            # flatten + stop trading permanently
    max_leverage: float = 5.0              # notional / equity cap at entry
    min_units: int = 1000                  # below this (0.01-lot-ish) skip the trade
    default_stop_atr: float = 2.5          # ATR multiple when strategy gives none
    trail_atr: float | None = 3.0          # ATR trailing stop; None disables

    def __post_init__(self) -> None:
        if not (0.0 < self.risk_per_trade <= 0.10):
            raise ValueError("risk_per_trade must be in (0, 0.10]")
        if not (0.0 < self.max_daily_loss <= 1.0):
            raise ValueError("max_daily_loss must be in (0, 1]")
        if not (0.0 < self.max_drawdown <= 1.0):
            raise ValueError("max_drawdown must be in (0, 1]")
        if self.max_leverage <= 0:
            raise ValueError("max_leverage must be positive")


def pip_size(pair: str) -> float:
    return 0.01 if pair.endswith("JPY") else 0.0001


def quote_currency(pair: str) -> str:
    if len(pair) != 6 or not pair.isalpha() or not pair.isupper():
        raise ValueError(f"pair must be 6 uppercase letters, got {pair!r}")
    return pair[3:]


def usd_factor(pair: str, price: float) -> float:
    """Convert quote-currency PnL (per 1 base unit) to USD.

    Account currency assumed USD. Supports pairs quoted in USD (factor 1)
    and USDJPY (JPY PnL → USD via 1/price). Extend here for other quotes.
    """
    quote = quote_currency(pair)
    if quote == "USD":
        return 1.0
    if pair == "USDJPY":
        return 1.0 / price
    raise NotImplementedError(
        f"PnL conversion for {pair} (quote {quote}) not implemented; "
        "account currency is assumed USD with XUSD / USDJPY support."
    )


def size_units(
    equity: float,
    risk_cfg: RiskConfig,
    pair: str,
    entry_price: float,
    stop_price: float,
) -> int:
    """Risk-based size: units so a stop-out loses ~risk_per_trade of equity.

    Capped by max_leverage notional; rounded down to 0.01-lot (1000-unit) steps;
    returns 0 when the trade would be too small to place.
    """
    stop_dist = abs(entry_price - stop_price)
    if stop_dist <= 0 or equity <= 0 or entry_price <= 0:
        return 0

    factor = usd_factor(pair, entry_price)          # USD per (quote per base)
    risk_usd = equity * risk_cfg.risk_per_trade
    units = risk_usd / (stop_dist * factor)

    # Notional cap: XUSD notional = units * price; USDJPY notional = units.
    if quote_currency(pair) == "USD":
        max_units = equity * risk_cfg.max_leverage / entry_price
    else:  # USDJPY: base currency IS USD
        max_units = equity * risk_cfg.max_leverage
    units = min(units, max_units)

    if units < risk_cfg.min_units:
        return 0
    # Round down to 0.01-lot steps; the epsilon absorbs float noise so a size
    # of 9999.999… doesn't collapse a full lot below.
    return int(units * (1.0 + 1e-9) // 1000 * 1000)
