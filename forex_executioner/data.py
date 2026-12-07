"""Data loading: CSV files, optional yfinance, and a synthetic demo generator.

The synthetic generator produces regime-switching, fat-tailed, vol-clustered
OHLC series that resemble FX markets. It exists so the whole system can be
exercised offline. Demo output is clearly labeled as synthetic — never trade
on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SYNTHETIC_NOTICE = (
    "SYNTHETIC DEMO DATA — regime-switching simulated FX. Not real market data; "
    "do not trade on it."
)

# ---------------------------------------------------------------- loading ---


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load OHLC data from a CSV.

    Expected columns (case-insensitive): date/datetime/timestamp (or a parseable
    index), open, high, low, close, and optionally volume.
    """
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    date_col = next(
        (c for c in ("date", "datetime", "timestamp", "time") if c in df.columns),
        None,
    )
    if date_col is None:
        raise ValueError(
            f"{path}: no date column found (need one of date/datetime/timestamp). "
            f"Columns: {list(df.columns)}"
        )
    df[date_col] = pd.to_datetime(df[date_col], utc=True, format="mixed")
    df = df.set_index(date_col).sort_index()

    missing = {"open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if "volume" not in df.columns:
        df["volume"] = 0.0

    out = df[["open", "high", "low", "close", "volume"]].astype(float)
    out = out[~out.index.duplicated(keep="last")]
    return out


def load_yfinance(pair: str, interval: str = "1d", period: str = "10y") -> pd.DataFrame:
    """Optional loader via yfinance (requires `pip install yfinance` + network).

    Interval is a yfinance interval string (e.g. '1d', '1h', '15m').
    """
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "yfinance is not installed. Run `pip install yfinance`, or use "
            "load_csv() / the synthetic generator instead."
        ) from exc

    ticker = yf.Ticker(pair)
    raw = ticker.history(period=period, interval=interval, auto_adjust=False)
    if raw.empty:
        raise ValueError(f"yfinance returned no data for {pair} {interval} {period}")
    raw.index = pd.DatetimeIndex(raw.index).tz_convert("UTC")
    out = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    return out.astype(float)


# ------------------------------------------------------------ synthetic demo ---

_REGIMES = (
    # name, drift (annual), vol (annual), OU pull (annual, range regime only)
    ("trend_up", 0.22, 0.07, 0.0),
    ("trend_down", -0.22, 0.07, 0.0),
    ("range", 0.00, 0.045, 6.0),
    ("vol_burst", 0.00, 0.14, 1.5),
)
_TRANS_P_STAY = 0.994  # sticky regimes (FX trends/ranges persist for months)
_BARS_PER_YEAR = 252.0


def make_synthetic_fx(
    n_bars: int = 2600,
    seed: int = 42,
    freq: str = "D",
    pairs: tuple[str, ...] = ("EURUSD", "GBPUSD", "USDJPY"),
    start_prices: dict[str, float] | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate correlated, regime-switching synthetic FX bars.

    Shared market regime + shared jump days correlate the pairs; each pair has
    its own idiosyncratic noise and vol multiplier. Returns {pair: OHLCV df}.
    """
    rng = np.random.default_rng(seed)
    start_prices = start_prices or {"EURUSD": 1.10, "GBPUSD": 1.27, "USDJPY": 150.0}
    n_regimes = len(_REGIMES)

    # Shared regime chain (sticky Markov).
    regime = np.empty(n_bars, dtype=int)
    regime[0] = rng.integers(0, n_regimes)
    for i in range(1, n_bars):
        if rng.random() < (1.0 - _TRANS_P_STAY):
            choices = [r for r in range(n_regimes) if r != regime[i - 1]]
            regime[i] = rng.choice(choices)
        else:
            regime[i] = regime[i - 1]

    # Shared jump days (geopolitical/FOMC-style shocks).
    jump_day = rng.random(n_bars) < 0.004
    jump_sign = rng.choice([-1.0, 1.0], size=n_bars)

    # Fat-tailed standardized shocks (t_5, unit variance), shared + idio parts.
    def t_shock(size: int) -> np.ndarray:
        return rng.standard_t(5, size=size) / np.sqrt(5.0 / 3.0)

    shared_z = t_shock(n_bars)
    dt = 1.0 / _BARS_PER_YEAR
    pair_vol_mult = {"EURUSD": 1.0, "GBPUSD": 1.15, "USDJPY": 1.10}
    pair_beta = {"EURUSD": 0.75, "GBPUSD": 0.80, "USDJPY": 0.55}  # USD-shock loading

    out: dict[str, pd.DataFrame] = {}
    start = pd.Timestamp("2016-01-01 00:00:00", tz="UTC")
    index = pd.date_range(start, periods=n_bars, freq=freq)

    for pair in pairs:
        drift = np.array([_REGIMES[r][1] for r in regime])
        vol = np.array([_REGIMES[r][2] for r in regime]) * pair_vol_mult.get(pair, 1.0)
        pull = np.array([_REGIMES[r][3] for r in regime])

        idio_z = t_shock(n_bars)
        z = pair_beta.get(pair, 0.7) * shared_z + np.sqrt(
            max(1.0 - pair_beta.get(pair, 0.7) ** 2, 0.0)
        ) * idio_z

        log_ret = drift * dt + vol * np.sqrt(dt) * z
        log_ret += jump_day * jump_sign * vol * np.sqrt(dt) * 2.0

        n_sub = 6
        # Intrabar path: n_sub sub-steps for realistic high/low.
        sub = rng.normal(0.0, 1.0, size=(n_bars, n_sub))
        sub = sub / np.sqrt(n_sub)
        sub_z = 0.6 * sub + 0.4 * (z[:, None] / np.sqrt(n_sub))
        sub_ret = (log_ret[:, None] / n_sub) + vol[:, None] * np.sqrt(dt) * sub_z

        price = np.empty(n_bars + 1)
        price[0] = start_prices.get(pair, 1.0)
        # OU pull for range regime: apply on log deviation from running anchor.
        anchor = price[0]
        for i in range(n_bars):
            if pull[i] > 0:
                sub_ret[i] -= pull[i] * dt * np.log(price[i] / anchor)
            price[i + 1] = price[i] * np.exp(log_ret[i])
            if regime[i] == 2:  # slow anchor drift in range regime
                anchor = anchor * np.exp(0.15 * log_ret[i])

        base = price[:-1]
        path = base[:, None] * np.exp(np.cumsum(sub_ret, axis=1))
        open_ = base
        close = price[1:]
        high = np.maximum(path.max(axis=1), np.maximum(open_, close))
        low = np.minimum(path.min(axis=1), np.minimum(open_, close))

        # Micro wicks + volume clustering.
        wick = vol * np.sqrt(dt) * 0.35
        high = high * (1.0 + wick * np.abs(rng.normal(size=n_bars)))
        low = low * (1.0 - wick * np.abs(rng.normal(size=n_bars)))
        volume = np.exp(rng.normal(0.0, 0.4, size=n_bars)) * (
            1.0 + 8.0 * np.abs(log_ret) / np.maximum(vol * np.sqrt(dt), 1e-9)
        )

        out[pair] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )

    return out
