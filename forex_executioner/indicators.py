"""Technical indicators.

All functions are causal: the value at bar ``i`` depends only on data up to
and including bar ``i`` (no look-ahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(close: pd.Series, n: int) -> pd.Series:
    return close.ewm(span=n, adjust=False).mean()


def sma(close: pd.Series, n: int) -> pd.Series:
    return close.rolling(n, min_periods=n).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder's ATR."""
    return true_range(df).ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up / down.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.fillna(50.0)


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder's ADX with +DI / -DI. Returns DataFrame(adx, plus_di, minus_di)."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )
    tr = true_range(df)
    atr_ = tr.ewm(alpha=1.0 / n, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_
    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    dx = dx.fillna(0.0)
    adx_ = dx.ewm(alpha=1.0 / n, adjust=False).mean()
    return pd.DataFrame({"adx": adx_, "plus_di": plus_di, "minus_di": minus_di})


def donchian(df: pd.DataFrame, n: int = 20) -> tuple[pd.Series, pd.Series]:
    """Donchian channel of the *previous* n bars (shifted: causal for signals)."""
    upper = df["high"].rolling(n, min_periods=n).max().shift(1)
    lower = df["low"].rolling(n, min_periods=n).min().shift(1)
    return upper, lower


def bollinger(
    close: pd.Series, n: int = 20, k: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    return mid + k * std, mid, mid - k * std


def rolling_zscore(close: pd.Series, n: int = 20) -> pd.Series:
    mid = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    return (close - mid) / std.replace(0.0, np.nan)


def hurst(close: pd.Series, window: int = 100, max_lag: int = 16) -> pd.Series:
    """Approximate Hurst exponent via variance-of-lag-differences regression.

    H < 0.5 → mean-reverting, H ≈ 0.5 → random walk, H > 0.5 → trending.

    Causal: the value at bar i is computed from the window ENDING at i (the
    window's result is written at the window's last bar, then forward-filled).
    """
    logp = np.log(close.to_numpy(dtype=float))
    n = len(logp)
    if n < window + max_lag:
        return pd.Series(np.nan, index=close.index)

    out = np.full(n, np.nan)
    lags = np.arange(2, max_lag + 1)
    for start in range(0, n - window + 1, 4):  # stride for speed
        seg = logp[start : start + window]
        vars_ = np.array([np.var(seg[lag:] - seg[:-lag]) for lag in lags])
        valid = vars_ > 0
        if valid.sum() >= 4:
            slope = np.polyfit(np.log(lags[valid]), np.log(vars_[valid]), 1)[0]
            # Write at the window's LAST bar so bar i never sees data > i.
            out[start + window - 1] = slope / 2.0
    s = pd.Series(out, index=close.index)
    return s.ffill()


def add_common_indicators(df: pd.DataFrame, atr_n: int = 14, adx_n: int = 14) -> pd.DataFrame:
    """Attach the columns every strategy expects: atr, adx, plus_di, minus_di."""
    out = df.copy()
    out["atr"] = atr(out, atr_n)
    a = adx(out, adx_n)
    out["adx"] = a["adx"]
    out["plus_di"] = a["plus_di"]
    out["minus_di"] = a["minus_di"]
    return out


def periods_per_year(index: pd.Index) -> float:
    """Annualization factor inferred from bar spacing."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return 252.0
    # Resolution-safe: Timedelta.total_seconds() works for s/ms/us/ns dtypes.
    median_delta = index.to_series().diff().dropna().median()
    try:
        median_sec = float(median_delta.total_seconds())
    except (AttributeError, ValueError):
        return 252.0
    if not np.isfinite(median_sec) or median_sec <= 0:
        return 252.0
    if median_sec >= 86400 * 0.5:  # daily-ish → 252 trading days
        return 252.0
    sec_per_year = 365.25 * 24 * 3600
    return sec_per_year / median_sec
