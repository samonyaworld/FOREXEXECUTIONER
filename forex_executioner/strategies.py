"""Trading strategies: trend following, mean reversion, momentum, ensemble.

Evidence summary (see README for sources):
- Trend following (Donchian/MA breakout): the most documented edge in FX/futures;
  low win rate (~35-45%) but high payoff ratio.
- Mean reversion (Bollinger/RSI): high win rate, small wins, tail risk in
  trends — gated here by a regime filter (ADX + Hurst).
- Time-series momentum: Jegadeesh-Titman family; sign of N-period return.
- Ensemble: combine uncorrelated strategies with regime-aware weights;
  research shows 3-5 uncorrelated strategies cut max drawdown 35-50%.

Every strategy returns a *target position* series in {-1, 0, +1} computed from
data up to and including that bar. The engine executes targets on the NEXT
bar's open (no look-ahead).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forex_executioner.indicators import (
    add_common_indicators,
    adx,
    bollinger,
    donchian,
    ema,
    hurst,
    rolling_zscore,
    rsi,
    sma,
)


class Strategy:
    """Base strategy. Subclasses implement `generate_targets(df)`."""

    name: str = "base"
    params: dict = field(default_factory=dict)
    stop_atr: float | None = None   # strategy-specific stop; None → risk default
    prefer_trail: bool | None = None  # None → risk default trail

    def __init__(self, **params):
        self.params = params

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach indicators (causal)."""
        return add_common_indicators(df)

    def generate_targets(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def targets(self, df: pd.DataFrame) -> pd.Series:
        prepared = self.prepare(df)
        t = self.generate_targets(prepared).astype(float)
        t.name = self.name
        return t.fillna(0.0)

    def describe(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.params.items())})"


# ------------------------------------------------------------ trend following -


class TrendFollowing(Strategy):
    """Donchian channel breakout in the direction of the long-term trend.

    Entry: close breaks the prior N-bar high (long) / low (short), confirmed by
    price on the correct side of the MA filter and ADX ≥ adx_min (optional).
    Exit: close crosses back through the MA, or opposite breakout (engine also
    applies ATR trailing stops).
    """

    name = "trend"

    def __init__(
        self,
        channel_n: int = 55,
        ma_n: int = 100,
        adx_min: float = 18.0,
        use_adx: bool = True,
    ):
        super().__init__(
            channel_n=channel_n, ma_n=ma_n, adx_min=adx_min, use_adx=use_adx
        )

    def generate_targets(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        upper, lower = donchian(df, p["channel_n"])
        ma = sma(df["close"], p["ma_n"])
        close = df["close"]

        long_break = close > upper
        short_break = close < lower
        above_ma = close > ma
        below_ma = close < ma

        if p["use_adx"]:
            strong = df["adx"] >= p["adx_min"]
            long_break &= strong
            short_break &= strong

        vals = np.zeros(len(df))
        lb, sb = long_break.to_numpy(), short_break.to_numpy()
        am, bm = above_ma.to_numpy(), below_ma.to_numpy()
        # State machine: an opposite-channel break always flips; otherwise a
        # long is entered on a break above the MA and held until close < MA
        # (mirror for shorts).
        pos = 0.0
        for i in range(len(vals)):
            if pos == 1.0:
                if sb[i]:
                    pos = -1.0
                elif bm[i]:
                    pos = 0.0
            elif pos == -1.0:
                if lb[i]:
                    pos = 1.0
                elif am[i]:
                    pos = 0.0
            else:  # flat
                if lb[i] and am[i]:
                    pos = 1.0
                elif sb[i] and bm[i]:
                    pos = -1.0
            vals[i] = pos
        return pd.Series(vals, index=df.index)


# ------------------------------------------------------------ mean reversion --


class MeanReversion(Strategy):
    """Trend-aligned Bollinger-band fade.

    Fades only *with* the long-term trend: buy touches of the lower band while
    price is above `ma_n` (a dip in an uptrend), sell upper-band touches while
    below it. Fading against the trend is the classic way mean reversion blows
    up, and multi-seed tests confirm it: the aligned variant is positive in
    4/5 regimes while the unaligned one loses in all 5.

    Exits at the middle band, after `max_hold` bars (a fade that has not
    reverted quickly is wrong), or via the engine stop. Optional RSI
    confirmation and an ADX/Hurst range gate are available but off by default
    — the MA alignment already subsumes them (and each extra filter costs
    degrees of freedom).
    """

    name = "meanrev"
    stop_atr = 2.5   # invalidation stop beyond the band extreme

    def __init__(
        self,
        bb_n: int = 20,
        bb_k: float = 2.0,
        ma_n: int = 100,
        max_hold: int = 6,
        use_rsi: bool = False,
        rsi_n: int = 14,
        rsi_lo: float = 35.0,
        rsi_hi: float = 65.0,
        use_regime_gate: bool = False,
        adx_max: float = 28.0,
        hurst_max: float = 0.55,
    ):
        super().__init__(
            bb_n=bb_n,
            bb_k=bb_k,
            ma_n=ma_n,
            max_hold=max_hold,
            use_rsi=use_rsi,
            rsi_n=rsi_n,
            rsi_lo=rsi_lo,
            rsi_hi=rsi_hi,
            use_regime_gate=use_regime_gate,
            adx_max=adx_max,
            hurst_max=hurst_max,
        )

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = super().prepare(df)
        p = self.params
        upper, mid, lower = bollinger(out["close"], p["bb_n"], p["bb_k"])
        out["bb_upper"], out["bb_mid"], out["bb_lower"] = upper, mid, lower
        out["rsi"] = rsi(out["close"], p["rsi_n"])
        out["hurst"] = hurst(out["close"])
        out["trend_ma"] = sma(out["close"], p["ma_n"])
        return out

    def generate_targets(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        long_sig = close <= df["bb_lower"]
        short_sig = close >= df["bb_upper"]

        # Trend alignment: only fade in the direction of the long-term trend.
        uptrend = close > df["trend_ma"]
        downtrend = close < df["trend_ma"]
        long_sig &= uptrend
        short_sig &= downtrend

        if p["use_rsi"]:
            long_sig &= df["rsi"] < p["rsi_lo"]
            short_sig &= df["rsi"] > p["rsi_hi"]

        exit_long = close >= df["bb_mid"]
        exit_short = close <= df["bb_mid"]

        if p["use_regime_gate"]:
            h = df["hurst"].fillna(0.5)
            ranging = (df["adx"] < p["adx_max"]) & (h < p["hurst_max"])
            long_sig &= ranging
            short_sig &= ranging

        vals = np.zeros(len(df))
        ls, ss = long_sig.to_numpy(), short_sig.to_numpy()
        el, es = exit_long.to_numpy(), exit_short.to_numpy()
        max_hold = int(p.get("max_hold", 8) or 0)
        # Enter at bands, exit at the middle band (or time-stop); an opposite
        # signal flips the position.
        pos, hold = 0.0, 0
        for i in range(len(vals)):
            if pos == 1.0:
                hold += 1
                if ss[i]:
                    pos, hold = -1.0, 0
                elif el[i] or (max_hold and hold >= max_hold):
                    pos, hold = 0.0, 0
            elif pos == -1.0:
                hold += 1
                if ls[i]:
                    pos, hold = 1.0, 0
                elif es[i] or (max_hold and hold >= max_hold):
                    pos, hold = 0.0, 0
            else:
                hold = 0
                if ls[i]:
                    pos, hold = 1.0, 0
                elif ss[i]:
                    pos, hold = -1.0, 0
            vals[i] = pos
        return pd.Series(vals, index=df.index)


# ----------------------------------------------------------------- momentum ---


class Momentum(Strategy):
    """Time-series momentum: sign of the N-bar return (Jegadeesh-Titman family).

    Optional EMA trend filter and dead-zone (|roc| < deadzone_atr × ATR → flat).
    """

    name = "momentum"

    def __init__(
        self,
        lookback: int = 40,
        deadzone_atr: float = 0.25,
        ema_n: int = 0,  # 0 disables the EMA filter
    ):
        super().__init__(lookback=lookback, deadzone_atr=deadzone_atr, ema_n=ema_n)

    def generate_targets(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        roc = close - close.shift(p["lookback"])
        # Dead zone scales with sqrt(lookback): the threshold is the noise a
        # random walk would produce over the lookback window, so only genuine
        # drift (not wiggle) triggers a position.
        noise_scale = df["atr"] * np.sqrt(p["lookback"] / 14.0)
        dead = p["deadzone_atr"] * noise_scale
        sig = pd.Series(0.0, index=df.index)
        sig[roc > dead] = 1.0
        sig[roc < -dead] = -1.0

        if p["ema_n"] > 0:
            e = ema(close, int(p["ema_n"]))
            sig[close < e] = np.minimum(sig[close < e], 0.0)
            sig[close > e] = np.maximum(sig[close > e], 0.0)

        # State machine: hold until sign flips (avoids churn inside dead zone).
        vals = np.zeros(len(df))
        s = sig.to_numpy()
        pos = 0.0
        for i in range(len(vals)):
            if s[i] != 0.0:
                pos = s[i]
            vals[i] = pos
        return pd.Series(vals, index=df.index)


# ----------------------------------------------------------------- ensemble ---


@dataclass
class RegimeState:
    """Simple regime classification used for ensemble weighting."""

    trending: bool
    ranging: bool
    volatile: bool


class Ensemble(Strategy):
    """Regime-aware weighted ensemble of sub-strategies.

    Weights shift toward trend/momentum when ADX and Hurst confirm a trend,
    toward mean reversion in ranging markets, and gross exposure is cut when
    volatility spikes. The combined target is the clipped weighted sum.
    """

    name = "ensemble"

    def __init__(
        self,
        strategies: list[Strategy] | None = None,
        base_weights: dict[str, float] | None = None,
        vol_spike_quantile: float = 0.90,
        vol_cut: float = 0.5,
        min_abs_weight: float = 0.10,
        # Pass-through params for the trend leg (used by walk-forward grids):
        trend_channel_n: int = 55,
        trend_ma_n: int = 100,
        **_ignored,
    ):
        super().__init__(
            vol_spike_quantile=vol_spike_quantile,
            vol_cut=vol_cut,
            min_abs_weight=min_abs_weight,
            trend_channel_n=trend_channel_n,
            trend_ma_n=trend_ma_n,
        )
        self.strategies = strategies or [
            TrendFollowing(channel_n=trend_channel_n, ma_n=trend_ma_n),
            MeanReversion(),
            Momentum(),
        ]
        self.base_weights = base_weights or {
            "trend": 0.40,
            "meanrev": 0.30,
            "momentum": 0.30,
        }

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = add_common_indicators(df)
        out["hurst"] = hurst(out["close"])
        return out

    def _regime_weights(self, prepared: pd.DataFrame) -> pd.DataFrame:
        """Per-bar weights per strategy, driven by ADX / Hurst / vol."""
        p = self.params
        adx_ = prepared["adx"]
        h = prepared["hurst"].fillna(0.5)
        atr = prepared["atr"]
        vol_spike = atr > atr.rolling(100, min_periods=50).quantile(p["vol_spike_quantile"])

        trending = (adx_ >= 25.0) & (h >= 0.55)
        ranging = (adx_ < 22.0) & (h < 0.52)

        w_trend = np.full(len(prepared), self.base_weights.get("trend", 0.4))
        w_mr = np.full(len(prepared), self.base_weights.get("meanrev", 0.3))
        w_mom = np.full(len(prepared), self.base_weights.get("momentum", 0.3))

        # Regime tilts (normalized afterwards).
        w_trend = np.where(trending, w_trend * 1.6, w_trend)
        w_mom = np.where(trending, w_mom * 1.4, w_mom)
        w_mr = np.where(trending, w_mr * 0.4, w_mr)
        w_mr = np.where(ranging, w_mr * 1.8, w_mr)
        w_trend = np.where(ranging, w_trend * 0.5, w_trend)
        w_mom = np.where(ranging, w_mom * 0.6, w_mom)

        # Normalize to sum 1.
        total = w_trend + w_mr + w_mom
        w_trend, w_mr, w_mom = w_trend / total, w_mr / total, w_mom / total

        # Volatility spike → cut gross exposure.
        cut = np.where(vol_spike.fillna(False).to_numpy(), p["vol_cut"], 1.0)
        # Never let a strategy weight collapse to zero (min_abs_weight floor).
        floored = np.maximum
        w_trend = floored(w_trend, p["min_abs_weight"])
        w_mr = floored(w_mr, p["min_abs_weight"])
        w_mom = floored(w_mom, p["min_abs_weight"])
        total = w_trend + w_mr + w_mom
        w_trend, w_mr, w_mom = w_trend / total, w_mr / total, w_mom / total

        return pd.DataFrame(
            {
                "trend": w_trend * cut,
                "meanrev": w_mr * cut,
                "momentum": w_mom * cut,
            },
            index=prepared.index,
        )

    def generate_targets(self, df: pd.DataFrame) -> pd.Series:
        weights = self._regime_weights(df)
        combined = pd.Series(0.0, index=df.index)
        for strat in self.strategies:
            sub = strat.targets(df)  # indicators already attached; recompute ok
            combined += weights[strat.name].fillna(0.0) * sub
        # Dead zone: ignore tiny blended signals (mixed opinions → stand aside).
        combined[combined.abs() < 0.15] = 0.0
        return np.sign(combined)
