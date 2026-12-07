# forex-executioner

> GitHub: [`samonyaworld/FOREXEXECUTIONER`](https://github.com/samonyaworld/FOREXEXECUTIONER)

A research-grade forex trading system: multi-strategy ensemble (trend following +
mean reversion + momentum) with regime-aware allocation, ATR risk management,
realistic cost modeling, walk-forward validation, and Monte Carlo stress testing.

> **Honesty first:** there is no such thing as a guaranteed or "highly profitable"
> trading system, and anyone selling one is selling something else. The FCA, ESMA,
> and every broker's own data show a majority of retail accounts lose money
> [1](https://www.theinvestorscentre.co.uk/trading/best-forex-broker-uk/best-forex-trading-strategies/).
> What this repo gives you is the *closest thing to a fair fight*: strategies with
> the strongest published track records, costs modeled honestly, risk capped on
> every trade, and a validation protocol (walk-forward + Monte Carlo) specifically
> designed to kill overfit systems before they touch real money. Backtest results
> are the **floor** of expectations, never the ceiling — ~80% of backtested
> strategies fail live trading [2](https://www.tradealgo.com/trading-guides/ai-trading/algorithmic-trading-strategies-trend-following-mean-reversion-and-more).

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Full pipeline (backtest → walk-forward → Monte Carlo → verdict) on demo data
.venv/bin/python -m forex_executioner demo

# Your own data (CSV: date,open,high,low,close[,volume])
.venv/bin/python -m forex_executioner backtest --data eurusd.csv --strategy ensemble
.venv/bin/python -m forex_executioner walkforward --data eurusd.csv --strategy ensemble
.venv/bin/python -m forex_executioner montecarlo --data eurusd.csv

# Paper trading loop (or --mode oanda with OANDA_TOKEN / OANDA_ACCOUNT_ID set)
.venv/bin/python -m forex_executioner live --mode paper --data eurusd.csv --steps 5

# Tests
.venv/bin/python -m pytest tests/ -q
```

Without `--data`, commands generate clearly-labeled **synthetic** demo data — fine
for proving the pipeline works, useless for proving an edge exists. Before trading
anything, re-run on real candles (your broker's export, or `yfinance` via
`forex_executioner.data.load_yfinance`).

## The strategies (and why these)

Selection is evidence-based, not backtest-mined. The strongest published edges in
FX/futures are **time-series trend following** and **momentum**; mean reversion is
included as a diversifier but only in its safer, trend-aligned form:

| Leg | Rule | Evidence |
|---|---|---|
| `trend` | Donchian(55) breakout, confirmed by SMA(100) + ADX ≥ 18; opposite-channel exit; ATR trail | Trend following is the longest-lived documented edge: Turtle systems compounded 29–58%/yr in Faith's tests [3](https://www.hyrotrader.com/blog/most-profitable-trading-strategy/); a 2025 SSRN study found 15.19% CAGR and 6.18% alpha for long-only trend portfolios 1991–2024 [3](https://www.hyrotrader.com/blog/most-profitable-trading-strategy/). Typical profile: 35–45% win rate, high payoff. |
| `momentum` | Sign of 40-bar return, dead-zone = 0.25 × ATR × √(lookback/14) (noise-scaled threshold) | Jegadeesh & Titman's momentum effect ≈12%/yr excess returns [2](https://www.tradealgo.com/trading-guides/ai-trading/algorithmic-trading-strategies-trend-following-mean-reversion-and-more); Moskowitz–Ooi–Pedersen time-series momentum across 58 FX/futures markets [4](https://www.theinvestorscentre.co.uk/trading/best-forex-broker-uk/best-forex-trading-strategies/). |
| `meanrev` | Fade Bollinger(20, 2σ) touches **only with** the SMA(100) trend; exit at mid-band or after 6 bars | Unaligned mean reversion loses in trending regimes — our own 5-seed tests confirmed it (−4.9% mean, 1/5 seeds). The trend-aligned variant (buy dips in uptrends) was positive in 4/5 seeds. Classic warning: high win rates hide catastrophic tail losses [1](https://www.theinvestorscentre.co.uk/trading/best-forex-broker-uk/best-forex-trading-strategies/). |
| `ensemble` | Regime-weighted blend: ADX/Hurst tilt weights toward trend/momentum in trends, toward fades in ranges; vol-spike cut to 50% gross | Combining 3–5 uncorrelated strategies cut max drawdown 35–50% while keeping 70–85% of returns (J. Portfolio Management 2024) [2](https://www.tradealgo.com/trading-guides/ai-trading/algorithmic-trading-strategies-trend-following-mean-reversion-and-more); equal-weight beat optimized weights in 58% of OOS tests (Quantitative Finance 2023) [2](https://www.tradealgo.com/trading-guides/ai-trading/algorithmic-trading-strategies-trend-following-mean-reversion-and-more). |

In multi-seed synthetic tests (5 seeds × 7 years), the ensemble was profitable in
**5/5** seeds (mean +11.3%, mean PF 2.1) while every single leg was 4/5 or worse —
exactly the diversification benefit the literature predicts. Synthetic results
prove the *plumbing*, not the edge.

## Risk management (the part that actually keeps you alive)

- **1% risk per trade** to a 2.5-ATR stop (mean-reversion leg: 1.5–2.5 ATR) —
  professional standard is 0.5–2% [1](https://www.theinvestorscentre.co.uk/trading/best-forex-broker-uk/best-forex-trading-strategies/).
- **ATR trailing stop** (3.0 × ATR), gap-aware intrabar fills at the worst
  realistic price.
- **Daily loss limit (−3%)** → no new entries until the next day.
- **Kill switch (−15% drawdown)** → flatten everything and halt. Permanent.
- **5× notional leverage cap**, 0.01-lot rounding, positions too small to risk
  properly are skipped.
- **Stop-out cooldown**: after a stop, the same-direction re-entry is blocked
  until the strategy target resets — prevents stop→re-enter→stop clusters.

## Anti-overfitting protocol

1. **Next-bar-open execution** — no signal can profit from its own bar's close.
2. **Full costs on every fill**: half-spread (0.8 pip) + slippage (0.2 pip) per
   fill + $3.50/side per lot commission.
3. **Walk-forward optimization**: rolling IS/OOS windows (4:1), grid-search on
   Calmar (not raw return — raw-return optimization finds blow-up-prone sets),
   ≤3 free parameters per strategy. WFE = mean OOS Sharpe / mean IS Sharpe;
   ≥0.5 robust, <0.3 overfit [5](https://quantengines.com/blog/walk-forward-optimization).
4. **Monte Carlo**: 2,000 resamples of the trade sequence, plus a +1 pip cost
   stress. The p5 outcome is what you plan for.
5. **Causality tests**: the suite asserts that appending future bars never
   changes past signals or past equity (`tests/test_system.py`).
6. **Hold-out discipline**: develop on your data, run the hold-out exactly once,
   never re-tune on it [6](https://quantneuraledge.com/blog/backtesting-best-practices-building-edge).

## Architecture

```
forex_executioner/
├── indicators.py     # ATR, RSI, ADX, Donchian, Bollinger, causal Hurst
├── strategies.py     # trend / meanrev / momentum / regime-weighted ensemble
├── backtest.py       # event engine: next-bar-open, costs, stops, kill switches
├── risk.py           # RiskConfig, ATR sizing, USD PnL conversion (XUSD, USDJPY)
├── metrics.py        # Sharpe, Sortino, Calmar, PF, payoff, expectancy
├── walkforward.py    # rolling WFO + WFE ratio
├── montecarlo.py     # trade resampling + cost shock
├── execution.py      # Broker protocol, PaperBroker, OANDA v20 adapter, LiveRunner
├── data.py           # CSV / yfinance loaders + synthetic regime-switching demo
├── config.py, cli.py # YAML config, `python -m forex_executioner …`
config.yaml           # costs, risk limits, strategy params, WFO settings
tests/                # 23 tests: causality, costs, kill switches, WFO, MC
```

The live runner (`execution.LiveRunner`) reuses the exact backtest signal and
sizing code paths — what you validate is what you trade.

## Going live (in order, no skipping)

1. `demo` passes → run `backtest`/`walkforward`/`montecarlo` on **real** candles
   from your broker.
2. Paper-trade ≥ 30 days (`live --mode paper`), compare against backtest
   expectations; investigate gaps > 30% [7](https://edu.fxroboteasy.com/forex-basics/lesson-10-auto-trading).
3. OANDA practice account (`live --mode oanda`, env vars `OANDA_TOKEN`,
   `OANDA_ACCOUNT_ID`, `OANDA_ENV=practice`) for ≥ 30 more days.
4. Only then consider real capital — with money whose loss you have already
   accepted.

## Disclaimer

Educational software, not financial advice. Trading leveraged FX can cost you
more than your deposit. No warranty of profitability is expressed or implied;
the author(s) assume no liability for losses. Validate everything yourself,
on your data, before risking a cent.

## License

MIT
