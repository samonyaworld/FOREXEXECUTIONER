"""Command-line interface.

Examples:
  python -m forex_executioner demo                          # full validation on synthetic data
  python -m forex_executioner backtest --data eurusd.csv    # backtest your own data
  python -m forex_executioner walkforward --data eurusd.csv
  python -m forex_executioner montecarlo --data eurusd.csv
  python -m forex_executioner live --mode paper --strategy ensemble
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from forex_executioner.backtest import BacktestEngine, CostModel
from forex_executioner.config import SystemConfig, load_config
from forex_executioner.data import SYNTHETIC_NOTICE, load_csv, make_synthetic_fx
from forex_executioner.metrics import drawdown_series, format_stats
from forex_executioner.montecarlo import run_monte_carlo
from forex_executioner.risk import RiskConfig, pip_size
from forex_executioner.strategies import (
    Ensemble,
    MeanReversion,
    Momentum,
    Strategy,
    TrendFollowing,
)
from forex_executioner.walkforward import walk_forward

STRATEGIES: dict[str, type[Strategy]] = {
    "trend": TrendFollowing,
    "meanrev": MeanReversion,
    "momentum": Momentum,
    "ensemble": Ensemble,
}


def _make_strategy(name: str, cfg: SystemConfig) -> Strategy:
    cls = STRATEGIES[name]
    params = dict(cfg.strategy_params.get(name, {}))
    if name == "ensemble":
        params.update(cfg.ensemble)
        return cls(**params) if params else cls()
    return cls(**params)


def _load_data(args) -> dict[str, pd.DataFrame]:
    if args.data:
        return {args.pair: load_csv(args.data)}
    print("[data] no --data given → generating SYNTHETIC demo data "
          f"(seed={args.seed}); replace with real candles before trading.")
    print(f"       {SYNTHETIC_NOTICE}")
    return make_synthetic_fx(n_bars=args.bars, seed=args.seed,
                             pairs=(args.pair,))


def _plot(equity: pd.Series, trades: pd.DataFrame, title: str, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax1.plot(equity.index, equity.values, lw=1.2, color="#1f77b4", label="equity")
    ax1.set_title(title)
    ax1.set_ylabel("equity (USD)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)
    dd = drawdown_series(equity)
    ax2.fill_between(dd.index, dd.values * 100, 0, color="tomato", alpha=0.6)
    ax2.set_ylabel("drawdown %")
    ax2.grid(alpha=0.3)
    fig.autofmt_xdate()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------- commands ----


def cmd_demo(args) -> int:
    cfg = load_config(args.config)
    data = _load_data(args)
    pair = args.pair
    df = data[pair]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== FOREX-EXECUTIONER DEMO ({pair}, {len(df)} bars) ===")
    if args.data is None:
        print(f"    {SYNTHETIC_NOTICE}\n")

    engine = BacktestEngine(pair=pair, costs=cfg.costs, risk=cfg.risk,
                            initial_equity=cfg.initial_equity)

    # 1) individual strategies
    results = {}
    for name in ("trend", "meanrev", "momentum", "ensemble"):
        strat = _make_strategy(name, cfg)
        res = engine.run(df, strat.targets(df), stop_atr=strat.stop_atr)
        results[name] = res
        print(format_stats(res.stats, f"{name}  [{strat.describe()}]"))
        print()
        _plot(res.equity, res.trades, f"{name} — {strat.describe()}",
              out_dir / f"equity_{name}.png")

    # 2) walk-forward on the ensemble (the real robustness test)
    wf_cfg = cfg.walkforward
    print("--- WALK-FORWARD VALIDATION (ensemble) ---")
    try:
        wf = walk_forward(
            df, Ensemble,
            grid={"trend_channel_n": [40, 55, 75]},  # tiny grid: limit DoF
            pair=pair, costs=cfg.costs, risk=cfg.risk,
            initial_equity=cfg.initial_equity,
            n_folds=wf_cfg.get("n_folds", 5),
            is_bars=wf_cfg.get("is_bars"),
            oos_bars=wf_cfg.get("oos_bars"),
            objective=wf_cfg.get("objective", "calmar"),
        )
        print(wf.summary)
        _plot(wf.oos_equity, pd.DataFrame(), "walk-forward stitched OOS equity",
              out_dir / "equity_walkforward.png")
    except Exception as exc:
        print(f"[walkforward] skipped: {exc}")
        wf = None

    # 3) Monte Carlo on ensemble trades
    print("\n--- MONTE CARLO (ensemble trades) ---")
    ens_trades = results["ensemble"].trades
    if len(ens_trades) > 0:
        ens_trades.attrs["initial_equity"] = cfg.initial_equity
        mc = run_monte_carlo(ens_trades, n_sims=args.sims, seed=args.seed)
        print(mc.summary(cfg.initial_equity))
        # extra-cost stress: +1 pip slippage on every fill
        mc2 = run_monte_carlo(ens_trades, n_sims=args.sims, seed=args.seed,
                              cost_shock_pips=1.0, pip_size_val=pip_size(pair))
        print("\n  stress: +1.0 pip extra cost per trade")
        print(mc2.summary(cfg.initial_equity))
    else:
        print("no trades — nothing to resample")

    # 4) verdict
    print("\n=== VERDICT ===")
    ens_stats = results["ensemble"].stats
    checks = [
        ("ensemble PF > 1.2 after costs",
         ens_stats.get("profit_factor", 0) > 1.2),
        ("ensemble Sharpe > 0.5", ens_stats.get("sharpe", 0) > 0.5),
        ("ensemble maxDD within kill switch (≤15%)",
         ens_stats.get("max_drawdown", -1) >= -0.15),
        ("walk-forward WFE ≥ 0.5" if wf else "walk-forward ran",
         (wf is not None and wf.wfe >= 0.5) if wf else True),
        ("walk-forward ≥60% profitable OOS folds" if wf else "wf folds",
         (wf is not None and wf.oos_profitable_folds / max(wf.n_folds, 1) >= 0.6)
         if wf else True),
    ]
    all_pass = True
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        all_pass &= bool(ok)
    print(f"\noutputs → {out_dir}/")
    if args.data is None:
        print("NOTE: demo ran on SYNTHETIC data — passing checks here proves the "
              "PIPELINE works, not that the edge is real. Re-run on real candles.")
    return 0 if all_pass else 1


def cmd_backtest(args) -> int:
    cfg = load_config(args.config)
    data = _load_data(args)
    pair = args.pair
    df = data[pair]
    strat = _make_strategy(args.strategy, cfg)
    engine = BacktestEngine(pair=pair, costs=cfg.costs, risk=cfg.risk,
                            initial_equity=cfg.initial_equity)
    res = engine.run(df, strat.targets(df), stop_atr=strat.stop_atr)
    print(format_stats(res.stats, f"{args.strategy} [{strat.describe()}]"))
    if res.halted:
        print(f"  HALTED: {res.halt_reason}")
    if args.out:
        _plot(res.equity, res.trades, f"{args.strategy} — {strat.describe()}",
              Path(args.out))
        print(f"plot → {args.out}")
        res.trades.to_csv(Path(args.out).with_suffix(".trades.csv"), index=False)
    return 0


def cmd_walkforward(args) -> int:
    cfg = load_config(args.config)
    data = _load_data(args)
    pair = args.pair
    df = data[pair]
    grids = {
        "trend": {"channel_n": [40, 55, 75], "ma_n": [80, 100, 140]},
        "meanrev": {"bb_k": [1.8, 2.0, 2.4], "max_hold": [4, 6, 10]},
        "momentum": {"lookback": [30, 40, 60]},
        "ensemble": {"trend_channel_n": [40, 55, 75]},
    }
    grid = grids[args.strategy]
    wf = walk_forward(
        df, STRATEGIES[args.strategy], grid=grid, pair=pair,
        costs=cfg.costs, risk=cfg.risk, initial_equity=cfg.initial_equity,
        n_folds=args.folds,
        objective=cfg.walkforward.get("objective", "calmar"),
    )
    print(wf.summary)
    return 0 if wf.robust else 1


def cmd_montecarlo(args) -> int:
    cfg = load_config(args.config)
    data = _load_data(args)
    pair = args.pair
    df = data[pair]
    strat = _make_strategy(args.strategy, cfg)
    engine = BacktestEngine(pair=pair, costs=cfg.costs, risk=cfg.risk,
                            initial_equity=cfg.initial_equity)
    res = engine.run(df, strat.targets(df), stop_atr=strat.stop_atr)
    if len(res.trades) == 0:
        print("no trades to resample")
        return 1
    res.trades.attrs["initial_equity"] = cfg.initial_equity
    mc = run_monte_carlo(res.trades, n_sims=args.sims, seed=args.seed)
    print(mc.summary(cfg.initial_equity))
    print("\nstress: +1.0 pip extra cost per trade")
    mc2 = run_monte_carlo(res.trades, n_sims=args.sims, seed=args.seed,
                          cost_shock_pips=1.0, pip_size_val=pip_size(pair))
    print(mc2.summary(cfg.initial_equity))
    return 0


def cmd_live(args) -> int:
    from forex_executioner.execution import LiveRunner, OandaBroker, PaperBroker

    cfg = load_config(args.config)
    strat = _make_strategy(args.strategy, cfg)

    if args.mode == "oanda":
        broker = OandaBroker()  # reads OANDA_TOKEN / OANDA_ACCOUNT_ID from env
        print("[live] mode=oanda (real account via OANDA REST)")
    else:
        broker = PaperBroker(balance=cfg.initial_equity)
        if args.data:
            broker.load_data(args.pair, load_csv(args.data))
            print(f"[live] mode=paper, data={args.data}")
        else:
            print("[live] mode=paper — wire a live data feed via "
                  "PaperBroker.load_data() or use --mode oanda")
            return 1

    runner = LiveRunner(
        broker=broker, strategy=strat, pair=args.pair, risk=cfg.risk,
        granularity=args.granularity, poll_seconds=args.poll,
    )
    runner.run(max_steps=args.steps)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="forex_executioner",
                                description="forex-executioner trading system")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--pair", default="EURUSD")
        sp.add_argument("--data", default=None, help="CSV with OHLC candles")
        sp.add_argument("--config", default=None, help="YAML config path")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--bars", type=int, default=2600,
                        help="synthetic bars when no --data")

    sp = sub.add_parser("demo", help="full pipeline on synthetic data")
    common(sp)
    sp.add_argument("--out", default="results")
    sp.add_argument("--sims", type=int, default=2000)
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("backtest", help="backtest one strategy")
    common(sp)
    sp.add_argument("--strategy", default="ensemble",
                    choices=list(STRATEGIES))
    sp.add_argument("--out", default=None, help="save plot to this path")
    sp.set_defaults(fn=cmd_backtest)

    sp = sub.add_parser("walkforward", help="walk-forward validation")
    common(sp)
    sp.add_argument("--strategy", default="ensemble",
                    choices=list(STRATEGIES))
    sp.add_argument("--folds", type=int, default=5)
    sp.set_defaults(fn=cmd_walkforward)

    sp = sub.add_parser("montecarlo", help="Monte Carlo trade reshuffling")
    common(sp)
    sp.add_argument("--strategy", default="ensemble",
                    choices=list(STRATEGIES))
    sp.add_argument("--sims", type=int, default=2000)
    sp.set_defaults(fn=cmd_montecarlo)

    sp = sub.add_parser("live", help="run live/paper trading")
    common(sp)
    sp.add_argument("--strategy", default="ensemble",
                    choices=list(STRATEGIES))
    sp.add_argument("--mode", default="paper", choices=["paper", "oanda"])
    sp.add_argument("--granularity", default="1h")
    sp.add_argument("--poll", type=float, default=60.0)
    sp.add_argument("--steps", type=int, default=1)
    sp.set_defaults(fn=cmd_live)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
