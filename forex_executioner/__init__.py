"""forex-executioner: a research-grade forex trading system.

Multi-strategy ensemble (trend following + mean reversion + momentum) with
regime-aware allocation, ATR risk management, realistic cost modeling,
walk-forward validation and Monte Carlo stress testing.
"""

__version__ = "0.1.0"

from forex_executioner.backtest import BacktestEngine, CostModel
from forex_executioner.risk import RiskConfig

__all__ = ["RiskConfig", "BacktestEngine", "CostModel", "__version__"]
