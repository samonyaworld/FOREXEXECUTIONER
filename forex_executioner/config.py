"""Config loading: YAML file → engine/strategy settings with safe defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from forex_executioner.backtest import CostModel
from forex_executioner.risk import RiskConfig


@dataclass
class SystemConfig:
    pair: str = "EURUSD"
    initial_equity: float = 10_000.0
    costs: CostModel = field(default_factory=CostModel)
    risk: RiskConfig = field(default_factory=RiskConfig)
    walkforward: dict = field(default_factory=lambda: {
        "n_folds": 5,
        "is_bars": None,
        "oos_bars": None,
        "objective": "calmar",
    })
    ensemble: dict = field(default_factory=dict)
    strategy_params: dict = field(default_factory=dict)


def load_config(path: str | Path | None = None) -> SystemConfig:
    if path is None:
        return SystemConfig()
    raw = yaml.safe_load(Path(path).read_text()) or {}
    costs = CostModel(**(raw.get("costs") or {}))
    risk = RiskConfig(**(raw.get("risk") or {}))
    return SystemConfig(
        pair=raw.get("pair", "EURUSD"),
        initial_equity=float(raw.get("initial_equity", 10_000.0)),
        costs=costs,
        risk=risk,
        walkforward={**SystemConfig().walkforward, **(raw.get("walkforward") or {})},
        ensemble=raw.get("ensemble") or {},
        strategy_params=raw.get("strategy_params") or {},
    )
