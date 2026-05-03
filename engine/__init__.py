"""Backtesting engine."""

from .backtester import Backtester, BacktestConfig, EntrySignal, ExitDecision
from .execution import ExecutionConfig
from .metrics import compute_metrics, format_metrics_table, PerformanceMetrics
from .portfolio import Portfolio
from .positions import Leg, Position, Trade

__all__ = [
    "Backtester", "BacktestConfig", "EntrySignal", "ExitDecision",
    "ExecutionConfig", "compute_metrics", "format_metrics_table",
    "PerformanceMetrics", "Portfolio", "Leg", "Position", "Trade",
]
