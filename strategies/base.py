"""
Base strategy class with shared helpers (delta-targeting, time gates, etc.).

All strategies should subclass `BaseStrategy` and implement
`generate_signals` and `should_exit`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from engine.backtester import EntrySignal, ExitDecision
from engine.portfolio import Portfolio
from engine.positions import Position


@dataclass
class StrategyConfig:
    contracts_per_trade: int = 1
    max_concurrent_positions: int = 1
    entry_window_start: str = "09:45"
    entry_window_end: str = "14:30"
    profit_target_pct: float = 0.50    # close at 50% of max profit (credit strategies)
    stop_loss_multiple: float = 2.0     # close if loss > N * credit received
    time_exit_minutes_before_close: int = 5


class BaseStrategy:
    name: str = "base"

    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg

    # ---- helpers --------------------------------------------------------

    def in_entry_window(self, ts: pd.Timestamp) -> bool:
        t = ts.strftime("%H:%M")
        return self.cfg.entry_window_start <= t <= self.cfg.entry_window_end

    def at_or_past_time(self, ts: pd.Timestamp, hhmm: str) -> bool:
        return ts.strftime("%H:%M") >= hhmm

    def minutes_to_close(self, ts: pd.Timestamp) -> int:
        close = ts.replace(hour=16, minute=0, second=0, microsecond=0)
        return max(int((close - ts).total_seconds() // 60), 0)

    @staticmethod
    def find_strike_by_delta(
        chain: pd.DataFrame, target_delta: float, option_type: str,
    ) -> Optional[pd.Series]:
        """Return the row in the chain whose |delta| is closest to |target_delta|."""
        sub = chain[chain.option_type == option_type].copy()
        if sub.empty:
            return None
        sub["abs_diff"] = (sub["delta"].abs() - abs(target_delta)).abs()
        idx = sub["abs_diff"].idxmin()
        return sub.loc[idx]

    @staticmethod
    def find_atm_strike(chain: pd.DataFrame, spot: float, option_type: str) -> pd.Series:
        sub = chain[chain.option_type == option_type].copy()
        idx = (sub.strike - spot).abs().idxmin()
        return sub.loc[idx]

    @staticmethod
    def position_credit(position: Position) -> float:
        """Total credit received at entry (positive number)."""
        total = 0.0
        for leg in position.legs:
            cf = -leg.signed_qty * leg.entry_price * 100.0
            total += cf
        return total

    # ---- default exit logic --------------------------------------------

    def should_exit(self, position: Position, ts: pd.Timestamp,
                    chain: pd.DataFrame, spot: float) -> ExitDecision:
        # Time-based exit
        if self.minutes_to_close(ts) <= self.cfg.time_exit_minutes_before_close:
            return ExitDecision(exit=True, reason="time_exit")

        # Compute current MTM
        leg_mtm = 0.0
        for leg in position.legs:
            row = chain[(chain.strike == leg.strike) & (chain.option_type == leg.option_type)]
            if row.empty:
                continue
            mid = float(row.iloc[0]["mid"])
            leg_mtm += leg.signed_qty * mid * 100.0
        entry_cf = position.metadata.get("entry_cash_flow", 0.0)
        unrealized = entry_cf + leg_mtm

        credit = self.position_credit(position)
        if credit > 0:
            # Net-credit position: take profit / stop loss in dollar terms
            if unrealized >= credit * self.cfg.profit_target_pct:
                return ExitDecision(exit=True, reason="profit_target")
            if unrealized <= -credit * self.cfg.stop_loss_multiple:
                return ExitDecision(exit=True, reason="stop_loss")
        else:
            # Net debit: long premium. Use percentage of debit.
            debit = -credit
            if unrealized >= debit * self.cfg.profit_target_pct:
                return ExitDecision(exit=True, reason="profit_target")
            if unrealized <= -debit * self.cfg.stop_loss_multiple:
                return ExitDecision(exit=True, reason="stop_loss")

        return ExitDecision(exit=False)

    def generate_signals(self, ts: pd.Timestamp, chain: pd.DataFrame,
                         spot: float, portfolio: Portfolio) -> list[EntrySignal]:
        raise NotImplementedError
