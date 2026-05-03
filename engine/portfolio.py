"""Portfolio: tracks open positions, cash, equity series, closed trades."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd

from .positions import Leg, Position, Trade


class Portfolio:
    def __init__(self, initial_capital: float = 100_000.0):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.open_positions: list[Position] = []
        self.closed_trades: list[Trade] = []
        self._equity_records: list[tuple[datetime, float]] = []

    # -- position management -----------------------------------------------

    def open_position(self, position: Position, entry_cash_flow: float,
                      commission: float, slippage: float) -> None:
        self.cash += entry_cash_flow - commission
        position.metadata.setdefault("entry_commission", 0.0)
        position.metadata.setdefault("entry_slippage", 0.0)
        position.metadata["entry_commission"] += commission
        position.metadata["entry_slippage"] += slippage
        position.metadata["entry_cash_flow"] = entry_cash_flow
        position.metadata.setdefault("max_unrealized", 0.0)
        position.metadata.setdefault("max_drawdown", 0.0)
        self.open_positions.append(position)

    def close_position(self, position: Position, exit_ts: datetime,
                       exit_cash_flow: float, commission: float,
                       slippage: float, underlying_exit: float,
                       exit_reason: str) -> Trade:
        self.cash += exit_cash_flow - commission

        entry_cf = position.metadata.get("entry_cash_flow", 0.0)
        entry_comm = position.metadata.get("entry_commission", 0.0)
        entry_slip = position.metadata.get("entry_slippage", 0.0)
        total_comm = entry_comm + commission
        total_slip = entry_slip + slippage

        pnl = entry_cf + exit_cash_flow - total_comm

        legs_summary = " | ".join(
            f"{leg.side[0].upper()}{leg.contracts}x{leg.option_type[0].upper()}{leg.strike:.0f}@{leg.entry_price:.2f}"
            for leg in position.legs
        )

        trade = Trade(
            strategy=position.strategy,
            entry_ts=position.entry_ts,
            exit_ts=exit_ts,
            legs_summary=legs_summary,
            underlying_entry=position.underlying_at_entry,
            underlying_exit=underlying_exit,
            entry_value=entry_cf,
            exit_value=exit_cash_flow,
            pnl=pnl,
            commission=total_comm,
            slippage=total_slip,
            exit_reason=exit_reason,
            max_unrealized=position.metadata.get("max_unrealized", 0.0),
            max_drawdown=position.metadata.get("max_drawdown", 0.0),
        )
        self.closed_trades.append(trade)
        self.open_positions.remove(position)
        return trade

    # -- mark-to-market ----------------------------------------------------

    def mark_to_market(self, ts: datetime, mtm_value_open: float) -> None:
        """Record equity at timestamp `ts`. mtm_value_open = mark of all open legs."""
        equity = self.cash + mtm_value_open
        self._equity_records.append((ts, equity))

    @property
    def equity_series(self) -> pd.Series:
        if not self._equity_records:
            return pd.Series([self.initial_capital], dtype=float)
        df = pd.DataFrame(self._equity_records, columns=["ts", "equity"])
        df["ts"] = pd.to_datetime(df["ts"])
        return df.set_index("ts")["equity"]

    @property
    def trades_df(self) -> pd.DataFrame:
        if not self.closed_trades:
            return pd.DataFrame(columns=[
                "strategy", "entry_ts", "exit_ts", "legs_summary",
                "underlying_entry", "underlying_exit", "entry_value",
                "exit_value", "pnl", "commission", "slippage", "exit_reason",
                "max_drawdown", "max_unrealized",
            ])
        return pd.DataFrame([t.__dict__ for t in self.closed_trades])
