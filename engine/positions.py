"""Position, leg, and trade dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

OptionType = Literal["call", "put"]
Side = Literal["long", "short"]


@dataclass
class Leg:
    """A single option leg in a position."""
    option_type: OptionType
    strike: float
    side: Side
    contracts: int   # positive integer; sign carried by `side`
    entry_price: float
    entry_iv: float
    entry_delta: float
    entry_gamma: float

    @property
    def signed_qty(self) -> int:
        return self.contracts if self.side == "long" else -self.contracts


@dataclass
class Position:
    """A complete position, possibly multi-leg."""
    strategy: str
    entry_ts: datetime
    legs: list[Leg]
    underlying_at_entry: float
    metadata: dict = field(default_factory=dict)

    def net_credit_debit(self) -> float:
        """Negative = paid debit (net long), Positive = received credit (net short)."""
        # 100 multiplier for SPY options (each contract = 100 shares)
        total = 0.0
        for leg in self.legs:
            cf = -leg.signed_qty * leg.entry_price * 100.0
            total += cf
        return total


@dataclass
class Trade:
    """Closed trade record."""
    strategy: str
    entry_ts: datetime
    exit_ts: datetime
    legs_summary: str
    underlying_entry: float
    underlying_exit: float
    entry_value: float    # signed cash flow at entry
    exit_value: float     # signed cash flow at exit
    pnl: float
    commission: float
    slippage: float
    exit_reason: str
    max_drawdown: float = 0.0
    max_unrealized: float = 0.0
