"""
Credit spread (vertical): sell one option, buy the wing for protection.

Two flavors selected via config:
    - put_credit_spread (bull spread): sell OTM put, buy further-OTM put
    - call_credit_spread (bear spread): sell OTM call, buy further-OTM call

Risk-defined; positive theta if held; max loss bounded by wing width.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from engine.backtester import EntrySignal
from engine.portfolio import Portfolio
from engine.positions import Leg

from .base import BaseStrategy, StrategyConfig

Side = Literal["put", "call"]


@dataclass
class CreditSpreadConfig(StrategyConfig):
    spread_side: Side = "put"           # "put" = bullish, "call" = bearish
    short_delta: float = 0.20
    wing_width: float = 5.0
    min_credit: float = 0.40
    enter_once_per_session: bool = True


class CreditSpreadStrategy(BaseStrategy):
    name = "credit_spread"

    def __init__(self, cfg: CreditSpreadConfig):
        super().__init__(cfg)
        self.cfg: CreditSpreadConfig = cfg
        self._session_entries: dict = {}

    def generate_signals(self, ts: pd.Timestamp, chain: pd.DataFrame,
                         spot: float, portfolio: Portfolio) -> list[EntrySignal]:
        if not self.in_entry_window(ts):
            return []
        if len(portfolio.open_positions) >= self.cfg.max_concurrent_positions:
            return []
        if self.cfg.enter_once_per_session and self._session_entries.get(ts.date()):
            return []

        short_row = self.find_strike_by_delta(chain, self.cfg.short_delta,
                                              self.cfg.spread_side)
        if short_row is None:
            return []

        if self.cfg.spread_side == "put":
            long_strike = short_row["strike"] - self.cfg.wing_width
        else:
            long_strike = short_row["strike"] + self.cfg.wing_width

        long_row_df = chain[(chain.strike == long_strike) &
                            (chain.option_type == self.cfg.spread_side)]
        if long_row_df.empty:
            return []
        long_row = long_row_df.iloc[0]

        est_credit = (float(short_row["mid"]) - float(long_row["mid"])) * 100.0
        if est_credit < self.cfg.min_credit * 100.0:
            return []

        n = self.cfg.contracts_per_trade
        legs = [
            Leg(self.cfg.spread_side, float(short_row["strike"]), "short", n, 0, 0, 0, 0),
            Leg(self.cfg.spread_side, float(long_row["strike"]),  "long",  n, 0, 0, 0, 0),
        ]
        if self.cfg.enter_once_per_session:
            self._session_entries[ts.date()] = True
        return [EntrySignal(legs=legs, metadata={"est_credit": est_credit})]
