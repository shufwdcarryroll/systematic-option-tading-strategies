"""
Straddle: long-vol or short-vol play on ATM straddle.

Long straddle: buy ATM call + put. Long gamma, long vega, negative theta.
    Wins if SPY moves enough in either direction to overcome theta.

Short straddle: sell ATM call + put. Short gamma, short vega, positive theta.
    Wins on quiet, range-bound sessions. Tail risk is unbounded — `stop_loss_multiple`
    is critical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from engine.backtester import EntrySignal
from engine.portfolio import Portfolio
from engine.positions import Leg

from .base import BaseStrategy, StrategyConfig

Direction = Literal["long", "short"]


@dataclass
class StraddleConfig(StrategyConfig):
    direction: Direction = "long"
    enter_once_per_session: bool = True


class StraddleStrategy(BaseStrategy):
    name = "straddle"

    def __init__(self, cfg: StraddleConfig):
        super().__init__(cfg)
        self.cfg: StraddleConfig = cfg
        self._session_entries: dict = {}

    def generate_signals(self, ts: pd.Timestamp, chain: pd.DataFrame,
                         spot: float, portfolio: Portfolio) -> list[EntrySignal]:
        if not self.in_entry_window(ts):
            return []
        if len(portfolio.open_positions) >= self.cfg.max_concurrent_positions:
            return []
        if self.cfg.enter_once_per_session and self._session_entries.get(ts.date()):
            return []

        atm_call = self.find_atm_strike(chain, spot, "call")
        atm_put = self.find_atm_strike(chain, spot, "put")

        n = self.cfg.contracts_per_trade
        legs = [
            Leg("call", float(atm_call["strike"]), self.cfg.direction, n, 0, 0, 0, 0),
            Leg("put",  float(atm_put["strike"]),  self.cfg.direction, n, 0, 0, 0, 0),
        ]
        if self.cfg.enter_once_per_session:
            self._session_entries[ts.date()] = True
        return [EntrySignal(legs=legs)]
