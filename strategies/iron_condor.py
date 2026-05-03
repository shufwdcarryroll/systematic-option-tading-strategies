"""
Short Iron Condor: sell OTM put spread + sell OTM call spread.

Profile:
    - Net credit at entry
    - Max profit if SPY closes between short strikes
    - Max loss = wing width - credit
    - Negative gamma, positive theta -> the canonical 0DTE income trade

Implementation:
    - Pick short strikes by delta (e.g. 15-delta short put / call)
    - Pick long strikes by fixed dollar wing width
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from engine.backtester import EntrySignal
from engine.portfolio import Portfolio
from engine.positions import Leg

from .base import BaseStrategy, StrategyConfig


@dataclass
class IronCondorConfig(StrategyConfig):
    short_delta: float = 0.15           # |delta| target for short strikes
    wing_width: float = 5.0             # $ from short strike to long strike
    min_credit: float = 0.50             # require at least this much per spread
    enter_once_per_session: bool = True


class IronCondorStrategy(BaseStrategy):
    name = "iron_condor"

    def __init__(self, cfg: IronCondorConfig):
        super().__init__(cfg)
        self.cfg: IronCondorConfig = cfg
        self._session_entries: dict = {}

    def generate_signals(self, ts: pd.Timestamp, chain: pd.DataFrame,
                         spot: float, portfolio: Portfolio) -> list[EntrySignal]:
        if not self.in_entry_window(ts):
            return []
        if len(portfolio.open_positions) >= self.cfg.max_concurrent_positions:
            return []
        if self.cfg.enter_once_per_session:
            session_date = ts.date()
            if self._session_entries.get(session_date):
                return []

        # Locate strikes
        short_call = self.find_strike_by_delta(chain, self.cfg.short_delta, "call")
        short_put = self.find_strike_by_delta(chain, self.cfg.short_delta, "put")
        if short_call is None or short_put is None:
            return []

        long_call_strike = short_call["strike"] + self.cfg.wing_width
        long_put_strike = short_put["strike"] - self.cfg.wing_width

        long_call_row = chain[(chain.strike == long_call_strike) & (chain.option_type == "call")]
        long_put_row = chain[(chain.strike == long_put_strike) & (chain.option_type == "put")]
        if long_call_row.empty or long_put_row.empty:
            return []
        long_call = long_call_row.iloc[0]
        long_put = long_put_row.iloc[0]

        # Estimated credit (using mids)
        est_credit = (
            float(short_call["mid"]) - float(long_call["mid"])
            + float(short_put["mid"]) - float(long_put["mid"])
        ) * 100.0
        if est_credit < self.cfg.min_credit * 100.0:
            return []

        n = self.cfg.contracts_per_trade
        legs = [
            Leg("call", float(short_call["strike"]), "short", n, 0.0, 0.0, 0.0, 0.0),
            Leg("call", float(long_call["strike"]), "long", n, 0.0, 0.0, 0.0, 0.0),
            Leg("put",  float(short_put["strike"]),  "short", n, 0.0, 0.0, 0.0, 0.0),
            Leg("put",  float(long_put["strike"]),   "long",  n, 0.0, 0.0, 0.0, 0.0),
        ]
        if self.cfg.enter_once_per_session:
            self._session_entries[ts.date()] = True
        return [EntrySignal(legs=legs, metadata={"est_credit": est_credit})]
