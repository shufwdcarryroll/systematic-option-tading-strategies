"""
Opening Range Breakout (ORB) + options overlay.

Logic:
    - Define the opening range as the high/low of the first N minutes (default 15).
    - When SPY breaks above the range, buy OTM 0DTE calls.
    - When SPY breaks below the range, buy OTM 0DTE puts.
    - Manage with profit target / stop loss / time exit (inherited from BaseStrategy).

Notes on data flow:
    - Strategy needs SPY intraday bars to compute opening range. We pass them
      via `set_spy_data()` before running so the strategy can look up bars.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from engine.backtester import EntrySignal
from engine.portfolio import Portfolio
from engine.positions import Leg

from .base import BaseStrategy, StrategyConfig


@dataclass
class ORBConfig(StrategyConfig):
    range_minutes: int = 15
    breakout_buffer_pct: float = 0.0005   # require break beyond range by 5bps
    target_delta: float = 0.30             # OTM-ish to keep cost low
    enter_once_per_session: bool = True


class ORBOverlayStrategy(BaseStrategy):
    name = "orb_overlay"

    def __init__(self, cfg: ORBConfig):
        super().__init__(cfg)
        self.cfg: ORBConfig = cfg
        self._spy: pd.DataFrame | None = None
        self._session_entries: dict = {}
        self._session_ranges: dict = {}

    def set_spy_data(self, spy: pd.DataFrame) -> None:
        df = spy.copy()
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")
        df.index = pd.to_datetime(df.index)
        self._spy = df.sort_index()

    def _opening_range(self, ts: pd.Timestamp) -> tuple[float, float] | None:
        if self._spy is None:
            return None
        date = ts.date()
        if date in self._session_ranges:
            return self._session_ranges[date]

        open_ts = pd.Timestamp(date).replace(hour=9, minute=30)
        range_end = open_ts + pd.Timedelta(minutes=self.cfg.range_minutes)
        if ts < range_end:
            return None  # range not yet defined

        bars = self._spy.loc[open_ts:range_end]
        if bars.empty:
            return None
        hi, lo = float(bars["high"].max()), float(bars["low"].min())
        self._session_ranges[date] = (hi, lo)
        return (hi, lo)

    def generate_signals(self, ts: pd.Timestamp, chain: pd.DataFrame,
                         spot: float, portfolio: Portfolio) -> list[EntrySignal]:
        if not self.in_entry_window(ts):
            return []
        if len(portfolio.open_positions) >= self.cfg.max_concurrent_positions:
            return []
        if self.cfg.enter_once_per_session and self._session_entries.get(ts.date()):
            return []

        rng = self._opening_range(ts)
        if rng is None:
            return []
        hi, lo = rng
        buf = self.cfg.breakout_buffer_pct

        if spot > hi * (1 + buf):
            row = self.find_strike_by_delta(chain, self.cfg.target_delta, "call")
            if row is None:
                return []
            n = self.cfg.contracts_per_trade
            legs = [Leg("call", float(row["strike"]), "long", n, 0, 0, 0, 0)]
            if self.cfg.enter_once_per_session:
                self._session_entries[ts.date()] = True
            return [EntrySignal(legs=legs, metadata={"breakout": "up"})]

        if spot < lo * (1 - buf):
            row = self.find_strike_by_delta(chain, self.cfg.target_delta, "put")
            if row is None:
                return []
            n = self.cfg.contracts_per_trade
            legs = [Leg("put", float(row["strike"]), "long", n, 0, 0, 0, 0)]
            if self.cfg.enter_once_per_session:
                self._session_entries[ts.date()] = True
            return [EntrySignal(legs=legs, metadata={"breakout": "down"})]

        return []
