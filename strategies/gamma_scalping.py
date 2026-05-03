"""
Simplified gamma scalping.

Idea:
    - Buy ATM straddle (long gamma)
    - Periodically delta-hedge with shares (here: track delta drift and
      record a synthetic hedge PnL each rebalance)
    - The bet is realized vol > implied vol (your premium)

This is an intentionally simplified version. We do not actually trade
shares; we model the hedge by computing the hedging PnL between snapshots
based on net delta and spot move. This captures the strategy's economic
character (long gamma harvesting) while keeping the simulator clean.

In a real implementation you'd plumb share trades through the same
execution layer. Left as an extension exercise.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from engine.backtester import EntrySignal, ExitDecision
from engine.portfolio import Portfolio
from engine.positions import Leg, Position

from .base import BaseStrategy, StrategyConfig


@dataclass
class GammaScalpingConfig(StrategyConfig):
    rebalance_interval_minutes: int = 15
    enter_once_per_session: bool = True


class GammaScalpingStrategy(BaseStrategy):
    name = "gamma_scalping"

    def __init__(self, cfg: GammaScalpingConfig):
        super().__init__(cfg)
        self.cfg: GammaScalpingConfig = cfg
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
            Leg("call", float(atm_call["strike"]), "long", n, 0, 0, 0, 0),
            Leg("put",  float(atm_put["strike"]),  "long", n, 0, 0, 0, 0),
        ]
        if self.cfg.enter_once_per_session:
            self._session_entries[ts.date()] = True

        # Stash entry spot for hedge-PnL calc
        return [EntrySignal(legs=legs, metadata={
            "last_hedge_spot": spot,
            "last_hedge_ts": ts,
            "hedge_pnl": 0.0,
        })]

    def should_exit(self, position: Position, ts: pd.Timestamp,
                    chain: pd.DataFrame, spot: float) -> ExitDecision:
        # Apply the rebalance hedge between the last hedge time and now.
        last_spot = position.metadata.get("last_hedge_spot")
        last_ts = position.metadata.get("last_hedge_ts")
        if last_spot is not None and last_ts is not None:
            elapsed = (ts - pd.Timestamp(last_ts)).total_seconds() / 60.0
            if elapsed >= self.cfg.rebalance_interval_minutes:
                # Net delta of position before rebalance, using current chain
                net_delta = 0.0
                for leg in position.legs:
                    row = chain[(chain.strike == leg.strike) &
                                (chain.option_type == leg.option_type)]
                    if row.empty:
                        continue
                    d = float(row.iloc[0]["delta"])
                    net_delta += leg.signed_qty * d * 100.0
                # Hedge PnL = -net_delta * (spot - last_spot)
                # i.e., we shorted `net_delta` shares synthetically; if SPY
                # moves up, we lose on the short hedge. This is the "scalping" PnL.
                hedge_dollars = -net_delta * (spot - last_spot)
                position.metadata["hedge_pnl"] = (
                    position.metadata.get("hedge_pnl", 0.0) + hedge_dollars
                )
                position.metadata["last_hedge_spot"] = spot
                position.metadata["last_hedge_ts"] = ts

        return super().should_exit(position, ts, chain, spot)
