"""
Event-driven backtester.

Loop structure (per session):
    for snapshot_ts in option_chain_snapshots:
        chain = chain_at(snapshot_ts)
        spot  = spy.close_at(snapshot_ts)

        # 1) Mark all open positions
        portfolio.mark_to_market(snapshot_ts, mtm_value(open_positions, chain))

        # 2) Strategy decides on exits (stop loss, take profit, time-based)
        for pos in open_positions:
            decision = strategy.should_exit(pos, snapshot_ts, chain, spot)
            if decision.exit:
                close_position(...)

        # 3) Strategy decides on new entries
        signals = strategy.generate_signals(snapshot_ts, chain, spot)
        for signal in signals:
            open_position(...)

        # 4) Force-close any open positions at session end (cash-settle 0DTE)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np
import pandas as pd

from .execution import ExecutionConfig, fill_buy, fill_sell
from .portfolio import Portfolio
from .positions import Leg, Position

log = logging.getLogger(__name__)


# ---------------- Strategy protocol --------------------------------------

@dataclass
class EntrySignal:
    legs: list[Leg]                  # legs with all entry fields populated
    metadata: dict | None = None


@dataclass
class ExitDecision:
    exit: bool
    reason: str = ""


class Strategy(Protocol):
    name: str

    def generate_signals(self, ts: pd.Timestamp, chain: pd.DataFrame,
                         spot: float, portfolio: Portfolio) -> list[EntrySignal]: ...
    def should_exit(self, position: Position, ts: pd.Timestamp,
                    chain: pd.DataFrame, spot: float) -> ExitDecision: ...


# ---------------- Backtester ---------------------------------------------

@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    execution: ExecutionConfig = None  # type: ignore
    force_close_at_session_end: bool = True

    def __post_init__(self):
        if self.execution is None:
            self.execution = ExecutionConfig()


class Backtester:
    def __init__(self, spy: pd.DataFrame, chain: pd.DataFrame,
                 strategy: Strategy, cfg: BacktestConfig):
        self.spy = spy
        self.chain = chain
        self.strategy = strategy
        self.cfg = cfg
        self.portfolio = Portfolio(cfg.initial_capital)

    # -- helpers -----------------------------------------------------------

    def _quote(self, snapshot: pd.DataFrame, strike: float, opt: str) -> pd.Series:
        row = snapshot[(snapshot.strike == strike) & (snapshot.option_type == opt)]
        if row.empty:
            # Fallback: nearest available strike
            mask = snapshot.option_type == opt
            sub = snapshot[mask]
            if sub.empty:
                raise ValueError(f"No {opt} quotes in snapshot")
            idx = (sub.strike - strike).abs().idxmin()
            return sub.loc[idx]
        return row.iloc[0]

    def _mtm_open_positions(self, snapshot: pd.DataFrame) -> float:
        total = 0.0
        for pos in self.portfolio.open_positions:
            for leg in pos.legs:
                q = self._quote(snapshot, leg.strike, leg.option_type)
                mid = float(q["mid"])
                total += leg.signed_qty * mid * 100.0
        return total

    def _execute_entry(self, signal: EntrySignal, ts: pd.Timestamp,
                       snapshot: pd.DataFrame, spot: float) -> None:
        legs_filled: list[Leg] = []
        cash_flow = 0.0
        comm = 0.0
        slip = 0.0
        for leg in signal.legs:
            q = self._quote(snapshot, leg.strike, leg.option_type)
            bid, ask = float(q["bid"]), float(q["ask"])
            if leg.side == "long":
                f = fill_buy(bid, ask, leg.contracts, self.cfg.execution)
                cash_flow -= f.price * leg.contracts * 100.0
            else:
                f = fill_sell(bid, ask, leg.contracts, self.cfg.execution)
                cash_flow += f.price * leg.contracts * 100.0
            comm += f.commission
            slip += f.slippage_dollars

            legs_filled.append(Leg(
                option_type=leg.option_type,
                strike=leg.strike,
                side=leg.side,
                contracts=leg.contracts,
                entry_price=f.price,
                entry_iv=float(q["iv"]),
                entry_delta=float(q["delta"]),
                entry_gamma=float(q["gamma"]),
            ))

        position = Position(
            strategy=self.strategy.name,
            entry_ts=ts.to_pydatetime(),
            legs=legs_filled,
            underlying_at_entry=spot,
            metadata=(signal.metadata or {}).copy(),
        )
        self.portfolio.open_position(position, cash_flow, comm, slip)
        log.info(f"[{ts}] OPEN {self.strategy.name}: {len(legs_filled)} legs, cf=${cash_flow:.2f}")

    def _execute_exit(self, position: Position, ts: pd.Timestamp,
                      snapshot: pd.DataFrame, spot: float, reason: str) -> None:
        cash_flow = 0.0
        comm = 0.0
        slip = 0.0
        for leg in position.legs:
            q = self._quote(snapshot, leg.strike, leg.option_type)
            bid, ask = float(q["bid"]), float(q["ask"])
            # Closing flips the side
            if leg.side == "long":
                f = fill_sell(bid, ask, leg.contracts, self.cfg.execution)
                cash_flow += f.price * leg.contracts * 100.0
            else:
                f = fill_buy(bid, ask, leg.contracts, self.cfg.execution)
                cash_flow -= f.price * leg.contracts * 100.0
            comm += f.commission
            slip += f.slippage_dollars
        trade = self.portfolio.close_position(
            position, ts.to_pydatetime(), cash_flow, comm, slip, spot, reason,
        )
        log.info(f"[{ts}] CLOSE {trade.strategy} ({reason}): pnl=${trade.pnl:.2f}")

    def _settle_at_expiry(self, ts: pd.Timestamp, spot: float) -> None:
        """Cash-settle every remaining 0DTE position to intrinsic at close."""
        # Iterate over a snapshot since list mutates.
        for pos in list(self.portfolio.open_positions):
            cf = 0.0
            for leg in pos.legs:
                if leg.option_type == "call":
                    intrinsic = max(spot - leg.strike, 0.0)
                else:
                    intrinsic = max(leg.strike - spot, 0.0)
                cf += leg.signed_qty * intrinsic * 100.0
            # Settlement: no commission, no slippage in synthetic close.
            trade = self.portfolio.close_position(
                pos, ts.to_pydatetime(), cf, 0.0, 0.0, spot, "expiry_settle",
            )
            log.info(f"[{ts}] EXPIRY SETTLE {trade.strategy}: pnl=${trade.pnl:.2f}")

    # -- main loop ---------------------------------------------------------

    def run(self) -> Portfolio:
        snapshots = self.chain["timestamp"].drop_duplicates().sort_values().tolist()
        spy_indexed = self.spy.set_index("timestamp") if "timestamp" in self.spy.columns else self.spy

        # Group snapshots by session (date)
        sessions: dict = {}
        for ts in snapshots:
            sessions.setdefault(ts.date(), []).append(ts)

        for session_date, session_snaps in sessions.items():
            for ts in session_snaps:
                snapshot = self.chain[self.chain["timestamp"] == ts]
                spot = float(spy_indexed.loc[:ts]["close"].iloc[-1])

                # 1) MTM
                mtm = self._mtm_open_positions(snapshot)
                self.portfolio.mark_to_market(ts.to_pydatetime(), mtm)

                # Track running drawdown / unrealized for each open position
                for pos in self.portfolio.open_positions:
                    entry_cf = pos.metadata.get("entry_cash_flow", 0.0)
                    leg_mtm = 0.0
                    for leg in pos.legs:
                        q = self._quote(snapshot, leg.strike, leg.option_type)
                        leg_mtm += leg.signed_qty * float(q["mid"]) * 100.0
                    unreal = entry_cf + leg_mtm
                    pos.metadata["max_unrealized"] = max(pos.metadata.get("max_unrealized", 0.0), unreal)
                    pos.metadata["max_drawdown"] = min(pos.metadata.get("max_drawdown", 0.0), unreal)

                # 2) Exit checks
                for pos in list(self.portfolio.open_positions):
                    decision = self.strategy.should_exit(pos, ts, snapshot, spot)
                    if decision.exit:
                        self._execute_exit(pos, ts, snapshot, spot, decision.reason)

                # 3) New entries (skip if it's the very last snapshot of session)
                if ts != session_snaps[-1]:
                    signals = self.strategy.generate_signals(ts, snapshot, spot, self.portfolio)
                    for sig in signals:
                        self._execute_entry(sig, ts, snapshot, spot)

            # 4) Force close at session end
            if self.cfg.force_close_at_session_end and self.portfolio.open_positions:
                last_ts = session_snaps[-1]
                last_spot = float(spy_indexed.loc[:last_ts]["close"].iloc[-1])
                self._settle_at_expiry(last_ts, last_spot)

        return self.portfolio
