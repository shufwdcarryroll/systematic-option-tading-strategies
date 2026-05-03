"""Tests for engine pieces: execution, portfolio, metrics."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from engine import (
    BacktestConfig, ExecutionConfig, Portfolio, compute_metrics,
)
from engine.execution import fill_buy, fill_sell
from engine.positions import Leg, Position


# ---------------- Execution -----------------------------------------------

class TestExecution:
    def test_buy_pays_above_mid(self):
        cfg = ExecutionConfig(slippage_pct_of_spread=0.5)
        f = fill_buy(bid=1.00, ask=1.10, contracts=1, cfg=cfg)
        # Mid = 1.05, should pay 1.05 + 0.025 = 1.075 -> rounded to 1.08 or 1.07
        assert f.price > 1.05
        assert f.price <= 1.10

    def test_sell_receives_below_mid(self):
        cfg = ExecutionConfig(slippage_pct_of_spread=0.5)
        f = fill_sell(bid=1.00, ask=1.10, contracts=1, cfg=cfg)
        assert f.price < 1.05
        assert f.price >= 1.00

    def test_full_spread_slippage(self):
        cfg = ExecutionConfig(slippage_pct_of_spread=1.0)
        # 100% means cross full half-spread
        fb = fill_buy(bid=1.00, ask=1.20, contracts=1, cfg=cfg)
        # Mid 1.10, half spread 0.10, so buy at 1.20 (capped at ask)
        assert fb.price == pytest.approx(1.20)

    def test_commission_scales_with_contracts(self):
        cfg = ExecutionConfig(commission_per_contract=0.65)
        f1 = fill_buy(1.00, 1.10, 1, cfg)
        f10 = fill_buy(1.00, 1.10, 10, cfg)
        assert f10.commission == pytest.approx(f1.commission * 10)


# ---------------- Portfolio -----------------------------------------------

class TestPortfolio:
    def _make_position(self, strategy="test"):
        legs = [
            Leg("call", 510, "short", 1, 1.00, 0.20, 0.5, 0.05),
            Leg("call", 515, "long",  1, 0.40, 0.20, 0.3, 0.04),
        ]
        return Position(
            strategy=strategy,
            entry_ts=datetime(2026, 4, 27, 10, 0),
            legs=legs,
            underlying_at_entry=510.0,
        )

    def test_open_close_pnl(self):
        pf = Portfolio(initial_capital=100_000.0)
        pos = self._make_position()
        # Net credit = (1.00 - 0.40) * 100 = 60
        cf_in = (1.00 - 0.40) * 100  # 60 dollars
        pf.open_position(pos, cf_in, commission=2.0, slippage=0.5)
        # Close at full max profit (worthless)
        cf_out = 0.0
        trade = pf.close_position(pos, datetime(2026, 4, 27, 15, 55),
                                  cf_out, commission=2.0,
                                  slippage=0.0, underlying_exit=510.0,
                                  exit_reason="time_exit")
        assert trade.pnl == pytest.approx(60.0 - 4.0)  # commission both sides
        assert pf.cash == pytest.approx(100_000.0 + 60 - 4)

    def test_equity_series_records(self):
        pf = Portfolio(100_000)
        pf.mark_to_market(datetime(2026, 4, 27, 10, 0), 0.0)
        pf.mark_to_market(datetime(2026, 4, 27, 11, 0), 50.0)
        eq = pf.equity_series
        assert len(eq) == 2
        assert eq.iloc[1] > eq.iloc[0]


# ---------------- Metrics -------------------------------------------------

class TestMetrics:
    def test_empty_metrics(self):
        m = compute_metrics(pd.Series(dtype=float), pd.DataFrame())
        assert m.n_trades == 0
        assert m.total_pnl == 0

    def test_basic_metrics(self):
        idx = pd.date_range("2026-04-27 09:30", periods=10, freq="1h")
        equity = pd.Series([100_000 + i * 50 for i in range(10)], index=idx)
        trades = pd.DataFrame({
            "pnl": [50, -30, 80, -20, 100],
        })
        m = compute_metrics(equity, trades)
        assert m.n_trades == 5
        assert m.win_rate == pytest.approx(0.6)
        assert m.total_pnl == pytest.approx(180)
        assert m.avg_win == pytest.approx((50 + 80 + 100) / 3)
        assert m.avg_loss == pytest.approx((-30 + -20) / 2)

    def test_max_drawdown_negative(self):
        idx = pd.date_range("2026-04-27", periods=5, freq="1D")
        # Goes up, then down
        equity = pd.Series([100, 110, 105, 90, 95], index=idx, dtype=float)
        trades = pd.DataFrame({"pnl": [10, -5, -15, 5]})
        m = compute_metrics(equity, trades)
        assert m.max_drawdown_dollars < 0
        assert m.max_drawdown_dollars == pytest.approx(-20.0)
