"""Tests for strategy logic."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.backtester import Backtester, BacktestConfig
from strategies import (
    CreditSpreadConfig, CreditSpreadStrategy,
    GammaScalpingConfig, GammaScalpingStrategy,
    IronCondorConfig, IronCondorStrategy,
    ORBConfig, ORBOverlayStrategy,
    StraddleConfig, StraddleStrategy,
    build_strategy,
)
from utils import data_loader

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def spy():
    return data_loader.load_spy_intraday(DATA_DIR / "spy_intraday.parquet").reset_index()


@pytest.fixture(scope="module")
def chain():
    return data_loader.load_options_chain(DATA_DIR / "options_chain.parquet")


class TestStrategyFactory:
    def test_build_iron_condor(self):
        s = build_strategy("iron_condor", {"contracts_per_trade": 2})
        assert s.name == "iron_condor"
        assert s.cfg.contracts_per_trade == 2

    def test_unknown_strategy_raises(self):
        with pytest.raises(KeyError):
            build_strategy("nonexistent", {})

    def test_extra_params_ignored(self):
        # Should silently drop fields not in the dataclass
        s = build_strategy("iron_condor", {"some_random_field": 99})
        assert s.cfg.contracts_per_trade == 1  # default


class TestIronCondor:
    def test_runs_to_completion(self, spy, chain):
        strat = IronCondorStrategy(IronCondorConfig(
            short_delta=0.15, wing_width=5.0, min_credit=0.10,
            entry_window_start="10:00", entry_window_end="11:30",
        ))
        bt = Backtester(spy, chain, strat, BacktestConfig())
        pf = bt.run()
        assert len(pf.closed_trades) > 0

    def test_iron_condor_has_4_legs(self, spy, chain):
        strat = IronCondorStrategy(IronCondorConfig(
            short_delta=0.15, wing_width=5.0, min_credit=0.10,
        ))
        bt = Backtester(spy, chain, strat, BacktestConfig())
        pf = bt.run()
        assert all(t.legs_summary.count("|") == 3 for t in pf.closed_trades), \
            "IC trades should have 4 legs (3 pipe separators)"


class TestCreditSpread:
    def test_put_credit_spread_runs(self, spy, chain):
        strat = CreditSpreadStrategy(CreditSpreadConfig(
            spread_side="put", short_delta=0.20, wing_width=5.0,
            min_credit=0.05,
        ))
        bt = Backtester(spy, chain, strat, BacktestConfig())
        pf = bt.run()
        assert len(pf.closed_trades) > 0


class TestStraddle:
    def test_long_straddle_runs(self, spy, chain):
        strat = StraddleStrategy(StraddleConfig(direction="long"))
        bt = Backtester(spy, chain, strat, BacktestConfig())
        pf = bt.run()
        assert len(pf.closed_trades) > 0

    def test_short_straddle_runs(self, spy, chain):
        strat = StraddleStrategy(StraddleConfig(
            direction="short", stop_loss_multiple=2.0,
        ))
        bt = Backtester(spy, chain, strat, BacktestConfig())
        pf = bt.run()
        assert len(pf.closed_trades) > 0


class TestGammaScalping:
    def test_runs_to_completion(self, spy, chain):
        strat = GammaScalpingStrategy(GammaScalpingConfig())
        bt = Backtester(spy, chain, strat, BacktestConfig())
        pf = bt.run()
        assert len(pf.closed_trades) > 0


class TestORB:
    def test_orb_requires_spy_data(self, spy, chain):
        strat = ORBOverlayStrategy(ORBConfig(target_delta=0.30))
        strat.set_spy_data(spy)
        bt = Backtester(spy, chain, strat, BacktestConfig())
        pf = bt.run()
        # ORB may or may not enter — depends on data — but should not crash
        assert pf is not None


class TestExitLogic:
    def test_force_close_at_session_end(self, spy, chain):
        strat = IronCondorStrategy(IronCondorConfig(
            short_delta=0.15, wing_width=5.0, min_credit=0.10,
            time_exit_minutes_before_close=0,
        ))
        bt = Backtester(spy, chain, strat, BacktestConfig(force_close_at_session_end=True))
        pf = bt.run()
        # No positions should remain open
        assert len(pf.open_positions) == 0
