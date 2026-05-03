"""
CLI for running backtests.

Usage:
    python run_backtest.py --strategy iron_condor --config config/iron_condor.yaml
    python run_backtest.py --strategy iron_condor --config config/iron_condor.yaml \
        --output-dir results/ic_run_001 --plots
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

from engine.backtester import Backtester, BacktestConfig
from engine.execution import ExecutionConfig
from engine.metrics import compute_metrics, format_metrics_table
from strategies import build_strategy
from utils import data_loader, visualization


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Run a SPY 0DTE strategy backtest.")
    p.add_argument("--strategy", required=True, help="Strategy name (e.g. iron_condor)")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument("--data-dir", default="data", help="Directory with parquet data")
    p.add_argument("--output-dir", default="results", help="Where to write trade logs / plots")
    p.add_argument("--plots", action="store_true", help="Save PNG plots")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    _setup_logging(args.verbose)

    cfg_path = Path(args.config)
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    if cfg.get("strategy") != args.strategy:
        print(f"WARNING: --strategy ({args.strategy}) != config strategy ({cfg.get('strategy')}). "
              "Using --strategy.")

    strat = build_strategy(args.strategy, cfg.get("params", {}))

    # Load data
    spy = data_loader.load_spy_intraday(Path(args.data_dir) / "spy_intraday.parquet")
    chain = data_loader.load_options_chain(Path(args.data_dir) / "options_chain.parquet")

    # Wire SPY bars into ORB strategy if applicable
    if hasattr(strat, "set_spy_data"):
        strat.set_spy_data(spy.reset_index())

    # Build backtest config
    bt_yaml = cfg.get("backtest", {})
    exec_yaml = cfg.get("execution", {})
    bt_cfg = BacktestConfig(
        initial_capital=bt_yaml.get("initial_capital", 100_000.0),
        force_close_at_session_end=bt_yaml.get("force_close_at_session_end", True),
        execution=ExecutionConfig(
            slippage_pct_of_spread=exec_yaml.get("slippage_pct_of_spread", 0.5),
            commission_per_contract=exec_yaml.get("commission_per_contract", 0.65),
            regulatory_fee_per_contract=exec_yaml.get("regulatory_fee_per_contract", 0.04),
        ),
    )

    spy_for_engine = spy.reset_index()
    bt = Backtester(spy_for_engine, chain, strat, bt_cfg)
    portfolio = bt.run()

    # Metrics
    equity = portfolio.equity_series
    trades = portfolio.trades_df
    metrics = compute_metrics(equity, trades, bt_cfg.initial_capital)

    print("\n" + "=" * 60)
    print(f" Strategy: {args.strategy}")
    print(f" Config:   {args.config}")
    print("=" * 60)
    print(format_metrics_table(metrics))
    print("=" * 60)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trades.to_csv(out / "trades.csv", index=False)
    equity.to_csv(out / "equity_curve.csv")
    with (out / "metrics.json").open("w") as f:
        json.dump(metrics.to_dict(), f, indent=2, default=str)
    print(f"\nResults written to {out.resolve()}")

    if args.plots:
        visualization.plot_equity_curve(equity, f"{args.strategy} equity curve",
                                        save=out / "equity_curve.png")
        visualization.plot_trade_pnl(trades, save=out / "trade_pnl.png")
        visualization.plot_return_distribution(trades, save=out / "pnl_distribution.png")
        visualization.plot_intraday_performance(equity, save=out / "intraday_profile.png")
        print(f"Plots saved to {out.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
