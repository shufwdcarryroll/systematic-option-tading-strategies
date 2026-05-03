"""
Interactive Streamlit dashboard for the SPY 0DTE Strategy Lab.

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from engine.backtester import Backtester, BacktestConfig
from engine.execution import ExecutionConfig
from engine.metrics import compute_metrics
from strategies import REGISTRY, build_strategy
from utils import data_loader, visualization


DATA_DIR = Path("data")
CONFIG_DIR = Path("config")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    spy = data_loader.load_spy_intraday(DATA_DIR / "spy_intraday.parquet").reset_index()
    chain = data_loader.load_options_chain(DATA_DIR / "options_chain.parquet")
    return spy, chain


def main() -> None:
    st.set_page_config(page_title="SPY 0DTE Strategy Lab", layout="wide")
    st.title("SPY 0DTE Strategy Lab")
    st.caption("Synthetic backtests on structured 0DTE data. Not investment advice.")

    spy, chain = load_data()
    sessions = pd.Series(chain["timestamp"].dt.date.unique()).sort_values().tolist()
    st.sidebar.markdown(f"**Data:** {len(sessions)} sessions, "
                        f"{spy.shape[0]:,} bars, {chain.shape[0]:,} chain rows")

    # ---- strategy selection ------------------------------------------
    st.sidebar.header("Strategy")
    strat_name = st.sidebar.selectbox("Choose strategy", list(REGISTRY.keys()))

    # Pull defaults from the YAML config if it exists.
    yaml_path = CONFIG_DIR / f"{strat_name}.yaml"
    defaults = {}
    if yaml_path.exists():
        with yaml_path.open() as f:
            cfg_yaml = yaml.safe_load(f)
        defaults = cfg_yaml.get("params", {})

    st.sidebar.header("Parameters")
    params: dict = {}

    # Common parameters
    params["contracts_per_trade"] = st.sidebar.number_input(
        "Contracts per trade", 1, 50, defaults.get("contracts_per_trade", 1))
    params["entry_window_start"] = st.sidebar.text_input(
        "Entry window start (HH:MM)", defaults.get("entry_window_start", "10:00"))
    params["entry_window_end"] = st.sidebar.text_input(
        "Entry window end (HH:MM)", defaults.get("entry_window_end", "12:00"))
    params["profit_target_pct"] = st.sidebar.slider(
        "Profit target (% of credit/debit)",
        0.10, 2.0, float(defaults.get("profit_target_pct", 0.5)), step=0.05)
    params["stop_loss_multiple"] = st.sidebar.slider(
        "Stop loss (x credit/debit)",
        0.25, 5.0, float(defaults.get("stop_loss_multiple", 2.0)), step=0.25)
    params["time_exit_minutes_before_close"] = st.sidebar.slider(
        "Time exit (mins before close)",
        0, 60, defaults.get("time_exit_minutes_before_close", 10))

    # Strategy-specific params
    if strat_name == "iron_condor":
        params["short_delta"] = st.sidebar.slider(
            "Short delta", 0.05, 0.40, float(defaults.get("short_delta", 0.15)), step=0.01)
        params["wing_width"] = st.sidebar.slider(
            "Wing width ($)", 1.0, 20.0, float(defaults.get("wing_width", 5.0)), step=0.5)
        params["min_credit"] = st.sidebar.slider(
            "Min credit ($)", 0.0, 2.0, float(defaults.get("min_credit", 0.30)), step=0.05)
    elif strat_name == "credit_spread":
        params["spread_side"] = st.sidebar.selectbox(
            "Side", ["put", "call"],
            index=0 if defaults.get("spread_side", "put") == "put" else 1)
        params["short_delta"] = st.sidebar.slider(
            "Short delta", 0.05, 0.40, float(defaults.get("short_delta", 0.20)), step=0.01)
        params["wing_width"] = st.sidebar.slider(
            "Wing width ($)", 1.0, 20.0, float(defaults.get("wing_width", 5.0)), step=0.5)
        params["min_credit"] = st.sidebar.slider(
            "Min credit ($)", 0.0, 2.0, float(defaults.get("min_credit", 0.30)), step=0.05)
    elif strat_name == "straddle":
        params["direction"] = st.sidebar.selectbox(
            "Direction", ["long", "short"],
            index=0 if defaults.get("direction", "long") == "long" else 1)
    elif strat_name == "gamma_scalping":
        params["rebalance_interval_minutes"] = st.sidebar.slider(
            "Rebalance interval (min)", 5, 60,
            defaults.get("rebalance_interval_minutes", 15))
    elif strat_name == "orb_overlay":
        params["range_minutes"] = st.sidebar.slider(
            "Opening range (min)", 5, 60, defaults.get("range_minutes", 15))
        params["target_delta"] = st.sidebar.slider(
            "Target delta", 0.10, 0.50,
            float(defaults.get("target_delta", 0.30)), step=0.05)

    # Execution
    st.sidebar.header("Execution")
    slip_pct = st.sidebar.slider("Slippage (% of spread)", 0.0, 1.0, 0.5, 0.1)
    comm = st.sidebar.number_input("Commission per contract ($)", 0.0, 5.0, 0.65)

    # ---- run ---------------------------------------------------------
    if st.sidebar.button("Run backtest", type="primary"):
        strat = build_strategy(strat_name, params)
        if hasattr(strat, "set_spy_data"):
            strat.set_spy_data(spy)
        bt_cfg = BacktestConfig(
            initial_capital=100_000,
            execution=ExecutionConfig(
                slippage_pct_of_spread=slip_pct, commission_per_contract=comm,
            ),
        )
        with st.spinner("Running backtest..."):
            bt = Backtester(spy, chain, strat, bt_cfg)
            pf = bt.run()
        st.session_state["pf"] = pf
        st.session_state["strat_name"] = strat_name

    # ---- results -----------------------------------------------------
    if "pf" not in st.session_state:
        st.info("Configure your strategy in the sidebar and click **Run backtest**.")
        return

    pf = st.session_state["pf"]
    equity = pf.equity_series
    trades = pf.trades_df
    metrics = compute_metrics(equity, trades)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total PnL", f"${metrics.total_pnl:,.2f}")
    c2.metric("Win rate", f"{metrics.win_rate:.1%}")
    c3.metric("# Trades", metrics.n_trades)
    c4.metric("Sharpe (ann)", f"{metrics.sharpe_annualized:.2f}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg win", f"${metrics.avg_win:,.2f}")
    c2.metric("Avg loss", f"${metrics.avg_loss:,.2f}")
    c3.metric("Profit factor", f"{metrics.profit_factor:.2f}")
    c4.metric("Max drawdown", f"${metrics.max_drawdown_dollars:,.2f}")

    st.subheader("Equity curve")
    st.pyplot(visualization.plot_equity_curve(
        equity, f"{st.session_state['strat_name']} equity"))

    st.subheader("Trade-by-trade PnL")
    st.pyplot(visualization.plot_trade_pnl(trades))

    st.subheader("PnL distribution")
    st.pyplot(visualization.plot_return_distribution(trades))

    st.subheader("Trade log")
    if not trades.empty:
        display_cols = [
            "entry_ts", "exit_ts", "underlying_entry", "underlying_exit",
            "pnl", "exit_reason", "legs_summary",
        ]
        st.dataframe(trades[display_cols].round(2), use_container_width=True)
    else:
        st.write("No trades.")


if __name__ == "__main__":
    main()
