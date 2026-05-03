"""Plotting helpers for backtest results. Matplotlib-only to keep deps light."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_equity_curve(equity: pd.Series, title: str = "Equity Curve",
                      save: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(equity.index, equity.values, linewidth=1.5)
    ax.fill_between(equity.index, equity.values, equity.iloc[0],
                    alpha=0.15)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Equity ($)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    return fig


def plot_trade_pnl(trades: pd.DataFrame, save: Path | None = None) -> plt.Figure:
    if trades.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No trades", ha="center", va="center")
        return fig
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#2ecc71" if p >= 0 else "#e74c3c" for p in trades["pnl"]]
    ax.bar(range(len(trades)), trades["pnl"], color=colors, alpha=0.85)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_title("Trade-by-Trade PnL")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("PnL ($)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    return fig


def plot_return_distribution(trades: pd.DataFrame, save: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    if trades.empty:
        ax.text(0.5, 0.5, "No trades", ha="center", va="center")
        return fig
    pnl = trades["pnl"].values
    ax.hist(pnl, bins=30, alpha=0.75, edgecolor="black")
    ax.axvline(np.mean(pnl), color="red", linestyle="--",
               label=f"Mean = ${np.mean(pnl):.2f}")
    ax.axvline(np.median(pnl), color="orange", linestyle="--",
               label=f"Median = ${np.median(pnl):.2f}")
    ax.set_title("Distribution of Trade PnL")
    ax.set_xlabel("PnL per trade ($)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    return fig


def plot_intraday_performance(equity: pd.Series, save: Path | None = None) -> plt.Figure:
    """Average intraday equity profile, grouped by minute-of-day across sessions."""
    fig, ax = plt.subplots(figsize=(10, 4))
    if equity.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig
    df = equity.to_frame("equity")
    df["date"] = df.index.date
    df["minute"] = df.index.strftime("%H:%M")
    # Session-relative PnL
    df["session_pnl"] = df.groupby("date")["equity"].transform(lambda x: x - x.iloc[0])
    avg = df.groupby("minute")["session_pnl"].mean()
    ax.plot(range(len(avg)), avg.values, linewidth=1.5)
    ax.axhline(0, color="k", linewidth=0.5)
    step = max(1, len(avg) // 10)
    ax.set_xticks(range(0, len(avg), step))
    ax.set_xticklabels(avg.index[::step], rotation=45)
    ax.set_title("Average Intraday PnL (relative to session open)")
    ax.set_xlabel("Time of day")
    ax.set_ylabel("Avg session PnL ($)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    return fig
