"""Risk and performance metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceMetrics:
    total_pnl: float
    n_trades: int
    n_wins: int
    n_losses: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    max_drawdown_dollars: float
    max_drawdown_pct: float
    sharpe_annualized: float
    sortino_annualized: float
    avg_trade_pnl: float
    median_trade_pnl: float
    largest_win: float
    largest_loss: float
    expectancy: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _max_drawdown(equity: pd.Series) -> tuple[float, float]:
    if equity.empty:
        return 0.0, 0.0
    peak = equity.cummax()
    dd_dollars = (equity - peak)
    max_dd_dollars = float(dd_dollars.min())
    # Percentage drawdown relative to running peak
    dd_pct = (equity / peak - 1.0)
    max_dd_pct = float(dd_pct.min())
    return max_dd_dollars, max_dd_pct


def compute_metrics(equity: pd.Series, trades: pd.DataFrame,
                    initial_capital: float = 100_000.0,
                    sessions_per_year: int = 252) -> PerformanceMetrics:
    if equity.empty or trades.empty:
        return PerformanceMetrics(
            total_pnl=0.0, n_trades=0, n_wins=0, n_losses=0, win_rate=0.0,
            avg_win=0.0, avg_loss=0.0, profit_factor=0.0,
            max_drawdown_dollars=0.0, max_drawdown_pct=0.0,
            sharpe_annualized=0.0, sortino_annualized=0.0,
            avg_trade_pnl=0.0, median_trade_pnl=0.0,
            largest_win=0.0, largest_loss=0.0, expectancy=0.0,
        )

    pnl = trades["pnl"].values
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]

    total_pnl = float(pnl.sum())
    win_rate = len(wins) / len(pnl) if len(pnl) > 0 else 0.0
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    profit_factor = float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else float("inf")

    dd_dollars, dd_pct = _max_drawdown(equity)

    # Daily returns from equity for Sharpe / Sortino
    daily_eq = equity.resample("1D").last().dropna()
    daily_ret = daily_eq.pct_change().dropna()
    if len(daily_ret) > 1 and daily_ret.std() > 0:
        sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(sessions_per_year))
        downside = daily_ret[daily_ret < 0]
        sortino = (
            float(daily_ret.mean() / downside.std() * np.sqrt(sessions_per_year))
            if len(downside) > 1 and downside.std() > 0 else 0.0
        )
    else:
        sharpe, sortino = 0.0, 0.0

    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    return PerformanceMetrics(
        total_pnl=total_pnl,
        n_trades=len(pnl),
        n_wins=int(len(wins)),
        n_losses=int(len(losses)),
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        profit_factor=profit_factor,
        max_drawdown_dollars=dd_dollars,
        max_drawdown_pct=dd_pct,
        sharpe_annualized=sharpe,
        sortino_annualized=sortino,
        avg_trade_pnl=float(pnl.mean()),
        median_trade_pnl=float(np.median(pnl)),
        largest_win=float(pnl.max()),
        largest_loss=float(pnl.min()),
        expectancy=float(expectancy),
    )


def format_metrics_table(m: PerformanceMetrics) -> str:
    lines = [
        f"{'Total PnL:':<28} ${m.total_pnl:,.2f}",
        f"{'# Trades:':<28} {m.n_trades}",
        f"{'Win rate:':<28} {m.win_rate:.1%}",
        f"{'Avg win / Avg loss:':<28} ${m.avg_win:,.2f} / ${m.avg_loss:,.2f}",
        f"{'Profit factor:':<28} {m.profit_factor:.2f}",
        f"{'Expectancy / trade:':<28} ${m.expectancy:,.2f}",
        f"{'Largest win / loss:':<28} ${m.largest_win:,.2f} / ${m.largest_loss:,.2f}",
        f"{'Max drawdown:':<28} ${m.max_drawdown_dollars:,.2f} ({m.max_drawdown_pct:.1%})",
        f"{'Sharpe (annualized):':<28} {m.sharpe_annualized:.2f}",
        f"{'Sortino (annualized):':<28} {m.sortino_annualized:.2f}",
    ]
    return "\n".join(lines)
