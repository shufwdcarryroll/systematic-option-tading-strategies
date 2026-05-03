"""Data loading helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_spy_intraday(path: Path | None = None) -> pd.DataFrame:
    """Load SPY 1-minute intraday bars. Returns DataFrame indexed by timestamp."""
    p = path or DATA_DIR / "spy_intraday.parquet"
    df = pd.read_parquet(p)
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def load_options_chain(path: Path | None = None) -> pd.DataFrame:
    """Load 0DTE options chain snapshots. Each row is one (timestamp, strike, type)."""
    p = path or DATA_DIR / "options_chain.parquet"
    df = pd.read_parquet(p)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["timestamp", "strike", "option_type"]).reset_index(drop=True)


def get_chain_at(chain: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    """Return the options-chain snapshot at-or-just-before timestamp `ts`."""
    available = chain["timestamp"].unique()
    available = available[available <= ts]
    if len(available) == 0:
        raise ValueError(f"No chain data at or before {ts}")
    last_ts = available.max()
    return chain[chain["timestamp"] == last_ts].copy()


def get_spot_at(spy: pd.DataFrame, ts: pd.Timestamp) -> float:
    """Return SPY mid price at-or-just-before `ts`."""
    sub = spy.loc[:ts]
    if sub.empty:
        raise ValueError(f"No SPY data at or before {ts}")
    return float(sub.iloc[-1]["close"])
