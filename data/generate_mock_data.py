"""
Generate realistic synthetic SPY intraday + 0DTE option-chain data.

Design goals:
    - GBM with stochastic vol (Heston-lite) for spot
    - Optional Poisson "news jumps" during the day
    - Term-structure of IV: 0DTE IV starts elevated, crushes into close
    - Vol skew: puts trade richer than calls (typical SPX/SPY)
    - Theta decay accelerating as T -> 0 (handled naturally by BS pricer)
    - Bid/ask spreads that widen during high-vol periods and at the wings

The data this produces is *plausible*, not historically accurate. The point
is to provide structured, internally-consistent inputs for backtests, not
to replicate any specific session.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from utils import black_scholes as bs


@dataclass
class GenConfig:
    n_sessions: int = 5
    start_date: str = "2026-04-27"  # Monday
    spot_open: float = 510.0
    annual_drift: float = 0.07
    base_vol: float = 0.16          # baseline annualized realized vol
    vol_of_vol: float = 1.5
    vol_mean_reversion: float = 5.0
    iv_premium_open: float = 0.04   # IV above realized at open
    iv_premium_close: float = -0.02 # IV crushes below realized into close
    skew_slope: float = 0.30        # OTM puts trade at higher IV
    jump_lambda_per_day: float = 0.4  # avg # jumps per session
    jump_size_pct: float = 0.0035    # std of jump as % of spot
    strikes_around_atm: int = 25     # +/- N strikes
    strike_step: float = 1.0         # SPY strikes are $1
    snapshot_freq_minutes: int = 5
    risk_free: float = 0.045
    div_yield: float = 0.013
    seed: int = 42

    @property
    def session_minutes(self) -> int:
        return 390  # 09:30 to 16:00


def _session_timestamps(date: pd.Timestamp) -> pd.DatetimeIndex:
    open_ts = date.replace(hour=9, minute=30, second=0, microsecond=0)
    close_ts = date.replace(hour=16, minute=0, second=0, microsecond=0)
    return pd.date_range(open_ts, close_ts, freq="1min")


def _simulate_spot_path(cfg: GenConfig, ts: pd.DatetimeIndex,
                       rng: np.random.Generator,
                       open_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Heston-style sim with jumps. Returns (price_path, instantaneous_vol_path)."""
    n = len(ts)
    dt = 1.0 / (252.0 * cfg.session_minutes)  # one minute in years (trading)

    v = np.empty(n)
    s = np.empty(n)
    v[0] = cfg.base_vol ** 2  # variance
    s[0] = open_px

    # Correlated shocks (typical equity index: rho ~ -0.7)
    rho = -0.7
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1 - rho * rho) * rng.standard_normal(n)

    # Jumps as Bernoulli per minute
    jump_p_per_min = cfg.jump_lambda_per_day / cfg.session_minutes
    jumps = rng.binomial(1, jump_p_per_min, n)
    jump_sizes = rng.normal(0, cfg.jump_size_pct, n) * jumps

    for i in range(1, n):
        # Variance follows mean-reverting CIR-like process, floored at zero
        v_prev = max(v[i - 1], 1e-8)
        dv = (cfg.vol_mean_reversion * (cfg.base_vol ** 2 - v_prev) * dt
              + cfg.vol_of_vol * np.sqrt(v_prev) * np.sqrt(dt) * z2[i])
        v[i] = max(v_prev + dv, 1e-8)
        # Spot
        sigma_step = np.sqrt(v_prev)
        ds = s[i - 1] * (cfg.annual_drift * dt
                         + sigma_step * np.sqrt(dt) * z1[i]
                         + jump_sizes[i])
        s[i] = max(s[i - 1] + ds, 1.0)

    return s, np.sqrt(v)


def _iv_for_strike(K: float, S: float, atm_iv: float,
                   cfg: GenConfig) -> float:
    """Linear-in-log-moneyness skew. Negative slope -> puts richer."""
    log_m = np.log(K / S)
    return max(atm_iv - cfg.skew_slope * log_m, 0.03)


def _t_premium(progress: float, cfg: GenConfig) -> float:
    """IV premium over realized as a function of session progress in [0,1]."""
    return cfg.iv_premium_open + (cfg.iv_premium_close - cfg.iv_premium_open) * progress


def _spread_pct(iv: float, T_years: float) -> float:
    """Bid-ask spread as % of mid: wider at high IV, near-expiry, and OTM."""
    base = 0.02
    iv_term = 0.15 * iv
    time_term = 0.10 * np.exp(-T_years * 365.0 * 6.5)  # tightens with more time
    return base + iv_term + time_term


def _generate_session_chain(
    spot_path: np.ndarray, vol_path: np.ndarray,
    ts: pd.DatetimeIndex, cfg: GenConfig, rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate option-chain snapshots for one session."""
    snaps_idx = list(range(0, len(ts), cfg.snapshot_freq_minutes))
    if snaps_idx[-1] != len(ts) - 1:
        snaps_idx.append(len(ts) - 1)

    # Expiry is end-of-session (EOD market close); 0DTE.
    expiry = ts[-1]

    rows = []
    for i in snaps_idx:
        cur_ts = ts[i]
        cur_spot = spot_path[i]
        cur_realized_vol = vol_path[i]
        progress = i / max(len(ts) - 1, 1)
        atm_iv = max(cur_realized_vol + _t_premium(progress, cfg), 0.04)

        # Time to expiry in years (continuous)
        sec_to_exp = max((expiry - cur_ts).total_seconds(), 1.0)
        T = sec_to_exp / (365.0 * 24.0 * 3600.0)

        atm_strike = round(cur_spot)
        strikes = np.arange(
            atm_strike - cfg.strikes_around_atm,
            atm_strike + cfg.strikes_around_atm + 1,
            cfg.strike_step,
        )

        for K in strikes:
            iv = _iv_for_strike(K, cur_spot, atm_iv, cfg)
            for opt_type in ("call", "put"):
                inp = bs.BSInputs(S=cur_spot, K=K, T=T,
                                  r=cfg.risk_free, sigma=iv, q=cfg.div_yield)
                mid = bs.price(inp, opt_type)
                # Floor at $0.01 — exchange tick
                mid = max(mid, 0.01)
                spr = _spread_pct(iv, T)
                bid = max(mid * (1 - spr / 2), 0.01)
                ask = mid * (1 + spr / 2)
                rows.append({
                    "timestamp": cur_ts,
                    "expiry": expiry,
                    "underlying": "SPY",
                    "strike": float(K),
                    "option_type": opt_type,
                    "T_years": T,
                    "underlying_price": cur_spot,
                    "iv": iv,
                    "bid": round(bid, 2),
                    "ask": round(ask, 2),
                    "mid": round(mid, 4),
                    "delta": bs.delta(inp, opt_type),
                    "gamma": bs.gamma(inp),
                    "theta_per_day": bs.theta(inp, opt_type) / 365.0,
                    "vega_per_volpt": bs.vega(inp) / 100.0,
                })
    return pd.DataFrame(rows)


def generate(cfg: GenConfig, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    all_spot = []
    all_chains = []

    cur_open = cfg.spot_open
    date = pd.Timestamp(cfg.start_date)
    sessions_built = 0
    days_iter = 0
    while sessions_built < cfg.n_sessions and days_iter < cfg.n_sessions * 4:
        # Skip weekends.
        if date.weekday() < 5:
            ts = _session_timestamps(date)
            spot, vol = _simulate_spot_path(cfg, ts, rng, cur_open)
            df_spot = pd.DataFrame({
                "timestamp": ts,
                "open": spot,
                "high": spot * (1 + np.abs(rng.normal(0, 0.0003, len(ts)))),
                "low": spot * (1 - np.abs(rng.normal(0, 0.0003, len(ts)))),
                "close": spot,
                "volume": rng.integers(50_000, 500_000, len(ts)),
                "realized_vol": vol,
            })
            all_spot.append(df_spot)
            chain = _generate_session_chain(spot, vol, ts, cfg, rng)
            all_chains.append(chain)
            cur_open = spot[-1] * (1 + rng.normal(0, 0.001))  # overnight gap
            sessions_built += 1
        date = date + pd.Timedelta(days=1)
        days_iter += 1

    spot_df = pd.concat(all_spot, ignore_index=True)
    chain_df = pd.concat(all_chains, ignore_index=True)

    spot_df.to_parquet(out_dir / "spy_intraday.parquet", index=False)
    chain_df.to_parquet(out_dir / "options_chain.parquet", index=False)

    # Also write small CSV samples for grep-ability and PR-friendly previews.
    spot_df.head(500).to_csv(out_dir / "spy_intraday_sample.csv", index=False)
    chain_df.head(2000).to_csv(out_dir / "options_chain_sample.csv", index=False)

    print(f"Wrote {len(spot_df):,} spot bars and {len(chain_df):,} chain rows to {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate mock SPY 0DTE data.")
    p.add_argument("--sessions", type=int, default=5)
    p.add_argument("--start-date", type=str, default="2026-04-27")
    p.add_argument("--spot", type=float, default=510.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="data")
    args = p.parse_args()

    cfg = GenConfig(
        n_sessions=args.sessions,
        start_date=args.start_date,
        spot_open=args.spot,
        seed=args.seed,
    )
    generate(cfg, Path(args.out))


if __name__ == "__main__":
    main()
