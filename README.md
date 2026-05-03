# SPY 0DTE Strategy Lab

A research framework for **same-day-expiration SPY options strategies**. Generate realistic synthetic data, run event-driven backtests, and compare popular 0DTE structures side by side.

---

## Why this exists

0DTE options now drive a meaningful share of S&P volume. The bid-ask is tight, theta is huge, and the gamma profile near expiry is unlike anything else listed. But almost every public "0DTE backtest" I've seen makes one of three mistakes: it ignores the bid-ask, it uses a single closing print per day, or it pretends you can sell a 5-delta wing for $0.05 mid and nothing else happens.

This repo is a small, opinionated framework that takes those problems seriously:

- **Synthetic chain data is generated from a stochastic-vol process** with realistic skew, IV crush into close, theta acceleration, and spread widening at the wings.
- **Execution costs are modeled explicitly** — slippage as a fraction of spread, per-contract commissions, per-contract regulatory fees.
- **The engine is event-driven** over option-chain snapshots, so strategies make decisions on the same data they will trade against.
- **Five canonical strategies ship out of the box**, each parameterized by YAML so you can sweep configs without touching code.

If you're researching 0DTE or writing about it, this is a fast way to test ideas with internally consistent data before paying the real-world tuition.

---

## What is 0DTE?

A 0-day-to-expiration (0DTE) option is one expiring at the close of the same trading day. SPY now lists these every weekday (post-2022 expansion). Distinguishing features:

- **Theta is enormous.** A single hour of decay near the close can crush 30-50% of an ATM option's value.
- **Gamma dominates delta.** A 1 ATR move in the last hour can move an OTM option from worthless to in-the-money.
- **Liquidity is concentrated** in strikes near spot, with wider spreads and thinner depth at the wings.
- **No carry, no rolls.** Every position is born and dies on the same session — clean P&L, but no opportunity to "wait it out."

The combination makes 0DTE attractive for premium sellers (theta harvest) and dangerous for premium buyers without a strong directional view.

### Risks (read this twice)

- **Tail risk on short premium.** Iron condors and short straddles can lose multiples of the credit received in a single session if SPX moves sharply.
- **Pin risk and assignment** on cash-settled vs. physically-settled equivalents — SPY is physically settled, so a short option that closes ITM by even $0.01 will be assigned.
- **Synthetic data is synthetic.** Backtests on this repo are sanity checks, not predictions. Real fills, real microstructure, and tail events will differ.
- **0DTE can amplify behavioral mistakes.** Wins are fast; losses are faster.

This project is a research tool. Nothing here is investment advice.

---

## Project layout

```
spy-0dte-strategy-lab/
├── config/                      # YAML configs per strategy
│   ├── iron_condor.yaml
│   ├── credit_spread.yaml
│   ├── straddle.yaml
│   ├── gamma_scalping.yaml
│   └── orb_overlay.yaml
├── data/                        # Synthetic data + generator
│   ├── generate_mock_data.py
│   ├── spy_intraday.parquet
│   ├── options_chain.parquet
│   └── *_sample.csv
├── strategies/                  # Strategy implementations
│   ├── base.py
│   ├── iron_condor.py
│   ├── credit_spread.py
│   ├── straddle.py
│   ├── gamma_scalping.py
│   └── orb_overlay.py
├── engine/                      # Backtester core
│   ├── backtester.py
│   ├── portfolio.py
│   ├── execution.py
│   ├── positions.py
│   └── metrics.py
├── utils/
│   ├── black_scholes.py
│   ├── greeks.py
│   ├── data_loader.py
│   └── visualization.py
├── notebooks/
│   └── exploratory_analysis.ipynb
├── tests/
│   ├── test_utils.py
│   ├── test_engine.py
│   └── test_strategies.py
├── run_backtest.py              # CLI entry point
├── streamlit_app.py             # Interactive dashboard
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Setup

Requires Python 3.10+.

```bash
git clone <your-fork-url> spy-0dte-strategy-lab
cd spy-0dte-strategy-lab
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A small synthetic dataset (5 trading sessions) ships with the repo. To regenerate with different parameters:

```bash
python data/generate_mock_data.py --sessions 20 --seed 7 --start-date 2026-04-06
```

---

## Quick start

### 1. Run a backtest from the CLI

```bash
python run_backtest.py --strategy iron_condor \
                       --config config/iron_condor.yaml \
                       --output-dir results/ic_run \
                       --plots -v
```

You'll see something like:

```
============================================================
 Strategy: iron_condor
 Config:   config/iron_condor.yaml
============================================================
Total PnL:                   $-297.80
# Trades:                    5
Win rate:                    40.0%
Avg win / Avg loss:          $15.14 / $-109.36
Profit factor:               0.09
Expectancy / trade:          $-59.56
Max drawdown:                $-370.63 (-0.4%)
Sharpe (annualized):         -10.55
============================================================
```

Outputs written to `results/ic_run/`:
- `trades.csv` — every closed trade with leg-level summary
- `equity_curve.csv` — minute-by-minute equity
- `metrics.json` — summary metrics
- `equity_curve.png`, `trade_pnl.png`, `pnl_distribution.png`, `intraday_profile.png`

### 2. Use the Streamlit dashboard

```bash
streamlit run streamlit_app.py
```

Pick a strategy, tweak parameters in the sidebar, and watch the equity curve, trade log, and distributions update.

### 3. Or work in Python directly

```python
from engine.backtester import Backtester, BacktestConfig
from engine.metrics import compute_metrics, format_metrics_table
from strategies import build_strategy
from utils import data_loader

spy   = data_loader.load_spy_intraday("data/spy_intraday.parquet").reset_index()
chain = data_loader.load_options_chain("data/options_chain.parquet")

strat = build_strategy("iron_condor", {
    "short_delta": 0.15,
    "wing_width": 5.0,
    "min_credit": 0.20,
    "profit_target_pct": 0.50,
    "stop_loss_multiple": 2.0,
})

pf = Backtester(spy, chain, strat, BacktestConfig()).run()
print(format_metrics_table(compute_metrics(pf.equity_series, pf.trades_df)))
```

---

## Strategies included

| Strategy | Premium | Greeks | Best when |
|---|---|---|---|
| **Short Iron Condor** | Net credit | -gamma, +theta | Range-bound, IV elevated |
| **Put Credit Spread** | Net credit | -gamma, +theta | Bullish or flat with high IV |
| **Call Credit Spread** | Net credit | -gamma, +theta | Bearish or flat with high IV |
| **Long Straddle** | Net debit | +gamma, -theta | Big move expected, IV cheap |
| **Short Straddle** | Net credit | -gamma, +theta | Quiet day, IV rich (TAIL RISK) |
| **Gamma Scalping** | Net debit | +gamma, -theta | Realized > implied vol |
| **ORB + Options Overlay** | Net debit | +gamma, -theta | Trending sessions after the open |

Each strategy is a subclass of `BaseStrategy` and implements:
- `generate_signals(ts, chain, spot, portfolio) -> list[EntrySignal]`
- `should_exit(position, ts, chain, spot) -> ExitDecision` (default profit-target / stop-loss / time-exit)

Adding a new strategy is ~50 lines.

---

## How the simulation works

```
For each session in the dataset:
    For each option-chain snapshot (default every 5 minutes):
        1. Mark all open positions to mid for equity tracking.
        2. Update each open position's max-favorable / max-adverse excursion.
        3. Strategy.should_exit() — close positions hitting profit target,
           stop loss, or time-exit threshold.
        4. Strategy.generate_signals() — open new positions if the
           entry window is active and risk gates are satisfied.
    At session close: any remaining 0DTE positions cash-settle to intrinsic.
```

### Mock-data realism

The synthetic data is **internally consistent**: option prices come from Black-Scholes against the simulated spot path and IV surface, so Greeks are correct, put-call parity holds, and IV recovered from price round-trips. What's modeled:

- **Spot path**: GBM with stochastic variance (Heston-lite, mean-reverting CIR-like vol) and Bernoulli "news jumps".
- **IV term**: starts elevated above realized vol, crushes into close — by default ending below realized to capture the "premium decay" effect.
- **Skew**: linear in log-moneyness; slope makes OTM puts richer than OTM calls.
- **Spreads**: widen at high IV and at the wings; tighten with more time to expiry.
- **Greeks**: closed-form BS, all quantities consistent with the price/IV used.

What's *not* modeled (intentionally — extensions welcome):
- Order-book depth and price impact for size
- Cross-asset correlation (e.g., VIX level interaction with regime)
- Discrete known catalysts (FOMC, CPI, earnings)
- Weekend / overnight gap distributions calibrated to history

---

## Example outputs

A 5-session smoke test with default configs produced:

| Strategy | PnL | # Trades | Win rate | Sharpe |
|---|---:|---:|---:|---:|
| Iron Condor | -$298 | 5 | 40% | -10.5 |
| Put Credit Spread | -$24 | 5 | 80% | -1.5 |
| Long Straddle | +$414 | 5 | 80% | +12.3 |
| Gamma Scalping | +$299 | 5 | 60% | +8.1 |
| ORB Overlay | +$14 | 5 | 40% | +0.5 |

**These numbers are noise.** Five sessions of synthetic data is not a result. Run with `--sessions 100` and a few seeds before drawing conclusions — and remember the simulation has no edge baked in.

---

## Testing

```bash
pytest tests/ -v
```

30 tests covering:
- Black-Scholes round-trips (parity, intrinsic at expiry, IV solver)
- Greeks (gamma peaks ATM, theta sign, vega positivity)
- Execution layer (slippage direction, commission scaling)
- Portfolio cash accounting and trade closing
- Each strategy runs end-to-end

---

## Extending

### Add a new strategy

1. Create `strategies/my_strategy.py` subclassing `BaseStrategy`.
2. Add it to `REGISTRY` in `strategies/__init__.py`.
3. Drop a `config/my_strategy.yaml` matching your dataclass fields.
4. Add tests in `tests/test_strategies.py`.

### Use real data

Replace `data/spy_intraday.parquet` and `data/options_chain.parquet` with files matching the same schemas:

**`spy_intraday.parquet`**: `timestamp, open, high, low, close, volume, realized_vol`

**`options_chain.parquet`**: `timestamp, expiry, underlying, strike, option_type, T_years, underlying_price, iv, bid, ask, mid, delta, gamma, theta_per_day, vega_per_volpt`

Vendors that ship 0DTE data in roughly this shape: ORATS, CBOE DataShop, Polygon, Tradier.

---

## Roadmap

- [ ] Real share-leg trading for gamma scalping (currently synthetic hedge PnL)
- [ ] Multi-leg ratio spreads, broken-wing butterflies, calendars (where 0DTE meets weeklies)
- [ ] VIX regime filter as an entry gate
- [ ] Walk-forward parameter optimization
- [ ] Live paper-trading harness (Tradier / IBKR)
- [ ] Plotly-based interactive plots in Streamlit

PRs welcome.

---

## License

MIT.
