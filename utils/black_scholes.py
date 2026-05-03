"""
Black-Scholes pricing and Greeks for European options.

For 0DTE we use a continuous-time model with time-to-expiry expressed in
fraction-of-a-year. Time decay accelerates non-linearly as T -> 0, which is
the entire point of 0DTE strategies.

Notes:
    - We treat SPY as a continuous-dividend asset; the dividend yield `q`
      defaults to ~1.3% which approximates SPY's trailing yield.
    - For very small T (< 30 seconds to expiry) we floor T to avoid blowups.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]

# Floor on time-to-expiry to keep numerics sane near the close.
_MIN_T = 1.0 / (365.0 * 24.0 * 60.0 * 60.0)  # 1 second in years


@dataclass(frozen=True)
class BSInputs:
    """Container for Black-Scholes inputs. All in consistent units."""

    S: float       # spot
    K: float       # strike
    T: float       # time to expiry in years
    r: float       # risk-free rate (cont. comp.)
    sigma: float   # volatility (annualized)
    q: float = 0.013  # dividend yield


def _d1_d2(inp: BSInputs) -> tuple[float, float]:
    T = max(inp.T, _MIN_T)
    sigma = max(inp.sigma, 1e-6)
    d1 = (math.log(inp.S / inp.K) + (inp.r - inp.q + 0.5 * sigma * sigma) * T) / (
        sigma * math.sqrt(T)
    )
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


def price(inp: BSInputs, option_type: OptionType) -> float:
    """Black-Scholes price for a European call or put on a dividend-paying asset."""
    if inp.T <= 0:
        # At expiry, payoff is intrinsic.
        if option_type == "call":
            return max(inp.S - inp.K, 0.0)
        return max(inp.K - inp.S, 0.0)

    d1, d2 = _d1_d2(inp)
    disc_q = math.exp(-inp.q * inp.T)
    disc_r = math.exp(-inp.r * inp.T)

    if option_type == "call":
        return inp.S * disc_q * norm.cdf(d1) - inp.K * disc_r * norm.cdf(d2)
    return inp.K * disc_r * norm.cdf(-d2) - inp.S * disc_q * norm.cdf(-d1)


def delta(inp: BSInputs, option_type: OptionType) -> float:
    if inp.T <= 0:
        if option_type == "call":
            return 1.0 if inp.S > inp.K else 0.0
        return -1.0 if inp.S < inp.K else 0.0
    d1, _ = _d1_d2(inp)
    disc_q = math.exp(-inp.q * inp.T)
    if option_type == "call":
        return disc_q * norm.cdf(d1)
    return disc_q * (norm.cdf(d1) - 1.0)


def gamma(inp: BSInputs) -> float:
    if inp.T <= 0:
        return 0.0
    d1, _ = _d1_d2(inp)
    sigma = max(inp.sigma, 1e-6)
    disc_q = math.exp(-inp.q * inp.T)
    return disc_q * norm.pdf(d1) / (inp.S * sigma * math.sqrt(max(inp.T, _MIN_T)))


def vega(inp: BSInputs) -> float:
    """Vega per 1.00 change in vol (i.e., per 100 vol points). Divide by 100 for per-vol-point."""
    if inp.T <= 0:
        return 0.0
    d1, _ = _d1_d2(inp)
    disc_q = math.exp(-inp.q * inp.T)
    return inp.S * disc_q * norm.pdf(d1) * math.sqrt(max(inp.T, _MIN_T))


def theta(inp: BSInputs, option_type: OptionType) -> float:
    """Theta per year. Divide by 365 for daily theta, by 252 for trading-day theta."""
    if inp.T <= 0:
        return 0.0
    d1, d2 = _d1_d2(inp)
    sigma = max(inp.sigma, 1e-6)
    T = max(inp.T, _MIN_T)
    disc_q = math.exp(-inp.q * inp.T)
    disc_r = math.exp(-inp.r * inp.T)

    term1 = -(inp.S * disc_q * norm.pdf(d1) * sigma) / (2.0 * math.sqrt(T))
    if option_type == "call":
        term2 = -inp.r * inp.K * disc_r * norm.cdf(d2)
        term3 = inp.q * inp.S * disc_q * norm.cdf(d1)
        return term1 + term2 + term3
    term2 = inp.r * inp.K * disc_r * norm.cdf(-d2)
    term3 = -inp.q * inp.S * disc_q * norm.cdf(-d1)
    return term1 + term2 + term3


def implied_vol(
    target_price: float,
    inp: BSInputs,
    option_type: OptionType,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> float:
    """Newton-Raphson IV solver with bisection fallback.

    Robust enough for 0DTE deep OTM where vega is small. Returns NaN if no solution.
    """
    if target_price <= 0 or inp.T <= 0:
        return float("nan")

    # Initial guess via Brenner-Subrahmanyam approximation.
    sigma = math.sqrt(2.0 * math.pi / max(inp.T, _MIN_T)) * target_price / inp.S
    sigma = max(min(sigma, 5.0), 0.01)

    for _ in range(max_iter):
        trial = BSInputs(inp.S, inp.K, inp.T, inp.r, sigma, inp.q)
        diff = price(trial, option_type) - target_price
        v = vega(trial)
        if v < 1e-10:
            break
        new_sigma = sigma - diff / v
        if new_sigma <= 0:
            new_sigma = sigma / 2.0
        if abs(new_sigma - sigma) < tol:
            return new_sigma
        sigma = new_sigma

    # Bisection fallback.
    lo, hi = 1e-4, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        trial = BSInputs(inp.S, inp.K, inp.T, inp.r, mid, inp.q)
        if price(trial, option_type) > target_price:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            return mid
    return float("nan")


def price_vectorized(
    S: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, sigma: np.ndarray,
    q: float, option_type: np.ndarray,
) -> np.ndarray:
    """Vectorized BS for option-chain generation. option_type is array of {'call','put'}."""
    T = np.maximum(T, _MIN_T)
    sigma = np.maximum(sigma, 1e-6)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)
    call_p = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    put_p = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    is_call = option_type == "call"
    return np.where(is_call, call_p, put_p)
