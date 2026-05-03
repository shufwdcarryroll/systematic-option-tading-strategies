"""
Greeks calculator. Thin wrapper over `black_scholes` providing a single
entrypoint that returns the full Greek profile for a contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import black_scholes as bs

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class GreekProfile:
    price: float
    delta: float
    gamma: float
    theta_per_day: float    # convention: per calendar day
    vega_per_volpt: float   # convention: per 1 vol point (e.g., 1% in IV)
    iv: float


def compute(
    S: float,
    K: float,
    T_years: float,
    r: float,
    sigma: float,
    option_type: OptionType,
    q: float = 0.013,
) -> GreekProfile:
    inp = bs.BSInputs(S=S, K=K, T=T_years, r=r, sigma=sigma, q=q)
    return GreekProfile(
        price=bs.price(inp, option_type),
        delta=bs.delta(inp, option_type),
        gamma=bs.gamma(inp),
        theta_per_day=bs.theta(inp, option_type) / 365.0,
        vega_per_volpt=bs.vega(inp) / 100.0,
        iv=sigma,
    )
