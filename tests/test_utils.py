"""Tests for Black-Scholes pricing and Greeks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from utils import black_scholes as bs
from utils import greeks


# ---------------- Black-Scholes core --------------------------------------

class TestBlackScholes:
    def test_atm_call_put_parity(self):
        """C - P = S*exp(-qT) - K*exp(-rT) for European options."""
        inp = bs.BSInputs(S=510, K=510, T=0.25, r=0.04, sigma=0.2, q=0.013)
        c = bs.price(inp, "call")
        p = bs.price(inp, "put")
        lhs = c - p
        rhs = inp.S * math.exp(-inp.q * inp.T) - inp.K * math.exp(-inp.r * inp.T)
        assert abs(lhs - rhs) < 1e-6

    def test_zero_time_returns_intrinsic(self):
        # Call ITM
        inp = bs.BSInputs(S=510, K=505, T=0.0, r=0.04, sigma=0.2)
        assert bs.price(inp, "call") == pytest.approx(5.0)
        # Call OTM
        inp = bs.BSInputs(S=510, K=515, T=0.0, r=0.04, sigma=0.2)
        assert bs.price(inp, "call") == pytest.approx(0.0)
        # Put ITM
        inp = bs.BSInputs(S=510, K=515, T=0.0, r=0.04, sigma=0.2)
        assert bs.price(inp, "put") == pytest.approx(5.0)
        # Put OTM
        inp = bs.BSInputs(S=510, K=505, T=0.0, r=0.04, sigma=0.2)
        assert bs.price(inp, "put") == pytest.approx(0.0)

    def test_call_delta_bounds(self):
        inp = bs.BSInputs(S=510, K=510, T=0.25, r=0.04, sigma=0.2)
        d = bs.delta(inp, "call")
        assert 0 < d < 1
        # Deep ITM call delta -> 1
        deep = bs.BSInputs(S=600, K=510, T=0.25, r=0.04, sigma=0.2)
        assert bs.delta(deep, "call") > 0.95
        # Deep OTM call delta -> 0
        otm = bs.BSInputs(S=400, K=510, T=0.25, r=0.04, sigma=0.2)
        assert bs.delta(otm, "call") < 0.05

    def test_put_delta_bounds(self):
        inp = bs.BSInputs(S=510, K=510, T=0.25, r=0.04, sigma=0.2)
        d = bs.delta(inp, "put")
        assert -1 < d < 0

    def test_gamma_peaks_at_atm(self):
        atm = bs.gamma(bs.BSInputs(S=510, K=510, T=0.05, r=0.04, sigma=0.2))
        otm = bs.gamma(bs.BSInputs(S=510, K=520, T=0.05, r=0.04, sigma=0.2))
        itm = bs.gamma(bs.BSInputs(S=510, K=500, T=0.05, r=0.04, sigma=0.2))
        assert atm > otm
        assert atm > itm

    def test_theta_negative_for_long_options(self):
        # Long calls and puts should have negative theta (lose value with time)
        inp = bs.BSInputs(S=510, K=510, T=0.05, r=0.04, sigma=0.2)
        assert bs.theta(inp, "call") < 0
        assert bs.theta(inp, "put") < 0

    def test_vega_positive(self):
        inp = bs.BSInputs(S=510, K=510, T=0.05, r=0.04, sigma=0.2)
        assert bs.vega(inp) > 0

    def test_implied_vol_recovers_input(self):
        """Round-trip: price under known sigma, then back-solve to recover it."""
        sigma_in = 0.18
        inp = bs.BSInputs(S=510, K=510, T=0.05, r=0.04, sigma=sigma_in)
        target = bs.price(inp, "call")
        sigma_out = bs.implied_vol(target, inp, "call")
        assert sigma_out == pytest.approx(sigma_in, abs=1e-4)

    def test_vectorized_matches_scalar(self):
        S = np.array([510.0, 510.0, 510.0])
        K = np.array([505.0, 510.0, 515.0])
        T = np.array([0.05, 0.05, 0.05])
        sigma = np.array([0.2, 0.2, 0.2])
        types = np.array(["call", "call", "call"])
        v = bs.price_vectorized(S, K, T, 0.04, sigma, 0.013, types)
        for i in range(3):
            inp = bs.BSInputs(S[i], K[i], T[i], 0.04, sigma[i], 0.013)
            scalar = bs.price(inp, "call")
            assert abs(v[i] - scalar) < 1e-8


# ---------------- Greeks wrapper ------------------------------------------

class TestGreeks:
    def test_compute_returns_full_profile(self):
        g = greeks.compute(510, 510, 0.05, 0.04, 0.2, "call")
        assert g.price > 0
        assert 0 < g.delta < 1
        assert g.gamma > 0
        assert g.theta_per_day < 0
        assert g.vega_per_volpt > 0
