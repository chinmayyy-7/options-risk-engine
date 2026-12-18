"""Tests for Black-Scholes pricing and Greeks."""

import itertools

import numpy as np
import pytest

from risk_engine.pricing import bs_greeks, bs_price

R, Q = 0.04, 0.0

# Grid of spot, strike, expiry (years) and vol, flattened into arrays.
GRID = np.array(
    list(
        itertools.product(
            [50.0, 100.0, 150.0],        # S
            [60.0, 100.0, 140.0],        # K
            [5 / 252, 0.25, 1.0, 2.0],   # T
            [0.10, 0.30, 0.80],          # sigma
        )
    )
)
S, K, T, SIG = GRID.T


def test_put_call_parity():
    """C - P = S e^{-qT} - K e^{-rT} for every grid point."""
    c = bs_price(S, K, T, R, Q, SIG, "call")
    p = bs_price(S, K, T, R, Q, SIG, "put")
    rhs = S * np.exp(-Q * T) - K * np.exp(-R * T)
    assert np.max(np.abs(c - p - rhs)) < 1e-8


def test_greek_signs_and_bounds():
    gc = bs_greeks(S, K, T, R, Q, SIG, "call")
    gp = bs_greeks(S, K, T, R, Q, SIG, "put")
    assert np.all((gc.delta >= 0) & (gc.delta <= 1))
    assert np.all((gp.delta >= -1) & (gp.delta <= 0))
    for g in (gc, gp):
        assert np.all(g.gamma >= 0) and np.all(g.vega >= 0)
    # Strictly positive where the option is not absurdly far from the strike.
    near = np.abs(np.log(S / K)) < 0.5
    assert np.all(gc.gamma[near] > 0) and np.all(gc.vega[near] > 0)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_finite_difference_greeks(kind):
    """Analytic Greeks match bump-and-reprice (central differences)."""
    g = bs_greeks(S, K, T, R, Q, SIG, kind)
    price = lambda s=S, t=T, v=SIG: bs_price(s, K, t, R, Q, v, kind)

    # Central-difference error shrinks with step^2 (checked: 10x smaller step
    # -> 100x smaller error), so steps are small. Gamma, a second difference,
    # uses a slightly larger step to keep floating-point round-off negligible.
    hd = 1e-5 * S
    fd_delta = (price(s=S + hd) - price(s=S - hd)) / (2 * hd)
    h = 1e-4 * S
    fd_gamma = (price(s=S + h) - 2 * price() + price(s=S - h)) / h**2
    dv = 1e-5
    fd_vega = (price(v=SIG + dv) - price(v=SIG - dv)) / (2 * dv) / 100   # per vol point
    dt = 1e-5
    fd_theta = (price(t=T - dt) - price(t=T + dt)) / (2 * dt) / 252      # per trading day

    np.testing.assert_allclose(g.delta, fd_delta, atol=1e-6)
    np.testing.assert_allclose(g.gamma, fd_gamma, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(g.vega, fd_vega, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g.theta, fd_theta, rtol=1e-4, atol=1e-7)


def test_expiry_returns_intrinsic():
    s = np.array([80.0, 100.0, 120.0])
    for T0 in (0.0, -0.01):
        assert np.allclose(bs_price(s, 100.0, T0, R, Q, 0.2, "call"), [0, 0, 20])
        assert np.allclose(bs_price(s, 100.0, T0, R, Q, 0.2, "put"), [20, 0, 0])
        g = bs_greeks(s, 100.0, T0, R, Q, 0.2, "call")
        assert np.all(g.gamma == 0) and np.all(g.vega == 0) and np.all(g.theta == 0)
        assert np.allclose(g.delta, [0, 0, 1])


def test_deep_itm_call_delta_near_one():
    g = bs_greeks(200.0, 100.0, 0.25, R, Q, 0.2, "call")
    assert float(g.delta) > 0.999


def test_sigma_floor_no_nan():
    """Zero vol must not produce NaNs (sigma is floored at 1e-6)."""
    p = bs_price(100.0, 90.0, 0.5, R, Q, 0.0, "call")
    assert np.isfinite(p) and float(p) == pytest.approx(100 - 90 * np.exp(-R * 0.5))


def test_known_value():
    """Textbook check: S=K=100, T=1, r=4%, vol=20% call ~= 9.925."""
    assert float(bs_price(100, 100, 1.0, 0.04, 0.0, 0.2, "call")) == pytest.approx(9.9251, abs=1e-3)


def test_bad_kind_raises():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1, R, Q, 0.2, "straddle")
