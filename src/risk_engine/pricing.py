"""Black-Scholes option prices and Greeks (vectorised with numpy).

Inputs (scalars or numpy arrays; they broadcast together):
  S      spot price of the underlying
  K      strike price
  T      time to expiry in years (trading days / 252)
  r      continuously compounded risk-free rate (0.04 = 4%)
  q      continuous dividend yield (0 in this project)
  sigma  annualised volatility (0.20 = 20%), floored at 1e-6
  kind   "call" or "put" (string, or array of strings)

Formulas, with N() the standard normal CDF and n() its density:
  d1 = [ ln(S/K) + (r - q + sigma^2 / 2) T ] / (sigma sqrt(T))
  d2 = d1 - sigma sqrt(T)

  call = S e^{-qT} N(d1) - K e^{-rT} N(d2)
  put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

  delta  call = e^{-qT} N(d1)            put = e^{-qT} (N(d1) - 1)
  gamma  = e^{-qT} n(d1) / (S sigma sqrt(T))                      (same for both)
  vega   = S e^{-qT} n(d1) sqrt(T) / 100   per 1 vol point         (same for both)
  theta  call = [ -S e^{-qT} n(d1) sigma / (2 sqrt(T))
                  - r K e^{-rT} N(d2) + q S e^{-qT} N(d1) ] / 252  per trading day
         put  = [ -S e^{-qT} n(d1) sigma / (2 sqrt(T))
                  + r K e^{-rT} N(-d2) - q S e^{-qT} N(-d1) ] / 252
  rho    call = K T e^{-rT} N(d2) / 100   put = -K T e^{-rT} N(-d2) / 100   per 1% rate

At or after expiry (T <= 0) the option is worth its intrinsic value
max(S-K, 0) for a call or max(K-S, 0) for a put; gamma, vega, theta and rho
are zero and delta is 1 / -1 if in the money, else 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

SIGMA_FLOOR = 1e-6


@dataclass
class Greeks:
    delta: NDArray[np.float64]  # change in price per $1 move in spot
    gamma: NDArray[np.float64]  # change in delta per $1 move in spot
    vega: NDArray[np.float64]   # change in price per 1 vol point (0.01)
    theta: NDArray[np.float64]  # change in price per trading day passing
    rho: NDArray[np.float64]    # change in price per 1% (0.01) move in rates


def _prepare(S, K, T, r, q, sigma, kind):
    """Broadcast inputs and compute the shared terms."""
    S, K, T, r, q, sigma = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (S, K, T, r, q, sigma))
    )
    is_call = np.broadcast_to(np.asarray(kind) == "call", S.shape)
    bad = ~np.isin(np.asarray(kind), ["call", "put"])
    if np.any(bad):
        raise ValueError(f"kind must be 'call' or 'put', got {np.asarray(kind)[bad]}")
    sigma = np.maximum(sigma, SIGMA_FLOOR)
    live = T > 0
    Ts = np.where(live, T, 1.0)  # safe T to avoid dividing by zero; masked out later
    sqT = np.sqrt(Ts)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * Ts) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    return S, K, Ts, r, q, sigma, is_call, live, sqT, d1, d2


def bs_price(
    S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, q: ArrayLike,
    sigma: ArrayLike, kind: ArrayLike,
) -> NDArray[np.float64]:
    """Black-Scholes price per share (multiply by 100 for one contract)."""
    S, K, T, r, q, sigma, is_call, live, sqT, d1, d2 = _prepare(S, K, T, r, q, sigma, kind)
    dfq, dfr = np.exp(-q * T), np.exp(-r * T)
    call = S * dfq * norm.cdf(d1) - K * dfr * norm.cdf(d2)
    put = K * dfr * norm.cdf(-d2) - S * dfq * norm.cdf(-d1)
    intrinsic = np.where(is_call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    return np.where(live, np.where(is_call, call, put), intrinsic)


def bs_greeks(
    S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, q: ArrayLike,
    sigma: ArrayLike, kind: ArrayLike, day_count: int = 252,
) -> Greeks:
    """Black-Scholes Greeks per share. See module docstring for formulas and units."""
    S, K, T, r, q, sigma, is_call, live, sqT, d1, d2 = _prepare(S, K, T, r, q, sigma, kind)
    dfq, dfr = np.exp(-q * T), np.exp(-r * T)
    pdf1 = norm.pdf(d1)

    delta = np.where(is_call, dfq * norm.cdf(d1), dfq * (norm.cdf(d1) - 1.0))
    gamma = dfq * pdf1 / (S * sigma * sqT)
    vega = S * dfq * pdf1 * sqT / 100.0
    decay = -S * dfq * pdf1 * sigma / (2.0 * sqT)
    theta_call = decay - r * K * dfr * norm.cdf(d2) + q * S * dfq * norm.cdf(d1)
    theta_put = decay + r * K * dfr * norm.cdf(-d2) - q * S * dfq * norm.cdf(-d1)
    theta = np.where(is_call, theta_call, theta_put) / day_count
    rho = np.where(is_call, K * T * dfr * norm.cdf(d2), -K * T * dfr * norm.cdf(-d2)) / 100.0

    # Expired options: delta is +-1 if in the money, all other Greeks zero.
    expired_delta = np.where(is_call, (S > K).astype(float), -(S < K).astype(float))
    zero = np.zeros_like(S)
    return Greeks(
        delta=np.where(live, delta, expired_delta),
        gamma=np.where(live, gamma, zero),
        vega=np.where(live, vega, zero),
        theta=np.where(live, theta, zero),
        rho=np.where(live, rho, zero),
    )


if __name__ == "__main__":
    # Textbook example: S=100, K=100, T=1y, r=4%, q=0, vol=20%
    args = (100.0, 100.0, 1.0, 0.04, 0.0, 0.20)
    for k in ("call", "put"):
        g = bs_greeks(*args, k)
        print(
            f"{k:4s} price={float(bs_price(*args, k)):.4f} delta={float(g.delta):.4f} "
            f"gamma={float(g.gamma):.5f} vega={float(g.vega):.4f} theta/day={float(g.theta):.5f}"
        )
