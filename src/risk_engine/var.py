"""1-day Value-at-Risk (VaR) and Expected Shortfall (ES) for the option book.

VaR(99%)  = the loss that is exceeded on only 1% of days.
ES(97.5%) = the average loss on the worst 2.5% of days (how bad the tail is).
Both are reported as positive dollar amounts.

Historical simulation, full revaluation
---------------------------------------
Take the last 250 days of joint moves (spot log return r, log vol change dv)
for every underlying. Apply each historical day to today's market:
    S' = S * exp(r),   sigma' = max(sigma * exp(dv), vol floor)
advance time by one trading day, reprice the whole book with Black-Scholes and
take P&L = V(S', sigma', t+1) - V(S, sigma, t). This gives 250 P&L outcomes.
    VaR = -(1% quantile of P&L)
    ES  = -(mean of P&L at or below the 2.5% quantile)

Parametric delta-normal
-----------------------
Approximate the book by its dollar deltas d (one per underlying), so
P&L ~ d . r with r ~ Normal(0, Sigma), Sigma the covariance of daily log
returns over the same 250 days:
    sigma_P = sqrt(d' Sigma d)
    VaR = z_0.99 * sigma_P = 2.326 sigma_P              (zero mean)
    ES  = sigma_P * n(z_0.975) / (1 - 0.975)
IT IGNORES GAMMA AND VEGA: it treats the book as straight-line in spot and
blind to volatility. For a short-gamma, short-vega book this misses the
curvature losses on big moves and the losses from vol spikes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

from risk_engine.book import Book, book_greeks, value_book
from risk_engine.config import load_config
from risk_engine.data import MarketData


@dataclass
class VarResult:
    hist_var: float           # historical-simulation VaR at var.confidence
    hist_es: float            # historical ES at var.es_confidence
    hist_es_at_var_level: float  # historical ES at the VaR confidence (always >= hist_var)
    param_var: float          # delta-normal VaR at var.confidence
    param_es: float           # delta-normal ES at var.es_confidence
    ratio_param_to_hist: float  # param_var / hist_var
    pnl: NDArray[np.float64]  # the historical-simulation P&L vector


def var_from_pnl(pnl: NDArray[np.float64], confidence: float) -> float:
    """VaR = minus the (1 - confidence) quantile of P&L (linear interpolation)."""
    return float(-np.quantile(pnl, 1.0 - confidence))


def es_from_pnl(pnl: NDArray[np.float64], confidence: float) -> float:
    """ES = minus the mean P&L on days at or below the (1 - confidence) quantile."""
    q = np.quantile(pnl, 1.0 - confidence)
    return float(-pnl[pnl <= q].mean())


def window(md: MarketData, date: pd.Timestamp, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The n days of returns and vol changes ending at `date` (inclusive). No later data."""
    r = md.returns.loc[:date].iloc[-n:]
    dv = md.vol_changes.loc[:date].iloc[-n:]
    if len(r) < n:
        raise ValueError(f"only {len(r)} days of history up to {date}, need {n}")
    return r, dv


def historical_pnl(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float,
    returns: pd.DataFrame, vol_changes: pd.DataFrame, cfg: dict[str, Any],
) -> NDArray[np.float64]:
    """Full-revaluation P&L of the book under each historical day's (r, dv)."""
    floor = cfg["volatility"]["vol_floor"]
    cols = list(spots.index)
    S1 = spots[cols].to_numpy() * np.exp(returns[cols].to_numpy())
    V1 = np.maximum(vols[cols].to_numpy() * np.exp(vol_changes[cols].to_numpy()), floor)
    scen_s = pd.DataFrame(S1, columns=cols)
    scen_v = pd.DataFrame(V1, columns=cols)
    v0 = value_book(book, spots, vols, days_elapsed, cfg)
    v1 = value_book(book, scen_s, scen_v, days_elapsed + 1, cfg)
    return np.asarray(v1) - v0


def parametric_sigma(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float,
    returns: pd.DataFrame, cfg: dict[str, Any],
) -> float:
    """sigma_P = sqrt(d' Sigma d) with d the dollar deltas per underlying."""
    g = book_greeks(book, spots, vols, days_elapsed, cfg).drop(index="Total")
    cols = list(returns.columns)
    d = g["dollar_delta"].reindex(cols).fillna(0.0).to_numpy()
    cov = np.cov(returns[cols].to_numpy(), rowvar=False)
    return float(np.sqrt(d @ cov @ d))


def compute_var(
    book: Book, md: MarketData, date: pd.Timestamp, days_elapsed: float = 0,
    cfg: dict[str, Any] | None = None,
) -> VarResult:
    """Both VaRs for `book` held at the close of `date`, using data up to `date` only."""
    cfg = cfg or load_config()
    vc = cfg["var"]
    spots, vols = md.prices.loc[date], md.vols.loc[date]
    r, dv = window(md, date, vc["window"])

    pnl = historical_pnl(book, spots, vols, days_elapsed, r, dv, cfg)
    h_var = var_from_pnl(pnl, vc["confidence"])

    sig = parametric_sigma(book, spots, vols, days_elapsed, r, cfg)
    z = norm.ppf(vc["confidence"])
    z_es = norm.ppf(vc["es_confidence"])
    p_var = z * sig
    p_es = sig * norm.pdf(z_es) / (1.0 - vc["es_confidence"])

    return VarResult(
        hist_var=h_var,
        hist_es=es_from_pnl(pnl, vc["es_confidence"]),
        hist_es_at_var_level=es_from_pnl(pnl, vc["confidence"]),
        param_var=p_var,
        param_es=p_es,
        ratio_param_to_hist=p_var / h_var if h_var > 0 else float("nan"),
        pnl=pnl,
    )


def run(cfg: dict[str, Any] | None = None, md: Any = None) -> Any:
    """Compute and save this module's outputs for the latest data; print a summary."""
    from risk_engine.book import build_book
    from risk_engine.config import results_dir, update_metrics
    from risk_engine.data import load_market_data

    cfg = cfg or load_config()
    md = md if md is not None else load_market_data(cfg)
    date = md.prices.index[-1]
    book = build_book(md.prices.loc[date], date, cfg)
    res = compute_var(book, md, date, 0, cfg)

    print(f"1-day VaR for the book held at the close of {date.date()} "
          f"({cfg['var']['window']}-day window)\n")
    print(f"  Historical VaR 99%      ${res.hist_var:>12,.0f}")
    print(f"  Historical ES 97.5%     ${res.hist_es:>12,.0f}")
    print(f"  Parametric VaR 99%      ${res.param_var:>12,.0f}")
    print(f"  Parametric ES 97.5%     ${res.param_es:>12,.0f}")
    print(f"  Ratio parametric/hist   {res.ratio_param_to_hist:>13.3f}")
    worst = np.argsort(res.pnl)[:5]
    r, _ = window(md, date, cfg["var"]["window"])
    print("\n  Five worst historical scenarios (date of the replayed move):")
    for i in worst:
        print(f"    {r.index[i].date()}  P&L ${res.pnl[i]:>12,.0f}")

    tables = results_dir(cfg) / "tables"
    tables.mkdir(exist_ok=True)
    pd.DataFrame({"scenario_date": r.index, "pnl": res.pnl}).to_csv(
        tables / "var_today_hist_pnl.csv", index=False
    )
    update_metrics(cfg, "var_today", {
        "as_of": str(date.date()),
        "hist_var_99": round(res.hist_var, 2),
        "hist_es_975": round(res.hist_es, 2),
        "param_var_99": round(res.param_var, 2),
        "param_es_975": round(res.param_es, 2),
        "ratio_param_to_hist": round(res.ratio_param_to_hist, 4),
    })
    return res


if __name__ == "__main__":
    run()
