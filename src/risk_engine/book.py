"""The option book: build it, value it, and aggregate its Greeks in dollars.

The book holds the same five positions on each underlying (see config.yaml),
struck relative to spot on the rebalance date with a 63 trading day tenor.

Dollar Greeks (per position, then summed by underlying and in total):
  dollar delta      = delta x S x contracts x multiplier
                      ($ P&L for a 1% spot move is dollar delta x 0.01)
  dollar gamma 1%   = gamma x S^2 x 0.01 x contracts x multiplier
                      (change in dollar delta for a 1% spot move)
  vega per vol pt   = vega x contracts x multiplier   ($ P&L for +1 vol point)
  theta per day     = theta x contracts x multiplier  ($ P&L from one trading day passing)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from risk_engine.config import load_config, results_dir, update_metrics
from risk_engine.pricing import bs_greeks, bs_price


@dataclass(frozen=True)
class Position:
    underlying: str     # ticker, e.g. "SPY"
    kind: str           # "call" or "put"
    strike: float       # strike price K
    expiry_days: int    # trading days to expiry when the book was built
    contracts: int      # number of contracts; negative = short (sold)
    struck_on: pd.Timestamp | None = None  # rebalance date the position was built


Book = list[Position]


def build_book(
    spots: Mapping[str, float], date: pd.Timestamp | None = None,
    cfg: dict[str, Any] | None = None,
) -> Book:
    """Strike the five template positions on every underlying in `spots`."""
    cfg = cfg or load_config()
    bcfg = cfg["book"]
    return [
        Position(
            underlying=u,
            kind=p["kind"],
            strike=float(p["moneyness"]) * float(spots[u]),
            expiry_days=int(bcfg["tenor_days"]),
            contracts=int(p["contracts"]),
            struck_on=date,
        )
        for u in cfg["data"]["tickers"]
        if u in spots
        for p in bcfg["positions"]
    ]


def _per_position(x, und: list[str]) -> NDArray[np.float64]:
    """Pick each position's underlying column -> shape (n_scenarios, n_positions)."""
    if isinstance(x, pd.DataFrame):
        return x[und].to_numpy(dtype=float)
    return pd.Series(x)[und].to_numpy(dtype=float)[None, :]  # Series or dict: one state


def _inputs(book: Book, spots, vols, days_elapsed, cfg):
    """Turn book + market state into broadcastable arrays.

    spots / vols: a Series (one market state) or a DataFrame whose rows are
    scenarios, with one column per underlying. Returns arrays of shape
    (n_scenarios, n_positions).
    """
    und = [p.underlying for p in book]
    S, V = _per_position(spots, und), _per_position(vols, und)
    dc = cfg["market"]["day_count"]
    K = np.array([p.strike for p in book])
    T = (np.array([p.expiry_days for p in book]) - np.asarray(days_elapsed)) / dc
    n = np.array([p.contracts for p in book], dtype=float) * cfg["market"]["contract_multiplier"]
    kinds = np.array([p.kind for p in book])
    return S, K, T, V, n, kinds


def position_values(
    book: Book, spots, vols, days_elapsed: float = 0, cfg: dict[str, Any] | None = None,
) -> NDArray[np.float64]:
    """Dollar value of each position, shape (n_scenarios, n_positions)."""
    cfg = cfg or load_config()
    S, K, T, V, n, kinds = _inputs(book, spots, vols, days_elapsed, cfg)
    m = cfg["market"]
    return bs_price(S, K, T, m["risk_free_rate"], m["dividend_yield"], V, kinds) * n


def value_book(
    book: Book, spots, vols, days_elapsed: float = 0, cfg: dict[str, Any] | None = None,
) -> NDArray[np.float64] | float:
    """Total dollar value of the book: a float for one market state, else one value per scenario row."""
    v = position_values(book, spots, vols, days_elapsed, cfg).sum(axis=1)
    return v if isinstance(spots, pd.DataFrame) else float(v[0])


def position_greeks(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float = 0,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Dollar Greeks for each position (one market state)."""
    cfg = cfg or load_config()
    S, K, T, V, n, kinds = _inputs(book, spots, vols, days_elapsed, cfg)
    S, K, T, V = S[0], K, T, V[0]
    m = cfg["market"]
    g = bs_greeks(S, K, T, m["risk_free_rate"], m["dividend_yield"], V, kinds,
                  day_count=m["day_count"])
    return pd.DataFrame(
        {
            "underlying": [p.underlying for p in book],
            "kind": kinds,
            "strike": K,
            "contracts": [p.contracts for p in book],
            "value": bs_price(S, K, T, m["risk_free_rate"], m["dividend_yield"], V, kinds) * n,
            "dollar_delta": g.delta * S * n,
            "dollar_gamma_1pct": g.gamma * S**2 * 0.01 * n,
            "vega_per_vol_pt": g.vega * n,
            "theta_per_day": g.theta * n,
        }
    )


def book_greeks(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float = 0,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Dollar Greeks summed by underlying, plus a Total row."""
    pg = position_greeks(book, spots, vols, days_elapsed, cfg)
    cols = ["value", "dollar_delta", "dollar_gamma_1pct", "vega_per_vol_pt", "theta_per_day"]
    by = pg.groupby("underlying", sort=False)[cols].sum()
    by.loc["Total"] = by.sum()
    return by


def run(cfg: dict[str, Any] | None = None, md: Any = None) -> Any:
    """Compute and save this module's outputs for the latest data; print a summary."""
    from risk_engine.data import load_market_data

    cfg = cfg or load_config()
    md = md if md is not None else load_market_data(cfg)
    date = md.prices.index[-1]
    spots, vols = md.prices.iloc[-1], md.vols.iloc[-1]
    book = build_book(spots, date, cfg)

    pd.set_option("display.width", 140)
    print(f"Book as of {date.date()}: {len(book)} positions\n")
    print(position_greeks(book, spots, vols, cfg=cfg).round(0).to_string(index=False))

    g = book_greeks(book, spots, vols, cfg=cfg)
    out = results_dir(cfg) / "tables"
    out.mkdir(exist_ok=True)
    g.round(2).to_csv(out / "greeks_by_underlying.csv", index_label="underlying")
    print("\nDollar Greeks by underlying:")
    print(g.round(0).to_string())

    tot = g.loc["Total"]
    short_gamma, short_vega = bool(tot.dollar_gamma_1pct < 0), bool(tot.vega_per_vol_pt < 0)
    update_metrics(
        cfg,
        "book",
        {
            "as_of": str(date.date()),
            "n_positions": len(book),
            "underlyings": list(cfg["data"]["tickers"]),
            "net_value": round(float(tot.value), 2),
            "net_dollar_delta": round(float(tot.dollar_delta), 2),
            "net_dollar_gamma_1pct": round(float(tot.dollar_gamma_1pct), 2),
            "net_vega_per_vol_pt": round(float(tot.vega_per_vol_pt), 2),
            "net_theta_per_day": round(float(tot.theta_per_day), 2),
            "short_gamma": short_gamma,
            "short_vega": short_vega,
        },
    )
    print(f"\nNet short gamma: {short_gamma}   Net short vega: {short_vega}")
    return g


if __name__ == "__main__":
    run()
