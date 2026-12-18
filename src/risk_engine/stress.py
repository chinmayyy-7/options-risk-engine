"""Stress tests: instantaneous spot and vol shocks, fully revalued.

Every underlying is shocked together and no time passes:
    S' = S * (1 + spot shock)
    sigma' = max(sigma + vol shift, 5%)          (vol shift in vol points, 0.05 = 5 pts)
    P&L = V(S', sigma') - V(S, sigma)
Grid: 7 spot shocks (-20% .. +20%) x 5 vol shifts (-10 .. +10 pts) = 35 cells.

Taylor (Greeks) approximation of the same P&L, per underlying, summed:
    P&L ~ $delta * s + 0.5 * ($gamma_1pct / 0.01) * s^2 + vega_pt * (100 * dsigma)
where s is the spot shock as a fraction and dsigma the vol change actually
applied (after the floor). The gap between this and full revaluation shows
how far the Greeks can be trusted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from risk_engine.book import Book, book_greeks, value_book
from risk_engine.config import load_config


def _grid(cfg: dict[str, Any]) -> pd.DataFrame:
    """All (spot shock, vol shift) pairs, spot-major order."""
    sc = cfg["stress"]
    return pd.DataFrame(
        [(s, v) for s in sc["spot_shocks"] for v in sc["vol_shifts"]],
        columns=["spot_shock", "vol_shift"],
    )


def shocked_pnl(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float,
    shocks: pd.DataFrame, cfg: dict[str, Any],
) -> np.ndarray:
    """Full-revaluation P&L for each row of `shocks` (columns spot_shock, vol_shift)."""
    floor = cfg["stress"]["stressed_vol_floor"]
    cols = list(spots.index)
    s = shocks["spot_shock"].to_numpy()[:, None]
    v = shocks["vol_shift"].to_numpy()[:, None]
    S1 = pd.DataFrame(spots[cols].to_numpy() * (1 + s), columns=cols)
    V1 = pd.DataFrame(np.maximum(vols[cols].to_numpy() + v, floor), columns=cols)
    v0 = value_book(book, spots, vols, days_elapsed, cfg)
    return np.asarray(value_book(book, S1, V1, days_elapsed, cfg)) - v0


def stress_grid(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float = 0,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Long table: one row per cell, P&L for the total book and each underlying,
    plus the Taylor approximation of the total."""
    cfg = cfg or load_config()
    floor = cfg["stress"]["stressed_vol_floor"]
    g = _grid(cfg)
    out = g.copy()
    out["total"] = shocked_pnl(book, spots, vols, days_elapsed, g, cfg)

    greeks = book_greeks(book, spots, vols, days_elapsed, cfg)
    taylor = np.zeros(len(g))
    for u in spots.index:
        sub = [p for p in book if p.underlying == u]
        out[u] = shocked_pnl(sub, spots, vols, days_elapsed, g, cfg)
        gu = greeks.loc[u]
        s = g["spot_shock"].to_numpy()
        dsig = np.maximum(vols[u] + g["vol_shift"].to_numpy(), floor) - vols[u]
        taylor += (gu.dollar_delta * s
                   + 0.5 * (gu.dollar_gamma_1pct / 0.01) * s**2
                   + gu.vega_per_vol_pt * 100 * dsig)
    out["taylor"] = taylor
    out["taylor_error"] = out["taylor"] - out["total"]
    return out


def worst_stress_loss(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float,
    cfg: dict[str, Any],
) -> float:
    """Largest loss over the 35 grid cells (positive number), total book only."""
    return float(-shocked_pnl(book, spots, vols, days_elapsed, _grid(cfg), cfg).min())


def named_scenarios(
    book: Book, spots: pd.Series, vols: pd.Series, days_elapsed: float = 0,
    cfg: dict[str, Any] | None = None,
) -> pd.Series:
    """P&L of the named scenarios in config.yaml (Crash, Squeeze, Vol crush)."""
    cfg = cfg or load_config()
    sc = cfg["stress"]["scenarios"]
    shocks = pd.DataFrame(
        [(v["spot"], v["vol"]) for v in sc.values()], columns=["spot_shock", "vol_shift"]
    )
    return pd.Series(shocked_pnl(book, spots, vols, days_elapsed, shocks, cfg), index=list(sc))


def pivot(grid: pd.DataFrame, col: str) -> pd.DataFrame:
    """Spot shocks as rows, vol shifts as columns."""
    return grid.pivot(index="spot_shock", columns="vol_shift", values=col)


def run(cfg: dict[str, Any] | None = None, md: Any = None) -> Any:
    """Compute and save this module's outputs for the latest data; print a summary."""
    from risk_engine.book import build_book
    from risk_engine.config import results_dir, update_metrics
    from risk_engine.data import load_market_data

    cfg = cfg or load_config()
    md = md if md is not None else load_market_data(cfg)
    date = md.prices.index[-1]
    spots, vols = md.prices.loc[date], md.vols.loc[date]
    book = build_book(spots, date, cfg)

    grid = stress_grid(book, spots, vols, 0, cfg)
    tables = results_dir(cfg) / "tables"
    tables.mkdir(exist_ok=True)
    grid.round(2).to_csv(tables / "stress_grid_long.csv", index=False)
    for col in ["total", *spots.index]:
        pivot(grid, col).round(2).to_csv(tables / f"stress_grid_{col}.csv")
    pivot(grid, "taylor_error").round(2).to_csv(tables / "stress_taylor_error.csv")

    worst = grid.loc[grid["total"].idxmin()]
    worst_err = grid.loc[grid["taylor_error"].abs().idxmax()]
    named = named_scenarios(book, spots, vols, 0, cfg)
    pd.DataFrame({"pnl": named.round(2)}).to_csv(tables / "stress_named.csv",
                                                  index_label="scenario")
    abs_err = grid["taylor_error"].abs()
    update_metrics(cfg, "stress", {
        "as_of": str(date.date()),
        "n_cells": int(len(grid)),
        "worst_pnl": round(float(worst["total"]), 2),
        "worst_spot": float(worst["spot_shock"]),
        "worst_vol": float(worst["vol_shift"]),
        "named": {k: round(float(v), 2) for k, v in named.items()},
        "taylor_mean_abs_error": round(float(abs_err.mean()), 2),
        "taylor_max_abs_error": round(float(abs_err.max()), 2),
        "taylor_max_error_spot": float(worst_err["spot_shock"]),
        "taylor_max_error_vol": float(worst_err["vol_shift"]),
    })

    pd.set_option("display.width", 140)
    fmt = lambda df: (df / 1000).round(1).rename(  # noqa: E731
        index=lambda s: f"{s:+.0%}", columns=lambda v: f"{v * 100:+.0f} vol")
    print(f"Stress P&L, total book as of {date.date()}  ($ thousands)\n")
    print(fmt(pivot(grid, "total")).to_string())
    print(f"\nWorst cell: spot {worst['spot_shock']:+.0%}, vol {worst['vol_shift'] * 100:+.0f} pts"
          f" -> P&L ${worst['total']:,.0f}")
    print("\nNamed scenarios:")
    for k, v in named.items():
        print(f"  {k:10s} ${v:>12,.0f}")
    print("\nTaylor (delta-gamma-vega) minus full revaluation ($ thousands):\n")
    print(fmt(pivot(grid, "taylor_error")).to_string())
    print(f"\nMean |error| ${abs_err.mean():,.0f}   Max |error| ${abs_err.max():,.0f} "
          f"at spot {worst_err['spot_shock']:+.0%}, vol {worst_err['vol_shift'] * 100:+.0f} pts")
    return grid


if __name__ == "__main__":
    run()
