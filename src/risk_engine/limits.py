"""Risk limits: calibration, current utilisation and breach history.

A limit is a cap a risk manager sets on a measure (e.g. "VaR must stay below
$X"). Utilisation = current measure / limit. Status:
    OK       utilisation < 80%
    warning  80% <= utilisation <= 100%
    breach   utilisation > 100%

Calibration rule (transparent and mechanical, see config.yaml):
    limit = 1.25 x median of the measure over the backtest period
unless config.yaml limits.overrides gives a manual value.

Limited measures (all positive dollar amounts):
    abs_dollar_delta_<U>  |dollar delta| on underlying U
    abs_vega_<U>          |vega per vol point| on underlying U
    hist_var_99           portfolio 1-day 99% historical VaR
    worst_stress_loss     largest loss over the 35-cell spot x vol grid
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from risk_engine.book import book_greeks, build_book
from risk_engine.config import load_config, results_dir, update_metrics
from risk_engine.data import MarketData
from risk_engine.stress import worst_stress_loss
from risk_engine.var import compute_var


def measure_history(bt: pd.DataFrame, md: MarketData, cfg: dict[str, Any]) -> pd.DataFrame:
    """Each limited measure for the book held at every backtest forecast close."""
    tickers = list(md.prices.columns)
    hist = pd.DataFrame(index=pd.DatetimeIndex(bt["forecast_date"], name="date"))
    for u in tickers:
        hist[f"abs_dollar_delta_{u}"] = bt[f"dollar_delta_{u}"].abs().to_numpy()
        hist[f"abs_vega_{u}"] = bt[f"vega_{u}"].abs().to_numpy()
    hist["hist_var_99"] = bt["hist_var"].to_numpy()

    # Worst stress loss needs the book itself: rebuild it from its strike date.
    books: dict[pd.Timestamp, Any] = {}
    losses = []
    for fdate, struck, age in zip(bt["forecast_date"], bt["book_struck"], bt["book_age"]):
        struck = pd.Timestamp(struck)
        if struck not in books:
            books[struck] = build_book(md.prices.loc[struck], struck, cfg)
        fdate = pd.Timestamp(fdate)
        losses.append(worst_stress_loss(books[struck], md.prices.loc[fdate],
                                        md.vols.loc[fdate], age, cfg))
    hist["worst_stress_loss"] = losses
    return hist


def current_measures(md: MarketData, cfg: dict[str, Any]) -> pd.Series:
    """The same measures for today's book (struck at the latest close)."""
    date = md.prices.index[-1]
    spots, vols = md.prices.loc[date], md.vols.loc[date]
    book = build_book(spots, date, cfg)
    g = book_greeks(book, spots, vols, 0, cfg)
    cur: dict[str, float] = {}
    for u in md.prices.columns:
        cur[f"abs_dollar_delta_{u}"] = abs(float(g.loc[u, "dollar_delta"]))
        cur[f"abs_vega_{u}"] = abs(float(g.loc[u, "vega_per_vol_pt"]))
    cur["hist_var_99"] = compute_var(book, md, date, 0, cfg).hist_var
    cur["worst_stress_loss"] = worst_stress_loss(book, spots, vols, 0, cfg)
    return pd.Series(cur)


def status(utilisation: float, warning_level: float) -> str:
    if utilisation > 1.0:
        return "breach"
    if utilisation >= warning_level:
        return "warning"
    return "OK"


def limit_table(hist: pd.DataFrame, current: pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    """Calibrated limit, current utilisation, status and breach days per measure."""
    lc = cfg["limits"]
    overrides = lc.get("overrides") or {}
    rows = []
    for name in hist.columns:
        median = float(hist[name].median())
        limit = float(overrides.get(name, lc["calibration_multiple"] * median))
        util = float(current[name]) / limit
        exceeded = hist[name] > limit
        rows.append({
            "limit_name": name,
            "median_backtest": median,
            "limit": limit,
            "source": "override" if name in overrides else "1.25 x median",
            "current": float(current[name]),
            "utilisation": util,
            "status": status(util, lc["warning_level"]),
            "breach_days": int(exceeded.sum()),
            "breach_day_share": float(exceeded.mean()),
        })
    return pd.DataFrame(rows).set_index("limit_name")


def run(cfg: dict[str, Any] | None = None, md: Any = None, bt: pd.DataFrame | None = None
        ) -> pd.DataFrame:
    """Calibrate limits on the backtest history and report today's utilisation."""
    from risk_engine.data import load_market_data

    cfg = cfg or load_config()
    md = md if md is not None else load_market_data(cfg)
    tables = results_dir(cfg) / "tables"
    if bt is None:
        bt = pd.read_csv(tables / "backtest_daily.csv", index_col=0,
                         parse_dates=["date", "forecast_date", "book_struck"])

    hist = measure_history(bt, md, cfg)
    hist.round(2).to_csv(tables / "limit_measures_daily.csv")
    table = limit_table(hist, current_measures(md, cfg), cfg)
    table.round(4).to_csv(tables / "limits.csv")

    update_metrics(cfg, "limits", {
        "as_of": str(md.prices.index[-1].date()),
        "rule": f"limit = {cfg['limits']['calibration_multiple']} x median over backtest "
                f"({hist.index.min().date()} to {hist.index.max().date()})",
        "n_limits": int(len(table)),
        "n_current_breaches": int((table["status"] == "breach").sum()),
        "n_current_warnings": int((table["status"] == "warning").sum()),
        "current_breaches": [k for k in table.index if table.loc[k, "status"] == "breach"],
        "breach_days": {k: int(v) for k, v in table["breach_days"].items()},
        "table": {
            k: {
                "limit": round(r.limit, 2),
                "current": round(r.current, 2),
                "utilisation": round(r.utilisation, 4),
                "status": r.status,
                "breach_days": int(r.breach_days),
            }
            for k, r in table.iterrows()
        },
    })

    print(f"Limits (rule: 1.25 x backtest median), utilisation as of {md.prices.index[-1].date()}\n")
    show = table[["limit", "current", "utilisation", "status", "breach_days"]].copy()
    show["limit"] = show["limit"].map("${:,.0f}".format)
    show["current"] = show["current"].map("${:,.0f}".format)
    show["utilisation"] = show["utilisation"].map("{:.0%}".format)
    print(show.to_string())
    print(f"\n{len(bt)} backtest days; current breaches: "
          f"{int((table['status'] == 'breach').sum())}, warnings: "
          f"{int((table['status'] == 'warning').sum())}")
    return table


if __name__ == "__main__":
    run()
