"""Daily VaR backtest with Kupiec, Christoffersen and Basel traffic-light checks.

A backtest asks: if we had used this VaR model every day in the past, would
losses have exceeded the forecast about as often as promised (1% of days),
and would those exceedances ("breaches") have been spread out rather than
bunched together?

Timeline for each day t (no look-ahead):
  close t-1   hold book B; forecast VaR_t from data up to and including t-1
  close t     realised P&L_t = V(B, S_t, sigma_t, age+1) - V(B, S_{t-1}, sigma_{t-1}, age)
              breach if P&L_t < -VaR_t
              if B is 21 days old, replace it with a fresh book struck at close t

Statistical tests (p = 1 - VaR confidence = 0.01, n days, x breaches):
  Kupiec POF  LR_pof = -2 ln[ (1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x) ] ~ chi2(1)
              Does the breach RATE match 1%?
  Christoffersen independence, from day-to-day transitions n_ij (state i
  yesterday -> j today, 1 = breach):
              pi01 = n01/(n00+n01), pi11 = n11/(n10+n11), pi = (n01+n11)/(all)
              LR_ind = -2 ln[ L(pi) / L(pi01, pi11) ] ~ chi2(1)
              Is a breach more likely the day after a breach (clustering)?
  Conditional coverage  LR_cc = LR_pof + LR_ind ~ chi2(2)   both at once.
  Basel traffic light on the last 250 days: green 0-4, yellow 5-9, red 10+.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from risk_engine.book import book_greeks, build_book, value_book
from risk_engine.config import load_config
from risk_engine.data import MarketData
from risk_engine.var import compute_var

METHODS = ("historical", "parametric")


# --------------------------------------------------------------------------- #
# Statistical tests
# --------------------------------------------------------------------------- #
def kupiec_pof(n: int, x: int, p: float = 0.01) -> tuple[float, float]:
    """Kupiec proportion-of-failures test. Returns (LR, p-value).

    xlogy(a, b) = a * ln(b) with 0 * ln(0) = 0, so x = 0 and x = n are safe.
    """
    phat = x / n
    log_l0 = xlogy(n - x, 1 - p) + xlogy(x, p)          # likelihood if rate = p
    log_l1 = xlogy(n - x, 1 - phat) + xlogy(x, phat)    # likelihood at observed rate
    lr = max(-2.0 * (log_l0 - log_l1), 0.0)
    return float(lr), float(chi2.sf(lr, df=1))


def christoffersen_ind(breaches: np.ndarray) -> tuple[float, float]:
    """Christoffersen independence test on a 0/1 breach sequence. Returns (LR, p-value)."""
    b = np.asarray(breaches, dtype=int)
    prev, curr = b[:-1], b[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    log_l1 = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01)
              + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr = max(-2.0 * (log_l0 - log_l1), 0.0)
    return float(lr), float(chi2.sf(lr, df=1))


def traffic_light(breaches_last_250: int) -> str:
    """Basel zone for the number of breaches in the last 250 days."""
    if breaches_last_250 <= 4:
        return "green"
    if breaches_last_250 <= 9:
        return "yellow"
    return "red"


# --------------------------------------------------------------------------- #
# Backtest loop
# --------------------------------------------------------------------------- #
def run_backtest(md: MarketData, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Walk forward through history; one row per realised day t."""
    cfg = cfg or load_config()
    dates = md.prices.index
    start = cfg["var"]["window"] - 1          # first close with a full 250-day window
    rebalance = cfg["book"]["rebalance_days"]
    tickers = list(md.prices.columns)

    built = start
    book = build_book(md.prices.iloc[built], dates[built], cfg)
    rows = []
    for t in range(start + 1, len(dates)):
        prev, today = dates[t - 1], dates[t]
        age = (t - 1) - built                 # trading days since the book was struck

        # Forecast at close t-1: only data up to prev is used.
        f = compute_var(book, md, prev, age, cfg)
        g = book_greeks(book, md.prices.loc[prev], md.vols.loc[prev], age, cfg)

        # Realised P&L of the same book from close t-1 to close t.
        v0 = value_book(book, md.prices.loc[prev], md.vols.loc[prev], age, cfg)
        v1 = value_book(book, md.prices.loc[today], md.vols.loc[today], age + 1, cfg)
        pnl = v1 - v0

        row = {
            "date": today,
            "forecast_date": prev,
            "book_struck": dates[built],
            "book_age": age,
            "pnl": pnl,
            "hist_var": f.hist_var,
            "hist_es": f.hist_es,
            "param_var": f.param_var,
            "param_es": f.param_es,
            "hist_breach": int(pnl < -f.hist_var),
            "param_breach": int(pnl < -f.param_var),
        }
        for u in tickers:
            row[f"dollar_delta_{u}"] = g.loc[u, "dollar_delta"]
            row[f"vega_{u}"] = g.loc[u, "vega_per_vol_pt"]
        rows.append(row)

        # Rebalance at close t: the old book has earned today's P&L above.
        if t - built == rebalance:
            built = t
            book = build_book(md.prices.iloc[t], today, cfg)

    return pd.DataFrame(rows).set_index("date")


def summarize(bt: pd.DataFrame, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Breach counts and test statistics for both methods."""
    cfg = cfg or load_config()
    p = 1.0 - cfg["var"]["confidence"]
    n = len(bt)
    out: dict[str, Any] = {
        "n_obs": n,
        "start": str(bt.index.min().date()),
        "end": str(bt.index.max().date()),
    }
    for m, col in (("historical", "hist_breach"), ("parametric", "param_breach")):
        b = bt[col].to_numpy()
        x = int(b.sum())
        lr_pof, p_pof = kupiec_pof(n, x, p)
        lr_ind, p_ind = christoffersen_ind(b)
        lr_cc = lr_pof + lr_ind
        p_cc = float(chi2.sf(lr_cc, df=2))
        last = int(b[-250:].sum())
        zone = traffic_light(last)
        exp = p * n
        verdict = lambda pv: "rejects" if pv < 0.05 else "fails to reject"  # noqa: E731
        interp = (
            f"{x} breaches vs {exp:.1f} expected ({x / n:.2%} vs {p:.0%}). "
            f"Kupiec {verdict(p_pof)} correct coverage at the 5% level (p={p_pof:.3g}); "
            f"Christoffersen {verdict(p_ind)} independence of breaches (p={p_ind:.3g}); "
            f"conditional coverage {verdict(p_cc)} (p={p_cc:.3g}). "
            f"Basel zone over the last 250 days: {zone} ({last} breaches)."
        )
        out[m] = {
            "breaches": x,
            "expected": round(exp, 2),
            "breach_rate": round(x / n, 5),
            "kupiec_lr": round(lr_pof, 4),
            "kupiec_p": p_pof,
            "christoffersen_lr": round(lr_ind, 4),
            "christoffersen_p": p_ind,
            "cc_lr": round(lr_cc, 4),
            "cc_p": p_cc,
            "breaches_last_250": last,
            "traffic_light": zone,
            "interpretation": interp,
        }
    return out


def run(cfg: dict[str, Any] | None = None, md: Any = None) -> Any:
    """Compute and save this module's outputs for the latest data; print a summary."""
    from risk_engine.config import results_dir, update_metrics
    from risk_engine.data import load_market_data

    cfg = cfg or load_config()
    md = md if md is not None else load_market_data(cfg)
    bt = run_backtest(md, cfg)
    tables = results_dir(cfg) / "tables"
    tables.mkdir(exist_ok=True)
    bt.to_csv(tables / "backtest_daily.csv")

    s = summarize(bt, cfg)
    update_metrics(cfg, "backtest", s)
    ratio = bt["param_var"] / bt["hist_var"]
    var_summary = {
        "mean_ratio_param_to_hist": round(float(ratio.mean()), 4),
        "median_ratio_param_to_hist": round(float(ratio.median()), 4),
        "share_days_param_below_hist": round(float((ratio < 1).mean()), 4),
        "mean_hist_var_99": round(float(bt["hist_var"].mean()), 2),
        "mean_param_var_99": round(float(bt["param_var"].mean()), 2),
    }
    update_metrics(cfg, "var", var_summary)

    print(f"Backtest {s['start']} to {s['end']}: n = {s['n_obs']} days\n")
    for m in METHODS:
        r = s[m]
        print(f"{m.upper()}")
        print(f"  breaches {r['breaches']} vs expected {r['expected']}  (rate {r['breach_rate']:.2%})")
        print(f"  Kupiec LR {r['kupiec_lr']:.3f}  p = {r['kupiec_p']:.4g}")
        print(f"  Christoffersen ind LR {r['christoffersen_lr']:.3f}  p = {r['christoffersen_p']:.4g}")
        print(f"  Conditional coverage LR {r['cc_lr']:.3f}  p = {r['cc_p']:.4g}")
        print(f"  Basel (last 250): {r['breaches_last_250']} breaches -> {r['traffic_light']}")
        print(f"  {r['interpretation']}\n")
    print(f"Mean parametric/historical VaR ratio: {var_summary['mean_ratio_param_to_hist']:.3f} "
          f"(parametric lower on {var_summary['share_days_param_below_hist']:.0%} of days)")
    return bt


if __name__ == "__main__":
    run()
