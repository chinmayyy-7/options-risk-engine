# options-risk-engine

A Python risk engine for an equity options book: it prices a 15-position
options book on SPY, AAPL and NVDA, measures its sensitivities (Greeks),
estimates 1-day 99% Value-at-Risk two ways, backtests those forecasts with
formal statistical tests, runs spot and volatility stress scenarios, and
produces a limit-utilisation report.

The book is a short straddle with long wings (sold at-the-money calls and puts,
bought out-of-the-money protection), so it is net short gamma and short vega by
design. That is what makes a simple delta-based VaR and a full-revaluation VaR
disagree, which is the main result.

## How to run

```bash
uv sync
uv run pytest -q                       # unit tests
uv run python -m risk_engine.run_all   # regenerate everything in results/
```

`run_all` runs the tests (stopping if any fail), then each module in order,
and writes:

| Output | Contents |
|---|---|
| `results/metrics.json` | every reported number |
| `results/cv_numbers.md` | CV bullets and their source keys, generated from metrics.json |
| `results/limit_report.html` | self-contained risk and limit report |
| `results/tables/` | Greeks, daily backtest, stress grids, limits |
| `results/figures/` | backtest, VaR comparison, stress heatmap, Greeks |

Each module can also be run on its own, e.g. `uv run python -m risk_engine.backtest`.
Prices are cached in `data/prices.parquet`; delete it to download fresh data.

## Method

| Module | What it does |
|---|---|
| `data.py` | Downloads 5 years of adjusted closes, aligns dates, computes log returns, 30-day realised vol (floored at 10%) and daily log vol changes. Fails loudly on NaNs or fewer than 1,000 rows. |
| `pricing.py` | Vectorised Black-Scholes prices and Greeks (delta, gamma, vega per vol point, theta per trading day, rho). |
| `book.py` | Strikes five positions per underlying from moneyness (63-day tenor, re-struck every 21 days) and aggregates dollar Greeks. |
| `var.py` | Historical simulation with full revaluation over 250 joint (spot, vol) moves, and parametric delta-normal VaR; ES at 97.5%. |
| `backtest.py` | Walk-forward backtest with no look-ahead; Kupiec, Christoffersen and conditional coverage tests; Basel traffic light. |
| `stress.py` | 7 x 5 spot/vol grid, named scenarios, and the error of a delta-gamma-vega Taylor approximation. |
| `limits.py` | Limits at 1.25 x backtest median; utilisation, status and breach days. |
| `report.py`, `writeup.py` | HTML report, figures, this README's results and `cv_numbers.md`. |

Key terms: **VaR 99%** is the 1-day loss exceeded on only 1% of days; **ES 97.5%**
is the average loss on the worst 2.5% of days; a **breach** is a day whose loss
exceeds the VaR forecast; **delta, gamma, vega, theta** are the option value's
sensitivity to price, to price twice (curvature), to volatility and to time.

## Results

<!-- RESULTS:START -->
*Generated from `results/metrics.json` by `risk_engine.writeup`. Book as of 2026-12-17;
data 2022-02-03 to 2026-12-17 (1223 trading days); 52 tests passed.*

**Today's book**

| Measure | Value |
|---|---|
| Positions | 15 on SPY, AAPL, NVDA |
| Net dollar delta | -$334,684 |
| Net dollar gamma per 1% move | -$57,787 |
| Net vega per vol point | -$4,020 |
| Net theta per day | $1,155 |
| Historical VaR 99% / ES 97.5% | $30,177 / $33,709 |
| Parametric VaR 99% / ES 97.5% | $9,549 / $9,596 |
| Worst stress cell | -$175,123 (spot +20%, vol +10 pts) |
| Named scenarios | Crash -$43,525, Squeeze -$75,586, Vol crush $42,304 |
| Taylor (Greek) error vs full revaluation | mean $9,994, max $47,592 |
| Limits in breach / warning | 3 / 4 of 8 |

**Backtest, 2023-02-02 to 2026-12-17 (973 days)**

| | Historical | Parametric |
|---|---|---|
| Breaches vs expected | 11 vs 9.73 | 50 vs 9.73 |
| Kupiec p-value | 0.689 | 3.2e-20 |
| Christoffersen p-value | 0.005 | 0.046 |
| Conditional coverage p-value | 0.017 | 5.1e-20 |
| Basel zone, last 250 days | green (3) | red (15) |
| Mean VaR 99% | $15,471 | $9,531 |

**Finding.** For this short-gamma, short-vega book, parametric delta-normal VaR understated risk relative to historical simulation: it averaged 0.59x historical VaR (lower on 97% of days) and was breached 50 times against 9.7 expected (Kupiec p = 3.2e-20, Basel red), while historical VaR had 11 breaches (Kupiec p = 0.689, Basel green) but failed the Christoffersen independence test (p = 0.005) because its breaches clustered.

![Backtest P&L against VaR](results/figures/backtest_pnl_vs_var.png)
![Historical vs parametric VaR](results/figures/var_comparison.png)
![Stress heatmap](results/figures/stress_heatmap.png)
![Dollar Greeks by underlying](results/figures/greeks_by_underlying.png)
<!-- RESULTS:END -->

## Assumptions and limitations

- **Data:** five years of daily adjusted closes from yfinance, cached to
  `data/prices.parquet`. Only dates where all three tickers trade are kept.
  Adjusted prices fold dividends and splits into the price history.
- **Realised vol as a proxy for implied vol:** volatility is the 30-day trailing
  realised volatility (standard deviation of daily log returns x sqrt(252)),
  floored at 10%. No historical option chains are used, so option values are
  model values driven by realised vol, not market-calibrated prices.
- **Vol changes from floored vol:** daily log vol changes are computed on the
  floored series, so they are zero on days where the floor binds.
- **Zero dividends:** dividend yield is 0 for all underlyings.
- **Constant risk-free rate:** 4.0% per year throughout.
- **Black-Scholes model:** European exercise, log-normal prices, constant vol
  and rate over each option's life. Listed single-stock options (AAPL, NVDA)
  are American; early exercise is ignored.
- **No skew or term structure:** one volatility per underlying is used for
  every strike and expiry.
- **Single fixed book structure, no hedging:** the same five positions per
  underlying are re-struck every 21 trading days. The book is not delta-hedged,
  so it carries a directional (net short) delta as well as short gamma and vega.
- **No transaction costs:** positions are struck, rolled and valued at model
  value with no bid-ask spread, commissions or slippage.
- **Historical VaR window:** 250 days, equally weighted. The 1% quantile of 250
  outcomes is interpolated between the 2nd and 3rd worst days, so the estimate
  is driven by very few observations.
- **Scenario vols:** historical log vol changes are applied to today's vol and
  floored at 10%. Vol moves are realised-vol moves, not implied-vol moves.
- **Parametric VaR:** delta-normal with zero mean. It ignores gamma, vega and
  fat tails by construction, which is the point of comparing it with
  historical simulation.
- **Backtest P&L is model P&L:** realised daily P&L is the change in the book's
  Black-Scholes value (realised-vol inputs), not traded option prices.
- **Few breaches, low test power:** with about 10 expected breaches, the
  Kupiec and Christoffersen tests can only detect large miscalibration, and a
  single pair of consecutive breaches can drive the independence result.
- **Stress tests:** instantaneous, parallel shocks. All three underlyings move
  by the same percentage and the same vol shift at once (perfect correlation),
  with no time decay and stressed vol floored at 5%.
- **Taylor approximation:** delta-gamma-vega only, per underlying. It ignores
  cross terms (vanna: delta's sensitivity to vol) and higher-order terms, which
  is why its error grows for large combined spot and vol shocks.
- **Limits are calibrated in-sample:** each limit is 1.25 x the median of its
  measure over the same backtest period it is then checked against, so the
  breach-day counts describe history rather than test the limits. Because the
  book holds a fixed number of contracts, its dollar exposures grow as prices
  rise, so a full-period median is a low bar for recent, higher-priced years.
  The rule is a transparent starting point, not a recommended limit.
