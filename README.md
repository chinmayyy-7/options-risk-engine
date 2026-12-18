# options-risk-engine

A Python risk engine for a 15-position equity options book on SPY, AAPL and NVDA:
Black-Scholes pricing and Greeks, 1-day 99% VaR (historical and parametric),
VaR backtests, stress tests and a limit report.

*Work in progress. Results tables are generated from `results/metrics.json`.*

## How to run

```bash
uv sync
uv run python -m risk_engine.data   # download/cache prices, print data window
uv run pytest -q
```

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
