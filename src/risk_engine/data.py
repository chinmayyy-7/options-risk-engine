"""Market data: download, cache, clean and transform daily prices.

Outputs, all indexed by date with one column per ticker:
  prices       adjusted closing prices
  returns      daily log returns            r_t = ln(S_t / S_{t-1})
  vols         30-day realised volatility   sigma_t = std(r_{t-29..t}) * sqrt(252), floored at 10%
  vol_changes  daily log change in vol      dv_t = ln(sigma_t / sigma_{t-1})

Realised volatility is how much the price actually moved recently, scaled to
a yearly number. It stands in for implied volatility (the volatility priced
into real option quotes), which we do not have historically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from risk_engine.config import ROOT, load_config, update_metrics


@dataclass
class MarketData:
    prices: pd.DataFrame
    returns: pd.DataFrame
    vols: pd.DataFrame
    vol_changes: pd.DataFrame


def _cache_path(cfg: dict[str, Any]) -> Path:
    d = ROOT / cfg["data"]["cache_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d / "prices.parquet"


def download_prices(cfg: dict[str, Any], refresh: bool = False) -> pd.DataFrame:
    """Return adjusted closes, from the parquet cache if present, else yfinance.

    Raises RuntimeError if the download fails or returns missing tickers:
    the project never falls back to synthetic data.
    """
    path = _cache_path(cfg)
    if path.exists() and not refresh:
        return pd.read_parquet(path)

    import yfinance as yf

    tickers: list[str] = cfg["data"]["tickers"]
    # end_date is the last trading day to include. yfinance's `end` is exclusive,
    # so request up to the following day; the window starts `years` before that.
    last = cfg["data"]["end_date"]
    end = (pd.Timestamp(last) + pd.Timedelta(days=1) if last
           else pd.Timestamp.today().normalize())
    start = end - pd.DateOffset(years=cfg["data"]["years"])
    try:
        raw = yf.download(
            tickers, start=start, end=end, auto_adjust=True, progress=False
        )
    except Exception as exc:  # network, rate limit, API change
        raise RuntimeError(f"yfinance download failed: {exc}") from exc
    if raw is None or raw.empty:
        raise RuntimeError("yfinance download returned no data")

    prices = raw["Close"][tickers]  # auto_adjust=True -> Close is adjusted
    empty = [t for t in tickers if prices[t].dropna().empty]
    if empty:
        raise RuntimeError(f"yfinance returned no prices for {empty}")

    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    prices.index.name = "date"
    prices.to_parquet(path)
    return prices


def build_market_data(prices: pd.DataFrame, cfg: dict[str, Any]) -> MarketData:
    """Align tickers, compute returns, realised vol and vol changes; validate."""
    vcfg, dcfg = cfg["volatility"], cfg["data"]
    ann = np.sqrt(cfg["market"]["day_count"])

    # Keep only dates where every ticker has a price (alignment).
    prices = prices.sort_index().dropna(how="any")

    returns = np.log(prices / prices.shift(1))
    vols = (returns.rolling(vcfg["window"]).std() * ann).clip(lower=vcfg["vol_floor"])
    vol_changes = np.log(vols / vols.shift(1))

    # Drop the warm-up rows (first return, first 30-day vol window, first change)
    # so all four frames share one fully populated date index.
    idx = vol_changes.dropna(how="any").index
    md = MarketData(
        prices=prices.loc[idx],
        returns=returns.loc[idx],
        vols=vols.loc[idx],
        vol_changes=vol_changes.loc[idx],
    )
    validate(md, dcfg["min_rows"])
    return md


def validate(md: MarketData, min_rows: int) -> None:
    """Fail loudly on NaNs, non-positive prices or too little history."""
    for name in ("prices", "returns", "vols", "vol_changes"):
        df: pd.DataFrame = getattr(md, name)
        assert not df.isna().any().any(), f"{name} contains NaNs"
        assert np.isfinite(df.to_numpy()).all(), f"{name} contains inf"
        assert len(df) >= min_rows, f"{name} has {len(df)} rows < {min_rows}"
    assert (md.prices > 0).all().all(), "non-positive prices"


def load_market_data(cfg: dict[str, Any] | None = None, refresh: bool = False) -> MarketData:
    """Download (or read cache), build MarketData and log the data window."""
    cfg = cfg or load_config()
    raw = download_prices(cfg, refresh=refresh)
    md = build_market_data(raw, cfg)
    update_metrics(
        cfg,
        "data",
        {
            "tickers": list(md.prices.columns),
            "raw_start": str(raw.index.min().date()),
            "raw_end": str(raw.index.max().date()),
            "raw_rows": int(len(raw)),
            "start": str(md.prices.index.min().date()),
            "end": str(md.prices.index.max().date()),
            "n_rows": int(len(md.prices)),
        },
    )
    return md


if __name__ == "__main__":
    md = load_market_data()
    p = md.prices
    print(f"Tickers: {list(p.columns)}")
    print(f"Usable rows: {len(p)}  from {p.index.min().date()} to {p.index.max().date()}")
    print("\nLatest adjusted close:")
    print(p.iloc[-1].round(2).to_string())
    print("\nLatest 30-day realised vol (annualised):")
    print(md.vols.iloc[-1].round(4).to_string())
    print("\nMean realised vol over the sample:")
    print(md.vols.mean().round(4).to_string())
