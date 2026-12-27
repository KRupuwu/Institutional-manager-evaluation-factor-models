"""
Build the analysis dataset.

    python src/build_data.py --source live        # Yahoo Finance + French library
    python src/build_data.py --source synthetic   # offline validation data

The source is written to data_processed/metadata.json, and every chart and the
dashboard read it from there, so synthetic output is always labeled as such.
"""

import argparse
import json

import pandas as pd

import data
import generate_data
from config import BENCHMARK, PROC_DIR, RAW_DIR, START_DATE, STRATEGY_NAMES, TICKERS


def build(source: str = "synthetic") -> dict:
    """Create and save returns, factors, excess returns and metadata."""
    if source == "live":
        prices = data.download_prices(TICKERS, START_DATE)
        returns, factors = data.to_monthly_returns(prices), data.download_factors()
        first_months = {t: str(returns[t].first_valid_index().date()) for t in TICKERS}
    elif source == "synthetic":
        factors = generate_data.generate_factors()
        returns = generate_data.generate_returns(factors)
        first_months = {}
    else:
        raise ValueError("source must be 'live' or 'synthetic'")

    RAW_DIR.mkdir(exist_ok=True)
    PROC_DIR.mkdir(exist_ok=True)
    factors.to_csv(RAW_DIR / "factors_ff5_mom_monthly.csv")
    returns.to_csv(RAW_DIR / "strategy_returns_monthly.csv")

    returns, factors = data.align(returns, factors)
    returns.to_csv(PROC_DIR / "monthly_returns.csv")
    factors.to_csv(PROC_DIR / "factors_monthly.csv")
    data.excess_returns(returns, factors["RF"]).to_csv(PROC_DIR / "excess_returns.csv")

    metadata = {
        "data_source": source,
        "built_on": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        "benchmark": BENCHMARK,
        "tickers": TICKERS,
        "strategy_names": STRATEGY_NAMES,
        "start_date": str(returns.index[0].date()),
        "end_date": str(returns.index[-1].date()),
        "n_months": len(returns),
        "first_month_by_ticker": first_months,
        "factor_columns": list(factors.columns),
    }
    (PROC_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["live", "synthetic"], default="live")
    info = build(parser.parse_args().source)
    print(f"{info['data_source']}: {info['n_months']} months, {info['start_date']} to {info['end_date']}")
