"""
data.py - Data ingestion and cleaning utilities

This module handles:
1. Downloading ETF price data from Yahoo Finance
2. Converting daily prices to monthly returns
3. Downloading and cleaning Fama-French factor data
4. Aligning all series to a common date index

These are the building blocks for any institutional manager evaluation.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from io import StringIO
import urllib.request
import zipfile
import io


# ============================================================
# ETF / Manager Price Data
# ============================================================

def download_prices(tickers: list, start: str = "2005-01-01") -> pd.DataFrame:
    """
    Download adjusted close prices from Yahoo Finance.

    Parameters
    ----------
    tickers : list of str
        ETF or stock tickers (e.g., ["SPY", "IWM", "EFA"])
    start : str
        Start date in YYYY-MM-DD format

    Returns
    -------
    pd.DataFrame
        Daily adjusted close prices, columns = tickers, index = DatetimeIndex
    """
    data = yf.download(tickers, start=start, auto_adjust=False, progress=True)

    # yfinance may return MultiIndex columns when multiple tickers
    if isinstance(data.columns, pd.MultiIndex):
        adj = data["Adj Close"].copy()
    else:
        adj = data[["Adj Close"]].copy()
        adj.columns = tickers

    adj = adj.dropna(how="all")
    adj.index = pd.to_datetime(adj.index)
    return adj


def to_monthly_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert daily prices to monthly simple returns.

    Why month-end?
    - Institutional reporting is monthly
    - Factor data (Fama-French) is monthly
    - Reduces noise vs. daily data

    Parameters
    ----------
    price_df : pd.DataFrame
        Daily price data with DatetimeIndex

    Returns
    -------
    pd.DataFrame
        Monthly simple returns
    """
    # Resample to month-end (last business day of month)
    month_end = price_df.resample("ME").last()

    # Simple return: (P_t / P_{t-1}) - 1
    rets = month_end.pct_change().dropna(how="all")

    # Standardize index to month-end timestamps
    rets.index = rets.index.to_period("M").to_timestamp("M")
    return rets


# ============================================================
# Fama-French Factor Data
# ============================================================

def download_ff_factors() -> pd.DataFrame:
    """
    Download Fama-French 5 Factors + Momentum from Ken French's data library.

    Uses pandas_datareader's famafrench reader, which pulls directly from
    the Kenneth R. French Data Library (mba.tuck.dartmouth.edu).

    Returns
    -------
    pd.DataFrame
        Monthly factor returns in DECIMAL form (not percent)
        Columns: Mkt-RF, SMB, HML, RMW, CMA, RF, Mom
    """
    from pandas_datareader import data as web

    # Pull 5-factor data
    ff5_dict = web.DataReader("F-F_Research_Data_5_Factors_2x3", "famafrench")
    ff5 = ff5_dict[0].copy()  # Table 0 = monthly data

    # Pull momentum factor
    mom_dict = web.DataReader("F-F_Momentum_Factor", "famafrench")
    mom = mom_dict[0].copy()

    # Clean column names
    ff5.columns = [c.strip() for c in ff5.columns]
    mom.columns = [c.strip() for c in mom.columns]

    # Rename momentum column for consistency
    if "Mom" not in mom.columns:
        # Sometimes labeled differently
        mom.columns = ["Mom"]

    # Convert from percent to decimals
    # French library reports in percent (e.g., 0.25 = 0.25%)
    ff5 = ff5 / 100.0
    mom = mom / 100.0

    # Convert PeriodIndex to month-end timestamps
    for df in [ff5, mom]:
        if isinstance(df.index, pd.PeriodIndex):
            df.index = df.index.to_timestamp("M")

    # Merge into single DataFrame
    factors = ff5.join(mom, how="inner")
    factors.index.name = "Date"

    return factors


def download_ff_factors_fallback() -> pd.DataFrame:
    """
    Fallback method: download FF factors directly from the CSV zip files
    on Ken French's website if pandas_datareader fails.

    Returns
    -------
    pd.DataFrame
        Monthly factor returns in DECIMAL form
    """
    base_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

    # Download 5-factor data
    ff5_url = base_url + "F-F_Research_Data_5_Factors_2x3_CSV.zip"
    ff5 = _download_and_parse_ff_zip(ff5_url)

    # Download momentum
    mom_url = base_url + "F-F_Momentum_Factor_CSV.zip"
    mom = _download_and_parse_ff_zip(mom_url)
    mom.columns = ["Mom"]

    # Convert percent to decimals
    ff5 = ff5 / 100.0
    mom = mom / 100.0

    factors = ff5.join(mom, how="inner")
    factors.index.name = "Date"
    return factors


def _download_and_parse_ff_zip(url: str) -> pd.DataFrame:
    """Helper to download and parse a Fama-French CSV zip file."""
    response = urllib.request.urlopen(url)
    z = zipfile.ZipFile(io.BytesIO(response.read()))

    # Get the CSV file from the zip
    csv_name = [f for f in z.namelist() if f.endswith(".CSV") or f.endswith(".csv")][0]
    raw = z.read(csv_name).decode("utf-8")

    # Find where monthly data starts (skip header text)
    lines = raw.split("\n")
    start_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and stripped[0].isdigit() and len(stripped.split(",")[0].strip()) == 6:
            start_idx = i
            break

    if start_idx is None:
        raise ValueError(f"Could not find data start in {url}")

    # Find where monthly data ends (annual data section starts)
    end_idx = len(lines)
    for i in range(start_idx + 1, len(lines)):
        stripped = lines[i].strip()
        if not stripped or (not stripped[0].isdigit()):
            end_idx = i
            break

    # Parse the monthly section
    data_text = "\n".join(lines[start_idx:end_idx])
    df = pd.read_csv(StringIO(data_text), header=None)

    # First column is YYYYMM date
    dates = pd.to_datetime(df.iloc[:, 0].astype(str), format="%Y%m")
    dates = dates + pd.offsets.MonthEnd(0)
    df.index = dates
    df = df.iloc[:, 1:]

    # Column names from the header line
    header_line = lines[start_idx - 1] if start_idx > 0 else ""
    if "," in header_line:
        col_names = [c.strip() for c in header_line.split(",")[1:]]
        if len(col_names) == len(df.columns):
            df.columns = col_names

    df = df.apply(pd.to_numeric, errors="coerce")
    return df


# ============================================================
# Alignment
# ============================================================

def align_returns_and_factors(
    returns_df: pd.DataFrame,
    factors_df: pd.DataFrame
) -> tuple:
    """
    Align ETF returns and factor data to the same date index.

    This is critical because:
    - ETF data may start later than factor data
    - There may be gaps in either series
    - Misaligned dates cause silent errors in regressions

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly ETF returns
    factors_df : pd.DataFrame
        Monthly factor returns (must include 'RF' column)

    Returns
    -------
    tuple of (aligned_returns, aligned_factors)
    """
    # Ensure both have the same index type
    returns_df.index = returns_df.index.to_period("M").to_timestamp("M")
    factors_df.index = factors_df.index.to_period("M").to_timestamp("M")

    # Inner join on dates
    common_idx = returns_df.index.intersection(factors_df.index)
    common_idx = common_idx.sort_values()

    aligned_rets = returns_df.loc[common_idx].copy()
    aligned_facs = factors_df.loc[common_idx].copy()

    return aligned_rets, aligned_facs


def compute_excess_returns(
    returns_df: pd.DataFrame,
    rf_series: pd.Series
) -> pd.DataFrame:
    """
    Compute excess returns: R_asset - R_f

    Why excess returns?
    - Factor models are specified in excess return space
    - Alpha is skill ABOVE the risk-free rate
    - This is the institutional standard

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly total returns
    rf_series : pd.Series
        Monthly risk-free rate

    Returns
    -------
    pd.DataFrame
        Monthly excess returns
    """
    excess = returns_df.sub(rf_series, axis=0)
    return excess
