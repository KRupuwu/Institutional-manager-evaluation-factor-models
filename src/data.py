"""
data.py: live data ingestion and alignment.

Sources
-------
* ETF adjusted close prices: Yahoo Finance, through yfinance.
* Fama-French five factors and momentum: Kenneth R. French Data Library,
  downloaded directly as zipped CSV files.
"""

import io
import urllib.request
import zipfile

import pandas as pd

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF5_FILE = "F-F_Research_Data_5_Factors_2x3_CSV.zip"
MOM_FILE = "F-F_Momentum_Factor_CSV.zip"
MISSING_CODES = [-99.99, -999.0]


def download_prices(tickers: list, start: str = "2005-01-01") -> pd.DataFrame:
    """Download daily adjusted close prices (dividends reinvested)."""
    import yfinance as yf  # imported here so offline use does not require it

    data = yf.download(tickers, start=start, auto_adjust=False, progress=False)
    if data is None or data.empty:
        raise RuntimeError("Yahoo Finance returned no data. Try again later.")
    prices = data["Adj Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    missing = [t for t in tickers if t not in prices or prices[t].isna().all()]
    if missing:
        raise RuntimeError(f"No prices returned for: {', '.join(missing)}")
    prices = prices[tickers].dropna(how="all")
    prices.index = pd.to_datetime(prices.index)
    return prices


def to_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert daily prices to simple month-end returns.

    The current calendar month is dropped when it is incomplete, because a
    partial month would be matched against a full month of factor returns.
    """
    month_end = prices.resample("ME").last()
    last_day = prices.index[-1]
    if last_day < last_day + pd.offsets.BMonthEnd(0):
        month_end = month_end.iloc[:-1]
    returns = month_end.pct_change(fill_method=None).dropna(how="all")
    returns.index.name = "Date"
    return returns


def parse_french_csv(text: str) -> pd.DataFrame:
    """Parse the monthly block of a Kenneth French CSV file.

    The files hold a text preamble, a header row, monthly rows keyed YYYYMM,
    then an annual block. Values are in percent. The result is in decimals.
    """
    lines = text.replace("\r", "").split("\n")

    def is_month(line: str) -> bool:
        key = line.split(",")[0].strip()
        return len(key) == 6 and key.isdigit()

    start = next((i for i, line in enumerate(lines) if is_month(line)), None)
    if start is None:
        raise ValueError("No monthly data found in the French data file")
    end = start
    while end < len(lines) and is_month(lines[end]):
        end += 1

    columns = [c.strip() for c in lines[start - 1].split(",")[1:]]
    frame = pd.read_csv(io.StringIO("\n".join(lines[start:end])), header=None, index_col=0)
    frame.columns = columns
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    frame.index.name = "Date"
    frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame.mask(frame.isin(MISSING_CODES)) / 100.0


def _fetch_french(filename: str) -> pd.DataFrame:
    with urllib.request.urlopen(FRENCH_BASE + filename, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
    return parse_french_csv(archive.read(name).decode("utf-8", errors="replace"))


def download_factors() -> pd.DataFrame:
    """Download the five factors, momentum and the risk-free rate (decimals)."""
    momentum = _fetch_french(MOM_FILE)
    momentum.columns = ["Mom"]
    factors = _fetch_french(FF5_FILE).join(momentum, how="inner")
    return factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]].dropna()


def align(returns: pd.DataFrame, factors: pd.DataFrame) -> tuple:
    """Keep only the months for which every strategy and factor is observed."""
    complete = returns.dropna()
    dates = complete.index.intersection(factors.dropna().index).sort_values()
    if len(dates) == 0:
        raise ValueError("Returns and factors have no months in common")
    return complete.loc[dates], factors.loc[dates]


def excess_returns(returns: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Return in excess of the risk-free rate."""
    return returns.sub(rf, axis=0)
