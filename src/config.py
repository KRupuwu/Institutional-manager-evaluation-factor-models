"""Shared configuration: strategy universe, paths and factor names."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data_raw"
PROC_DIR = PROJECT_ROOT / "data_processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

BENCHMARK = "SPY"
START_DATE = "2005-01-01"

STRATEGY_NAMES = {
    "SPY": "US Large Blend",
    "IWM": "US Small Cap",
    "IWD": "US Value",
    "IWF": "US Growth",
    "MTUM": "US Momentum",
    "QUAL": "US Quality",
    "USMV": "US Min Vol",
    "EFA": "Dev. International",
    "EEM": "Emerging Markets",
    "VNQ": "US REITs",
}
TICKERS = list(STRATEGY_NAMES)
FACTOR_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
