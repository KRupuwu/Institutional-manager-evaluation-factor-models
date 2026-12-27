"""
generate_data.py: SYNTHETIC validation data.

This module does not produce market history. It draws random factor returns
from assumed means, volatilities and correlations, then builds each strategy
from factor loadings chosen in this file. Because the true loadings are known,
the data can be used to check that the regression code recovers them.

Any performance figure computed from this data is meaningless as evidence
about the ETFs whose tickers are used as labels.
"""

import numpy as np
import pandas as pd

from config import FACTOR_COLS, TICKERS

SEED = 42
START = "2005-01-01"
N_MONTHS = 252

# Assumed annualized factor means and volatilities
FACTOR_PARAMS = {
    "Mkt-RF": (0.075, 0.155),
    "SMB": (0.020, 0.105),
    "HML": (0.030, 0.100),
    "RMW": (0.035, 0.075),
    "CMA": (0.030, 0.070),
    "Mom": (0.075, 0.150),
}

FACTOR_CORR = np.array([
    [1.00, 0.30, -0.20, 0.10, 0.05, -0.10],
    [0.30, 1.00, -0.10, 0.05, 0.05, 0.15],
    [-0.20, -0.10, 1.00, 0.20, 0.15, -0.35],
    [0.10, 0.05, 0.20, 1.00, 0.40, 0.05],
    [0.05, 0.05, 0.15, 0.40, 1.00, 0.00],
    [-0.10, 0.15, -0.35, 0.05, 0.00, 1.00],
])

# True loadings (Mkt-RF, SMB, HML, RMW, CMA, Mom), monthly alpha and
# annualized idiosyncratic volatility
TRUE_LOADINGS = {
    "SPY": ([1.00, -0.10, 0.00, 0.05, 0.00, 0.00], 0.0000, 0.010),
    "IWM": ([1.00, 0.80, 0.15, -0.05, 0.05, 0.00], 0.0000, 0.025),
    "IWD": ([0.95, 0.00, 0.35, 0.10, 0.08, -0.05], 0.0000, 0.020),
    "IWF": ([1.05, -0.05, -0.25, 0.05, -0.15, 0.05], 0.0000, 0.020),
    "MTUM": ([0.98, 0.00, -0.10, 0.05, -0.05, 0.35], 0.0000, 0.040),
    "QUAL": ([0.98, -0.05, -0.05, 0.25, 0.05, 0.00], 0.0005, 0.025),
    "USMV": ([0.70, -0.15, 0.05, 0.15, 0.15, 0.00], 0.0005, 0.045),
    "EFA": ([0.90, 0.00, 0.15, 0.00, 0.05, 0.00], -0.0015, 0.070),
    "EEM": ([1.00, 0.15, 0.05, -0.10, 0.05, 0.00], -0.0015, 0.120),
    "VNQ": ([0.85, 0.20, 0.20, 0.15, 0.20, -0.05], -0.0010, 0.120),
}


def generate_factors(n_months: int = N_MONTHS, seed: int = SEED) -> pd.DataFrame:
    """Draw correlated factor returns and add a stylized risk-free path."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=n_months, freq="ME", name="Date")
    draws = rng.standard_normal((n_months, len(FACTOR_COLS))) @ np.linalg.cholesky(FACTOR_CORR).T
    mean = np.array([FACTOR_PARAMS[f][0] for f in FACTOR_COLS]) / 12
    vol = np.array([FACTOR_PARAMS[f][1] for f in FACTOR_COLS]) / np.sqrt(12)
    factors = pd.DataFrame(mean + vol * draws, index=dates, columns=FACTOR_COLS)
    factors["RF"] = 0.02 / 12
    return factors


def generate_returns(factors: pd.DataFrame, seed: int = SEED + 1) -> pd.DataFrame:
    """Build strategy returns as RF + alpha + loadings x factors + noise."""
    rng = np.random.default_rng(seed)
    out = {}
    for ticker in TICKERS:
        betas, alpha, idio = TRUE_LOADINGS[ticker]
        noise = rng.normal(0, idio / np.sqrt(12), len(factors))
        out[ticker] = factors["RF"] + alpha + factors[FACTOR_COLS] @ np.array(betas) + noise
    return pd.DataFrame(out, index=factors.index)
