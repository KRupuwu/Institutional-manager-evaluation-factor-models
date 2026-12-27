"""
factors.py - Factor regression and attribution utilities

This module implements the core of institutional manager evaluation:
Fama-French factor regressions that decompose returns into
systematic exposures (beta) vs. manager skill (alpha).

The key question factor models answer:
"Is this manager generating returns through skill, or simply
by taking exposure to known risk factors that we could replicate
cheaply with ETFs or index funds?"

The Fama-French 5-Factor Model + Momentum:
R_excess = alpha + b1*(Mkt-RF) + b2*SMB + b3*HML + b4*RMW + b5*CMA + b6*Mom + epsilon

Where:
- Mkt-RF: Market excess return (equity risk premium)
- SMB: Small Minus Big (size factor)
- HML: High Minus Low (value factor)
- RMW: Robust Minus Weak (profitability/quality factor)
- CMA: Conservative Minus Aggressive (investment factor)
- Mom: Momentum factor (winners minus losers)
- alpha: Manager's true skill after controlling for all factors
- epsilon: Unexplained noise
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm

from config import FACTOR_COLS


def run_factor_regression(
    excess_returns: pd.Series,
    factors_df: pd.DataFrame,
    factor_cols: list = None
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """
    Run an OLS regression of excess returns on factor returns.

    Parameters
    ----------
    excess_returns : pd.Series
        Monthly excess returns (asset return minus risk-free rate)
    factors_df : pd.DataFrame
        Monthly factor returns
    factor_cols : list, optional
        Which factor columns to use (default: all 6 FF+Mom)

    Returns
    -------
    statsmodels RegressionResults
        Full regression output with coefficients, t-stats, R-squared, etc.

    Interpretation Guide
    --------------------
    - Alpha (const): Annualize by (1 + monthly_alpha)^12 - 1
      * Positive and significant (t > 2) = evidence of skill
      * Positive but insignificant = could be luck
      * Negative = manager is destroying value after factor exposure

    - Factor betas: Show what the manager is actually exposed to
      * High Mkt-RF beta = levered equity risk
      * High HML beta = value tilt (may be intentional or hidden)
      * High Mom beta = momentum exposure

    - R-squared: How much of returns is explained by factors
      * > 0.90 = almost entirely factor exposure, hard to justify fees
      * 0.70-0.90 = meaningful factor exposure with some idiosyncratic
      * < 0.70 = more unique strategy, but check if it is skill or noise
    """
    if factor_cols is None:
        factor_cols = [c for c in FACTOR_COLS if c in factors_df.columns]

    # Align dates
    data = pd.concat([
        excess_returns.rename("Y"),
        factors_df[factor_cols]
    ], axis=1).dropna()

    y = data["Y"]
    X = sm.add_constant(data[factor_cols])

    model = sm.OLS(y, X).fit()
    return model


def annualize_alpha(monthly_alpha: float) -> float:
    """
    Convert monthly alpha to annualized alpha.

    Uses geometric compounding: (1 + monthly)^12 - 1
    """
    return (1 + monthly_alpha) ** 12 - 1


def extract_regression_summary(model, name: str = "") -> dict:
    """
    Extract key metrics from a factor regression for reporting.

    Parameters
    ----------
    model : statsmodels RegressionResults
    name : str
        Strategy/manager name

    Returns
    -------
    dict with alpha, betas, t-stats, R-squared
    """
    params = model.params
    tvals = model.tvalues
    pvals = model.pvalues

    monthly_alpha = params.get("const", 0)
    annual_alpha = annualize_alpha(monthly_alpha)

    summary = {
        "Name": name,
        "Alpha (monthly, bps)": monthly_alpha * 10000,
        "Alpha (annual, %)": annual_alpha * 100,
        "Alpha t-stat": tvals.get("const", np.nan),
        "Alpha p-value": pvals.get("const", np.nan),
        "R-squared": model.rsquared,
        "Adj R-squared": model.rsquared_adj,
        "N observations": int(model.nobs),
    }

    # Add factor betas and their t-stats
    for factor in FACTOR_COLS:
        if factor in params.index:
            summary[f"Beta_{factor}"] = params[factor]
            summary[f"t_{factor}"] = tvals[factor]

    return summary


def run_all_regressions(
    excess_returns_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    factor_cols: list = None
) -> pd.DataFrame:
    """
    Run factor regressions for ALL strategies and compile results.

    This produces the "Manager Attribution Summary" table that
    goes into every institutional monitoring report.

    Returns
    -------
    pd.DataFrame
        One row per strategy with alpha, betas, t-stats, R-squared
    """
    results = []
    for col in excess_returns_df.columns:
        excess = excess_returns_df[col].dropna()
        if len(excess) < 36:  # Minimum 3 years for meaningful regression
            continue
        model = run_factor_regression(excess, factors_df, factor_cols)
        summary = extract_regression_summary(model, name=col)
        results.append(summary)

    df = pd.DataFrame(results).set_index("Name")
    return df


def rolling_factor_betas(
    excess_returns: pd.Series,
    factors_df: pd.DataFrame,
    window: int = 36,
    factor_cols: list = None
) -> pd.DataFrame:
    """
    Compute rolling factor betas to detect style drift.

    Style drift is one of the most important things institutional
    investors monitor. If a "value" manager quietly shifts to
    momentum, that changes the portfolio's risk profile in ways
    the allocator did not authorize.

    Parameters
    ----------
    excess_returns : pd.Series
        Monthly excess returns
    factors_df : pd.DataFrame
        Monthly factor returns
    window : int
        Rolling window in months (36 = 3 years is standard)

    Returns
    -------
    pd.DataFrame
        Rolling betas for each factor, plus rolling alpha and R-squared
    """
    if factor_cols is None:
        factor_cols = [c for c in FACTOR_COLS if c in factors_df.columns]

    data = pd.concat([
        excess_returns.rename("Y"),
        factors_df[factor_cols]
    ], axis=1).dropna()

    results = []
    dates = []

    for end in range(window, len(data) + 1):
        window_data = data.iloc[end - window:end]
        y = window_data["Y"]
        X = sm.add_constant(window_data[factor_cols])

        try:
            model = sm.OLS(y, X).fit()
            row = {"Alpha": model.params["const"], "R_squared": model.rsquared}
            for f in factor_cols:
                row[f] = model.params[f]
            results.append(row)
            dates.append(window_data.index[-1])
        except np.linalg.LinAlgError:
            continue

    return pd.DataFrame(results, index=dates)


def up_down_market_analysis(
    manager_returns: pd.Series,
    market_returns: pd.Series
) -> dict:
    """
    Up-market and down-market capture ratios.

    Capture = mean manager return / mean market return, over the months in
    which the market rose (up capture) or fell (down capture).

    Both series must be on the same basis: both total returns, or both excess
    returns. A market index measured against itself scores exactly 100.

    This is the arithmetic-mean version. Some vendors compound returns within
    each group, which gives slightly different figures.
    """
    data = pd.concat(
        [manager_returns.rename("manager"), market_returns.rename("market")], axis=1
    ).dropna()
    up = data[data["market"] > 0].mean()
    down = data[data["market"] < 0].mean()

    up_capture = up["manager"] / up["market"] * 100
    down_capture = down["manager"] / down["market"] * 100

    return {
        "Up Capture (%)": up_capture,
        "Down Capture (%)": down_capture,
        "Up/Down Ratio": up_capture / down_capture if down_capture != 0 else np.nan,
        "Avg Up Month (manager, %)": up["manager"] * 100,
        "Avg Down Month (manager, %)": down["manager"] * 100,
        "Avg Up Month (market, %)": up["market"] * 100,
        "Avg Down Month (market, %)": down["market"] * 100,
    }
