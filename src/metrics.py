"""
metrics.py - Performance and risk measurement utilities

Core metrics for monitoring external managers.

Key concepts:
- CAGR: Compound Annual Growth Rate (geometric mean return)
- Sharpe Ratio: Risk-adjusted return (excess return / volatility)
- Max Drawdown: Worst peak-to-trough decline
"""

import pandas as pd
import numpy as np


def cagr(returns: pd.Series) -> float:
    """
    Compound Annual Growth Rate.

    Formula: (1 + cumulative_return)^(12/n_months) - 1

    This is the annualized geometric mean return, which accounts
    for compounding. It is the standard way institutional investors
    report long-term performance.
    """
    cum = (1 + returns).prod()
    n_months = len(returns)
    if n_months == 0 or cum <= 0:
        return np.nan
    return cum ** (12.0 / n_months) - 1


def annualized_vol(returns: pd.Series) -> float:
    """
    Annualized volatility from monthly returns.

    Formula: monthly_std * sqrt(12)

    Assumes returns are roughly i.i.d. (independent and identically
    distributed) for the scaling. This is a simplification, but it
    is the industry standard.
    """
    return returns.std() * np.sqrt(12)


def sharpe_ratio(returns: pd.Series, rf_monthly: pd.Series = None) -> float:
    """
    Annualized Sharpe Ratio.

    Formula: (mean monthly excess return * 12) / (monthly std * sqrt(12))

    If rf_monthly is provided, excess = returns - rf. Otherwise the input
    must already be excess returns; passing total returns without a
    risk-free rate overstates the ratio.

    The arithmetic mean is used, matching rolling_sharpe and optimizer.py.
    """
    if rf_monthly is not None:
        excess = returns - rf_monthly
    else:
        excess = returns

    ann_ret = excess.mean() * 12
    ann_vol = annualized_vol(excess)

    if ann_vol == 0 or np.isnan(ann_vol):
        return np.nan
    return ann_ret / ann_vol


def downside_deviation(returns: pd.Series, target: float = 0.0) -> float:
    """
    Annualized downside deviation (target semideviation).

    Formula: sqrt(mean(min(return - target, 0)^2)) * sqrt(12)

    All months are in the denominator. Taking the standard deviation of the
    negative months alone is a common error: it measures how much losses
    differ from one another, not how large they are.
    """
    shortfall = np.minimum(returns - target, 0.0)
    return np.sqrt((shortfall ** 2).mean()) * np.sqrt(12)


def sortino_ratio(returns: pd.Series, rf_monthly: pd.Series = None) -> float:
    """
    Annualized Sortino Ratio.

    Like Sharpe, but divides by downside deviation, so that only returns
    below the risk-free rate count as risk.

    Formula: (mean monthly excess return * 12) / downside_deviation
    """
    if rf_monthly is not None:
        excess = returns - rf_monthly
    else:
        excess = returns

    ann_ret = excess.mean() * 12
    down_dev = downside_deviation(excess)

    if down_dev == 0 or np.isnan(down_dev):
        return np.nan
    return ann_ret / down_dev


def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum drawdown: worst peak-to-trough decline.

    A manager who loses 40% will need to gain 67%
    just to get back to even.

    Returns a negative number (e.g., -0.35 means -35% drawdown).
    """
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    drawdown = (cum - peak) / peak
    return drawdown.min()


def drawdown_series(returns: pd.Series) -> pd.Series:
    """
    Full drawdown time series for charting.

    Returns
    -------
    pd.Series
        Drawdown at each point in time (negative values)
    """
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return dd


def calmar_ratio(returns: pd.Series) -> float:
    """
    Calmar Ratio: CAGR / |Max Drawdown|

    Measures return per unit of worst-case loss.
    Higher is better. Useful for comparing strategies
    that have very different drawdown profiles.
    """
    ann_ret = cagr(returns)
    mdd = max_drawdown(returns)
    if mdd == 0:
        return np.nan
    return ann_ret / abs(mdd)


def hit_rate(returns: pd.Series) -> float:
    """
    Percentage of months with positive returns.

    A simple but informative metric. Strategies with high hit rates
    (> 60%) tend to be easier for institutional committees to hold
    through tough periods.
    """
    return (returns > 0).mean()


def rolling_return(returns: pd.Series, window: int = 12) -> pd.Series:
    """
    Rolling annualized return over a specified window.

    Parameters
    ----------
    returns : pd.Series
        Monthly returns
    window : int
        Number of months (default 12 = 1 year)

    Returns
    -------
    pd.Series
        Rolling annualized return
    """
    rolling_cum = (1 + returns).rolling(window).apply(lambda x: x.prod(), raw=True)
    rolling_ann = rolling_cum ** (12.0 / window) - 1
    return rolling_ann


def rolling_vol(returns: pd.Series, window: int = 36) -> pd.Series:
    """
    Rolling annualized volatility.

    Parameters
    ----------
    window : int
        Number of months (default 36 = 3 years, industry standard)
    """
    return returns.rolling(window).std() * np.sqrt(12)


def rolling_sharpe(returns: pd.Series, rf_monthly: pd.Series = None,
                   window: int = 36) -> pd.Series:
    """
    Rolling Sharpe ratio.

    Uses a rolling window to show how risk-adjusted performance
    evolves over time. Very useful for detecting whether a manager's
    edge is persistent or fading.
    """
    if rf_monthly is not None:
        excess = returns - rf_monthly
    else:
        excess = returns

    roll_ret = excess.rolling(window).mean() * 12
    roll_vol = excess.rolling(window).std() * np.sqrt(12)
    return roll_ret / roll_vol


def compute_summary_table(
    returns_df: pd.DataFrame,
    rf_series: pd.Series = None,
    decimals: int = 2
) -> pd.DataFrame:
    """
    Compute a full summary statistics table for all strategies.

    This is the kind of table that appears in every institutional
    quarterly report and manager monitoring deck.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly returns, columns = strategies
    rf_series : pd.Series, optional
        Monthly risk-free rate

    Returns
    -------
    pd.DataFrame
        Summary statistics with one row per strategy
    """
    results = {}
    for col in returns_df.columns:
        r = returns_df[col].dropna()
        rf = rf_series.loc[r.index] if rf_series is not None else None

        results[col] = {
            "CAGR (%)": cagr(r) * 100,
            "Ann. Vol (%)": annualized_vol(r) * 100,
            "Sharpe": sharpe_ratio(r, rf),
            "Sortino": sortino_ratio(r, rf),
            "Max Drawdown (%)": max_drawdown(r) * 100,
            "Calmar": calmar_ratio(r),
            "Hit Rate (%)": hit_rate(r) * 100,
            "Months": len(r),
        }

    table = pd.DataFrame(results).T
    return table if decimals is None else table.round(decimals)
