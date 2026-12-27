"""
optimizer.py - Portfolio construction and optimization utilities

This module implements constrained portfolio optimization,
which is how institutional investors decide how to allocate
capital across their manager lineup.

The key problem:
Given N managers/strategies with known return/risk characteristics,
what weights maximize risk-adjusted returns subject to constraints?

Constraints institutional allocators typically impose:
- Long-only (no shorting external managers)
- Maximum weight per manager (concentration limits)
- Minimum weight (avoid trivial allocations)
- Target volatility or tracking error budget
- Full investment (weights sum to 1)
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize


def portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    """Expected annualized portfolio return."""
    return np.sum(weights * mean_returns) * 12


def portfolio_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """Annualized portfolio volatility."""
    return np.sqrt(weights @ cov_matrix @ weights) * np.sqrt(12)


def portfolio_sharpe(weights: np.ndarray, mean_returns: np.ndarray,
                     cov_matrix: np.ndarray, rf_annual: float = 0.0) -> float:
    """Portfolio Sharpe ratio (to be maximized)."""
    ret = portfolio_return(weights, mean_returns)
    vol = portfolio_volatility(weights, cov_matrix)
    if vol == 0:
        return 0
    return (ret - rf_annual) / vol


def optimize_max_sharpe(
    returns_df: pd.DataFrame,
    max_weight: float = 0.25,
    min_weight: float = 0.0,
    rf_annual: float = 0.0
) -> dict:
    """
    Find the portfolio weights that maximize the Sharpe ratio.

    This is mean-variance optimization (Markowitz, 1952) with
    practical constraints that institutional investors require.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly returns for each strategy
    max_weight : float
        Maximum allocation to any single strategy (default 25%)
    min_weight : float
        Minimum allocation (default 0%, i.e., can exclude)
    rf_annual : float
        Annualized risk-free rate for Sharpe calculation

    Returns
    -------
    dict with optimal weights, expected return, volatility, Sharpe
    """
    n = len(returns_df.columns)
    mean_rets = returns_df.mean().values
    cov = returns_df.cov().values

    # Initial guess: equal weight
    w0 = np.ones(n) / n

    # Objective: MINIMIZE negative Sharpe (since scipy minimizes)
    def neg_sharpe(w):
        return -portfolio_sharpe(w, mean_rets, cov, rf_annual)

    # Constraints
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},  # Fully invested
    ]

    # Bounds: min_weight <= w_i <= max_weight
    bounds = [(min_weight, max_weight)] * n

    result = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000}
    )

    optimal_weights = result.x
    opt_ret = portfolio_return(optimal_weights, mean_rets)
    opt_vol = portfolio_volatility(optimal_weights, cov)
    opt_sharpe = (opt_ret - rf_annual) / opt_vol if opt_vol > 0 else 0

    return {
        "weights": pd.Series(optimal_weights, index=returns_df.columns),
        "annual_return": opt_ret,
        "annual_volatility": opt_vol,
        "sharpe": opt_sharpe,
        "success": result.success,
    }


def optimize_min_volatility(
    returns_df: pd.DataFrame,
    max_weight: float = 0.25,
    min_weight: float = 0.0,
    target_return: float = None,
    rf_annual: float = 0.0
) -> dict:
    """
    Find the minimum volatility portfolio (optionally with a return floor).

    Parameters
    ----------
    target_return : float, optional
        Minimum annualized return required. If None, finds the
        global minimum variance portfolio.
    """
    n = len(returns_df.columns)
    mean_rets = returns_df.mean().values
    cov = returns_df.cov().values

    w0 = np.ones(n) / n

    def port_vol(w):
        return portfolio_volatility(w, cov)

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    ]

    if target_return is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda w: portfolio_return(w, mean_rets) - target_return
        })

    bounds = [(min_weight, max_weight)] * n

    result = minimize(
        port_vol,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000}
    )

    optimal_weights = result.x
    opt_ret = portfolio_return(optimal_weights, mean_rets)
    opt_vol = portfolio_volatility(optimal_weights, cov)

    return {
        "weights": pd.Series(optimal_weights, index=returns_df.columns),
        "annual_return": opt_ret,
        "annual_volatility": opt_vol,
        "sharpe": (opt_ret - rf_annual) / opt_vol if opt_vol > 0 else 0,
        "success": result.success,
    }


def efficient_frontier(
    returns_df: pd.DataFrame,
    n_points: int = 50,
    max_weight: float = 0.25,
    min_weight: float = 0.0
) -> pd.DataFrame:
    """
    Compute the efficient frontier: the set of portfolios that
    offer the best return for each level of risk.

    Parameters
    ----------
    n_points : int
        Number of points on the frontier

    Returns
    -------
    pd.DataFrame with columns: Return, Volatility, Sharpe
    """
    mean_rets = returns_df.mean().values

    # Find min and max achievable returns
    min_ret = portfolio_return(
        np.array([1.0 if i == np.argmin(mean_rets) else 0.0
                  for i in range(len(mean_rets))]),
        mean_rets
    )
    max_ret = portfolio_return(
        np.array([1.0 if i == np.argmax(mean_rets) else 0.0
                  for i in range(len(mean_rets))]),
        mean_rets
    )

    # Adjust for constraints
    target_returns = np.linspace(min_ret * 0.8, max_ret * 0.95, n_points)

    frontier = []
    for target in target_returns:
        try:
            result = optimize_min_volatility(
                returns_df, max_weight, min_weight, target
            )
            if result["success"]:
                frontier.append({
                    "Return": result["annual_return"],
                    "Volatility": result["annual_volatility"],
                    "Sharpe": result["sharpe"],
                })
        except Exception:
            continue

    return pd.DataFrame(frontier)


def backtest_portfolio(
    returns_df: pd.DataFrame,
    weights: pd.Series
) -> pd.Series:
    """
    Apply fixed weights to historical returns, rebalanced monthly.

    If the weights were optimized on these same returns, the result is
    in-sample and flatters the strategy. Use walk_forward_backtest for an
    out-of-sample test.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly returns
    weights : pd.Series
        Portfolio weights (must sum to 1)

    Returns
    -------
    pd.Series
        Monthly portfolio returns
    """
    aligned_weights = weights.reindex(returns_df.columns).fillna(0)
    portfolio_rets = (returns_df * aligned_weights).sum(axis=1)
    return portfolio_rets


def walk_forward_backtest(
    returns_df: pd.DataFrame,
    rf: pd.Series,
    objective: str = "max_sharpe",
    window: int = 60,
    rebalance_every: int = 12,
    max_weight: float = 0.25
) -> tuple:
    """
    Out-of-sample backtest.

    At each rebalance date, weights are estimated from the previous `window`
    months only, then held for the next `rebalance_every` months. No return is
    ever used to choose the weights that are applied to it.

    Returns
    -------
    tuple of (monthly portfolio returns, weights by rebalance date)
    """
    pieces, weights = [], {}
    for start in range(window, len(returns_df), rebalance_every):
        history = returns_df.iloc[start - window:start]
        holding = returns_df.iloc[start:start + rebalance_every]
        if objective == "max_sharpe":
            rf_annual = rf.loc[history.index].mean() * 12
            result = optimize_max_sharpe(history, max_weight, 0.0, rf_annual)
        elif objective == "min_vol":
            result = optimize_min_volatility(history, max_weight)
        else:
            raise ValueError("objective must be 'max_sharpe' or 'min_vol'")
        weights[holding.index[0]] = result["weights"]
        pieces.append(backtest_portfolio(holding, result["weights"]))
    if not pieces:
        raise ValueError(f"At least {window + 1} months of returns are required")
    return pd.concat(pieces), pd.DataFrame(weights).T
