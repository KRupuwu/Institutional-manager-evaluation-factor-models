"""
scorecard.py: manager scorecard, shared by notebook 04 and the dashboard.

Every metric is converted to a 0 to 100 percentile score within the peer
group, so scores are relative to this universe and are not absolute grades.
The benchmark is the reference point and is not scored.
"""

import numpy as np
import pandas as pd

from config import BENCHMARK
from factors import run_all_regressions, up_down_market_analysis
from metrics import compute_summary_table, downside_deviation

DEFAULT_WEIGHTS = {
    "Performance_Score": 0.30,
    "Risk_Management_Score": 0.25,
    "Alpha_Quality_Score": 0.25,
    "Portfolio_Fit_Score": 0.20,
}
TIERS = [(70, "Tier 1", "STRONG"), (50, "Tier 2", "ACCEPTABLE"), (-np.inf, "Tier 3", "WATCH")]


def percentile_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Rank to a 0 to 100 score: best in the group is 100, worst is 0."""
    ranks = series.rank(ascending=higher_is_better)
    count = series.notna().sum()
    if count < 2:
        return series.where(series.isna(), 50.0)
    return (ranks - 1) / (count - 1) * 100


def assign_tier(score: float) -> tuple:
    """Map a score to (tier, label)."""
    for floor, tier, label in TIERS:
        if score >= floor:
            return tier, label
    return "Not scored", "INSUFFICIENT DATA"


def build_scorecard(returns: pd.DataFrame, factors: pd.DataFrame,
                    benchmark: str = BENCHMARK, weights: dict = None) -> pd.DataFrame:
    """Score every strategy except the benchmark.

    Returns the underlying metrics, component scores, category scores, final
    score and tier, sorted from highest to lowest final score.
    """
    weights = weights or DEFAULT_WEIGHTS
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Weights must sum to more than zero")

    peers = returns.drop(columns=benchmark)
    rf = factors["RF"]
    summary = compute_summary_table(peers, rf, decimals=None)
    attribution = run_all_regressions(peers.sub(rf, axis=0), factors)
    capture = pd.DataFrame(
        {t: up_down_market_analysis(peers[t], returns[benchmark]) for t in peers}
    ).T

    card = pd.DataFrame(index=peers.columns)
    card["CAGR (%)"] = summary["CAGR (%)"]
    card["Sharpe"] = summary["Sharpe"]
    card["Max Drawdown (%)"] = summary["Max Drawdown (%)"]
    card["Downside Dev (%)"] = peers.apply(downside_deviation) * 100
    card["Calmar"] = summary["Calmar"]
    card["Alpha (annual, %)"] = attribution["Alpha (annual, %)"]
    card["Alpha t-stat"] = attribution["Alpha t-stat"]
    card["R-squared"] = attribution["R-squared"]
    card["Correlation"] = peers.corrwith(returns[benchmark])
    card["Up Capture (%)"] = capture["Up Capture (%)"]
    card["Down Capture (%)"] = capture["Down Capture (%)"]

    score = percentile_score
    card["Sharpe_Score"] = score(card["Sharpe"])
    card["CAGR_Score"] = score(card["CAGR (%)"])
    # Drawdowns are negative, so the higher (closer to zero) value is better.
    card["MDD_Score"] = score(card["Max Drawdown (%)"])
    card["Downside_Score"] = score(card["Downside Dev (%)"], higher_is_better=False)
    card["Calmar_Score"] = score(card["Calmar"])
    card["Alpha_Score"] = score(card["Alpha (annual, %)"])
    # Signed t-statistic: significantly negative alpha must not earn points.
    card["Tstat_Score"] = score(card["Alpha t-stat"])
    # Lower R-squared means the strategy is harder to replicate with factors.
    card["Rsquared_Score"] = score(card["R-squared"], higher_is_better=False)
    card["Corr_Score"] = score(card["Correlation"], higher_is_better=False)
    card["UpCapture_Score"] = score(card["Up Capture (%)"])
    card["DownCapture_Score"] = score(card["Down Capture (%)"], higher_is_better=False)

    groups = {
        "Performance_Score": ["Sharpe_Score", "CAGR_Score"],
        "Risk_Management_Score": ["MDD_Score", "Downside_Score", "Calmar_Score"],
        "Alpha_Quality_Score": ["Alpha_Score", "Tstat_Score", "Rsquared_Score"],
        "Portfolio_Fit_Score": ["Corr_Score", "UpCapture_Score", "DownCapture_Score"],
    }
    for name, parts in groups.items():
        card[name] = card[parts].mean(axis=1, skipna=False)
    card["Final_Score"] = sum(card[name] * weight for name, weight in weights.items()) / total
    tiers = card["Final_Score"].apply(assign_tier)
    card["Tier"] = tiers.str[0]
    card["Quality"] = tiers.str[1]
    return card.sort_values("Final_Score", ascending=False)
