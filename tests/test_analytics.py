import numpy as np
import pandas as pd
import pytest

import data
import generate_data
import metrics
import optimizer
from config import BENCHMARK, FACTOR_COLS, TICKERS
from factors import rolling_factor_betas, run_factor_regression, up_down_market_analysis
from scorecard import build_scorecard, percentile_score


def series(values):
    return pd.Series(values, index=pd.date_range("2020-01-31", periods=len(values), freq="ME"), dtype=float)


# Metrics, against hand calculations
def test_cagr_and_drawdown():
    assert metrics.cagr(series([0.01] * 12)) == pytest.approx(1.01 ** 12 - 1)
    assert metrics.max_drawdown(series([0.10, -0.50, 0.20])) == pytest.approx(-0.50)


def test_sharpe_uses_arithmetic_excess_return():
    r = series([0.02, 0.00, 0.04, -0.02])
    rf = series([0.001] * 4)
    expected = (0.01 - 0.001) * 12 / (np.std([0.02, 0.00, 0.04, -0.02], ddof=1) * np.sqrt(12))
    assert metrics.sharpe_ratio(r, rf) == pytest.approx(expected)


def test_downside_deviation_counts_all_months():
    # Two equal losses: a standard deviation of losses alone would give zero.
    r = series([0.03, -0.02, 0.01, -0.02])
    assert metrics.downside_deviation(r) == pytest.approx(np.sqrt(2 * 0.02 ** 2 / 4) * np.sqrt(12))


# Factor model
@pytest.mark.parametrize("ticker", TICKERS)
def test_regression_recovers_true_loadings(dataset, ticker):
    returns, factors = dataset
    model = run_factor_regression(returns[ticker] - factors["RF"], factors)
    truth, alpha, _ = generate_data.TRUE_LOADINGS[ticker]
    tolerance = 4 * model.bse  # four standard errors
    assert (np.abs(model.params[FACTOR_COLS] - truth) < tolerance[FACTOR_COLS]).all()
    assert abs(model.params["const"] - alpha) < tolerance["const"]


def test_rolling_betas_end_on_the_last_month(dataset):
    returns, factors = dataset
    rolling = rolling_factor_betas(returns["IWD"] - factors["RF"], factors, window=36)
    assert rolling.index[-1] == returns.index[-1]
    assert len(rolling) == len(returns) - 36 + 1


# Capture ratios
def test_benchmark_captures_exactly_100(dataset):
    market = dataset[0][BENCHMARK]
    result = up_down_market_analysis(market, market)
    assert result["Up Capture (%)"] == pytest.approx(100)
    assert result["Down Capture (%)"] == pytest.approx(100)


def test_half_exposure_captures_50():
    market = series([0.04, -0.02, 0.02, -0.06])
    result = up_down_market_analysis(market / 2, market)
    assert result["Up Capture (%)"] == pytest.approx(50)
    assert result["Down Capture (%)"] == pytest.approx(50)


# Scorecard
def test_percentile_score_range():
    assert percentile_score(pd.Series([1, 2, 3])).tolist() == [0, 50, 100]
    assert percentile_score(pd.Series([1, 2, 3]), higher_is_better=False).tolist() == [100, 50, 0]


def test_scorecard_direction_and_completeness(dataset):
    card = build_scorecard(*dataset)
    assert BENCHMARK not in card.index
    assert card["Final_Score"].notna().all()
    assert card["Final_Score"].between(0, 100).all()
    assert card.loc[card["Max Drawdown (%)"].idxmax(), "MDD_Score"] == 100
    assert card.loc[card["Max Drawdown (%)"].idxmin(), "MDD_Score"] == 0
    assert card.loc[card["Alpha t-stat"].idxmin(), "Tstat_Score"] == 0


# Optimizer
def test_weights_respect_constraints(dataset):
    result = optimizer.optimize_max_sharpe(dataset[0], max_weight=0.25)
    assert result["success"]
    assert result["weights"].sum() == pytest.approx(1)
    assert result["weights"].between(-1e-8, 0.25 + 1e-8).all()


def test_walk_forward_has_no_look_ahead(dataset):
    returns, factors = dataset
    base, weights = optimizer.walk_forward_backtest(returns, factors["RF"])
    assert base.index[0] == returns.index[60]
    changed = returns.copy()
    changed.iloc[72:] = 0.5  # alter everything after the first holding period
    _, altered = optimizer.walk_forward_backtest(changed, factors["RF"])
    pd.testing.assert_series_equal(weights.iloc[0], altered.iloc[0])


# Live data parsing, without network access
FRENCH_SAMPLE = (
    "This file was created using the 202601 CRSP database.\r\n\r\n"
    ",Mkt-RF,SMB,HML,RF\r\n"
    "202001,  -0.11,  -3.13,  -6.25,   0.13\r\n"
    "202002,  -8.13, -99.99,  -3.81,   0.12\r\n\r\n"
    " Annual Factors: January-December \r\n"
    ",Mkt-RF,SMB,HML,RF\r\n"
    "  2020,  23.66,  13.17, -46.56,   0.45\r\n"
)


def test_french_parser():
    frame = data.parse_french_csv(FRENCH_SAMPLE)
    assert list(frame.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(frame) == 2  # the annual block is excluded
    assert frame.index[1] == pd.Timestamp("2020-02-29")
    assert frame.loc["2020-02-29", "Mkt-RF"] == pytest.approx(-0.0813)
    assert np.isnan(frame.loc["2020-02-29", "SMB"])


def test_incomplete_month_is_dropped():
    days = pd.bdate_range("2024-01-01", "2024-03-14")
    prices = pd.DataFrame({"X": np.linspace(100, 110, len(days))}, index=days)
    assert data.to_monthly_returns(prices).index.tolist() == [pd.Timestamp("2024-02-29")]
