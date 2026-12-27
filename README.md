# Institutional Manager Evaluation with Factor Models

A Python framework for the question an allocator asks about every external manager: **is this skill, or factor exposure that could be bought cheaply?** It combines Fama-French attribution, risk analytics, a transparent scorecard and constrained portfolio construction, with ten ETFs standing in for manager sleeves.

> **Data status:** the source of the committed results is recorded in [`data_processed/metadata.json`](data_processed/metadata.json) and printed on every chart. When it reads `synthetic`, the figures come from random returns with known factor loadings. They test the code and are **not** the performance of the ETFs named. To produce results from real market data, see [Live data](#live-data).

## What it does

| Step | Notebook | Output |
|---|---|---|
| 1. Build and check the dataset | `01_data_ingestion` | Aligned monthly returns, factors and integrity checks |
| 2. Measure performance and risk | `02_performance_risk` | Sharpe, Sortino, drawdowns, correlations, rolling statistics |
| 3. Attribute returns | `03_factor_attribution` | Five-factor plus momentum regressions, style drift, capture ratios |
| 4. Score the strategies | `04_scorecard` | Peer-relative scorecard and tiers |
| 5. Construct portfolios | `05_portfolio_construction` | Constrained optimization with an out-of-sample test |

A Streamlit dashboard (`app.py`) presents the same analysis interactively.

## Quick start

```bash
git clone https://github.com/KRupuwu/Institutional-manager-evaluation-factor-models.git
cd Institutional-manager-evaluation-factor-models
pip install -r requirements.txt

pytest                 # run the tests
streamlit run app.py   # open the dashboard
```

### Live data

```bash
python src/build_data.py --source live
```

This downloads adjusted prices from Yahoo Finance and factors from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). To refresh the notebooks and charts as well, set `DATA_SOURCE=live` and run the notebooks in order, or start the **Refresh with live data** workflow from the Actions tab.

With live data the common sample starts in mid-2013, because QUAL launched in July 2013. It therefore excludes the Global Financial Crisis.

## Method

**Attribution**

```
R_excess = alpha + b1(Mkt-RF) + b2(SMB) + b3(HML) + b4(RMW) + b5(CMA) + b6(Mom) + error
```

Ordinary least squares on monthly excess returns, with 36-month rolling windows to detect style drift.

**Scorecard**

| Category | Weight | Metrics |
|---|---|---|
| Performance | 30% | Sharpe ratio, CAGR |
| Risk management | 25% | Maximum drawdown, downside deviation, Calmar ratio |
| Alpha quality | 25% | Alpha, signed t-statistic, R-squared |
| Portfolio fit | 20% | Correlation to SPY, up capture, down capture |

Metrics are ranked from 0 to 100 within the peer group, so a score describes standing among these strategies and is not an absolute grade. SPY is the benchmark and is not scored.

**Portfolio construction**

Long-only, fully invested, with a 25% cap per sleeve. In-sample results are shown for illustration. The walk-forward test re-estimates weights annually from the previous 60 months only, which removes look-ahead bias.

## Tests

The tests check metrics against hand calculations, confirm that the regressions recover known loadings, require the benchmark to have capture ratios of exactly 100, and verify that the walk-forward weights never use future returns.

## Limitations

- ETFs are proxies. Real manager evaluation also covers people, process, operations, terms and capacity.
- Factor alphas depend on the chosen model. US factors are a weak fit for international equity and real estate.
- Standard errors assume well-behaved residuals; no correction is applied for autocorrelation or multiple testing.
- Backtests exclude trading and transition costs.

## Structure

```
src/         config, data, generate_data, build_data, metrics, factors, scorecard, optimizer, provenance
notebooks/   five notebooks, run in order
tests/       unit tests and dashboard tests
reports/     generated charts and tables
app.py       Streamlit dashboard
```

## Author

Kudakwashe Rupuwu, [LinkedIn](https://www.linkedin.com/in/kudakwashe-rupuwu/). Released under the [MIT License](LICENSE). For education only; not investment advice.
