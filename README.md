# Institutional Manager Evaluation and Portfolio Fit using Factor Models

A comprehensive, institutional-grade framework for evaluating external investment managers using Fama-French factor attribution, risk analytics, and portfolio optimization. Built to demonstrate the exact analytical workflow used by pension funds, endowments, and foundations to make manager selection and allocation decisions.

## Project Overview

This project implements a repeatable **manager monitoring and evaluation framework** that:

1. **Pulls and processes** monthly returns for investable strategies (ETF proxies for manager sleeves)
2. **Runs Fama-French 5-Factor + Momentum regressions** to decompose returns into systematic factor exposure (beta) vs. manager skill (alpha)
3. **Computes institutional-grade risk and performance metrics** (Sharpe, Sortino, drawdowns, rolling statistics)
4. **Scores managers on a transparent rubric** mirroring pension fund due diligence frameworks
5. **Constructs optimized portfolios** with realistic institutional constraints

This maps directly to the core responsibilities listed in institutional investment roles: manager research, due diligence, performance attribution, risk monitoring, and portfolio construction.

## Strategy Universe

The framework analyzes 10 public market strategy sleeves, representing the types of allocation decisions an institutional CIO makes:

| Ticker | Strategy | Role |
|--------|----------|------|
| SPY | US Large Blend (S&P 500) | Core equity / benchmark |
| IWM | US Small Cap (Russell 2000) | Small-cap premium |
| IWD | US Value (Russell 1000 Value) | Value factor tilt |
| IWF | US Growth (Russell 1000 Growth) | Growth factor tilt |
| MTUM | US Momentum (MSCI USA Momentum) | Momentum factor |
| QUAL | US Quality (MSCI USA Quality) | Profitability factor |
| USMV | US Min Volatility (MSCI USA Min Vol) | Defensive / low-vol |
| EFA | Developed ex-US (MSCI EAFE) | International diversification |
| EEM | Emerging Markets (MSCI EM) | EM exposure |
| VNQ | US REITs (Vanguard Real Estate) | Real assets proxy |

## Data Sources

- **Factor Data**: Fama-French 5 Factors (Mkt-RF, SMB, HML, RMW, CMA) + Momentum from the Kenneth R. French Data Library
- **Strategy Returns**: Monthly ETF returns via Yahoo Finance (yfinance)
- **Period**: January 2005 to December 2025 (250+ months covering GFC and COVID)

## Repository Structure

```
institutional-manager-evaluation/
|
|-- data_raw/                   # Raw downloaded data (prices, factors)
|-- data_processed/             # Cleaned, aligned analysis-ready data
|-- notebooks/
|   |-- 01_data_ingestion.ipynb       # Data download, cleaning, alignment
|   |-- 02_performance_risk.ipynb     # Performance metrics & risk analytics
|   |-- 03_factor_attribution.ipynb   # FF6 regressions & style drift
|   |-- 04_scorecard.ipynb            # Institutional manager scorecard
|   |-- 05_portfolio_construction.ipynb # Optimization & backtesting
|-- src/
|   |-- data.py                 # Data ingestion utilities
|   |-- metrics.py              # Performance & risk measurement
|   |-- factors.py              # Factor regression & attribution
|   |-- optimizer.py            # Portfolio optimization
|   |-- generate_data.py        # Data generation (offline mode)
|-- reports/                    # Charts, tables, and output files
|-- requirements.txt
|-- README.md
```

## Methodology

### Factor Attribution Model

The core analytical framework is the **Fama-French 5-Factor Model + Momentum**:

```
R_excess = alpha + b1*(Mkt-RF) + b2*SMB + b3*HML + b4*RMW + b5*CMA + b6*Mom + epsilon
```

- **Alpha**: Manager skill after controlling for all known systematic risk factors
- **Factor Betas**: Exposure to each risk premium (what you are actually paying for)
- **R-squared**: How much of returns is explained by common factors vs. idiosyncratic skill
- **Rolling Betas**: 36-month rolling windows to detect style drift over time

### Manager Scorecard

A structured 100-point evaluation framework across four categories:

- **Performance (30 pts)**: CAGR, Sharpe ratio, hit rate
- **Risk Management (25 pts)**: Max drawdown, downside deviation, Calmar ratio
- **Alpha Quality (25 pts)**: Alpha magnitude, statistical significance, R-squared
- **Portfolio Fit (20 pts)**: Correlation benefit, up/down market capture ratios

### Portfolio Construction

Mean-variance optimization with institutional constraints:
- Long-only (no shorting external managers)
- Maximum 25% concentration per sleeve
- Full investment (weights sum to 100%)
- Compared to equal-weight and benchmark baselines

## Key Outputs

Each notebook produces publication-ready charts and tables saved to `reports/`:

- Cumulative return charts (log scale)
- Risk-return scatter plots
- Drawdown time series with crisis period analysis
- Correlation heatmaps
- Factor attribution summary tables
- Rolling beta (style drift) charts
- Up/down market capture analysis
- Scorecard dashboards and heatmaps
- Efficient frontier with optimal portfolios
- Backtest comparisons across portfolio strategies

## How to Run

### Prerequisites
```bash
pip install -r requirements.txt
```

### Execution
Run the notebooks in order (each builds on the previous):

```bash
# With internet access (live data):
# Set USE_LIVE_DATA = True in Notebook 01

# Without internet (pre-generated data):
cd src && python generate_data.py
```

Then open and run each notebook sequentially in Jupyter.

## Technical Stack

- **Python 3.10+**
- **pandas / numpy**: Data manipulation and numerical computation
- **yfinance**: ETF price data (live mode)
- **pandas-datareader**: Fama-French factor data (live mode)
- **statsmodels**: OLS regression for factor attribution
- **scipy**: Portfolio optimization (SLSQP)
- **matplotlib / seaborn**: Publication-quality visualizations

## Skills Demonstrated

This project demonstrates competencies directly aligned with institutional investment analyst roles:

- **Manager Research & Due Diligence**: Systematic evaluation framework with transparent scoring
- **Performance Attribution**: Factor-based decomposition of returns into beta vs. alpha
- **Risk Analytics**: Drawdowns, rolling statistics, tail risk, correlation analysis
- **Portfolio Construction**: Constrained optimization with institutional governance standards
- **Quantitative Analysis**: OLS regression, statistical significance testing, time-series analysis
- **Python Research Workflows**: Modular code, reproducible analysis, automated reporting

## License

This project is for educational and demonstration purposes.

## Author

Kudakwashe Rupuwu
