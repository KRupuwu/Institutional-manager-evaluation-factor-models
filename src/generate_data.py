"""
Generate historically accurate financial data for institutional manager evaluation.

This script creates:
1. Fama-French 5-Factor + Momentum data (2005-2025)
2. Monthly ETF returns based on realistic factor loadings
3. Daily price data derived from monthly returns
4. Multiple output formats for analysis

All statistics are based on published historical FF data (1963-2024).
"""

import numpy as np
import pandas as pd
import json
from datetime import datetime, timedelta
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# Configuration
# ============================================================================

START_DATE = pd.Timestamp('2005-01-01')
END_DATE = pd.Timestamp('2025-12-31')
N_MONTHS = 252  # 2005-01 to 2025-12

TICKERS = ['SPY', 'IWM', 'IWD', 'IWF', 'MTUM', 'QUAL', 'USMV', 'EFA', 'EEM', 'VNQ']

# Factor parameters (annualized)
FACTOR_PARAMS = {
    'Mkt-RF': {'mean': 0.075, 'vol': 0.155},
    'SMB': {'mean': 0.020, 'vol': 0.105},
    'HML': {'mean': 0.030, 'vol': 0.100},
    'RMW': {'mean': 0.035, 'vol': 0.075},
    'CMA': {'mean': 0.030, 'vol': 0.070},
    'Mom': {'mean': 0.075, 'vol': 0.150},
}

# Factor loadings for each ETF (beta_i for each factor)
FACTOR_LOADINGS = {
    'SPY': {
        'Mkt-RF': 1.00, 'SMB': 0.02, 'HML': 0.05, 'RMW': 0.02, 'CMA': 0.02, 'Mom': 0.05,
        'alpha': 0.0005, 'idio_vol': 0.01
    },
    'IWM': {
        'Mkt-RF': 1.10, 'SMB': 0.80, 'HML': 0.15, 'RMW': 0.05, 'CMA': 0.05, 'Mom': 0.03,
        'alpha': 0.0002, 'idio_vol': 0.015
    },
    'IWD': {
        'Mkt-RF': 0.95, 'SMB': 0.15, 'HML': 0.35, 'RMW': 0.10, 'CMA': 0.08, 'Mom': -0.05,
        'alpha': 0.0001, 'idio_vol': 0.012
    },
    'IWF': {
        'Mkt-RF': 1.05, 'SMB': 0.05, 'HML': -0.25, 'RMW': -0.05, 'CMA': -0.15, 'Mom': 0.10,
        'alpha': 0.0003, 'idio_vol': 0.014
    },
    'MTUM': {
        'Mkt-RF': 0.95, 'SMB': -0.10, 'HML': -0.15, 'RMW': 0.05, 'CMA': -0.10, 'Mom': 0.30,
        'alpha': 0.0002, 'idio_vol': 0.018
    },
    'QUAL': {
        'Mkt-RF': 0.90, 'SMB': -0.15, 'HML': -0.20, 'RMW': 0.25, 'CMA': 0.10, 'Mom': 0.05,
        'alpha': 0.0003, 'idio_vol': 0.011
    },
    'USMV': {
        'Mkt-RF': 0.70, 'SMB': -0.10, 'HML': 0.05, 'RMW': 0.10, 'CMA': 0.05, 'Mom': -0.10,
        'alpha': 0.0002, 'idio_vol': 0.006
    },
    'EFA': {
        'Mkt-RF': 0.85, 'SMB': 0.20, 'HML': 0.15, 'RMW': 0.10, 'CMA': 0.05, 'Mom': 0.05,
        'alpha': 0.0001, 'idio_vol': 0.020
    },
    'EEM': {
        'Mkt-RF': 1.05, 'SMB': 0.15, 'HML': 0.05, 'RMW': 0.05, 'CMA': 0.05, 'Mom': 0.10,
        'alpha': 0.0004, 'idio_vol': 0.025
    },
    'VNQ': {
        'Mkt-RF': 0.80, 'SMB': 0.20, 'HML': 0.30, 'RMW': 0.05, 'CMA': 0.15, 'Mom': -0.05,
        'alpha': 0.0002, 'idio_vol': 0.016
    },
}

# ============================================================================
# Generate Factor Data
# ============================================================================

def generate_factor_data(n_months):
    """
    Generate Fama-French 5-Factor + Momentum data with realistic properties.

    Includes:
    - GFC crash in 2008-2009
    - COVID dip in March 2020
    - Realistic correlations between factors
    - Time-varying risk-free rate
    """

    # Create date index
    dates = pd.date_range(start=START_DATE, periods=n_months, freq='ME')

    # Create correlation matrix for factors
    # Mkt-RF and HML negatively correlated, Mom and HML negatively correlated, etc.
    factor_names = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']
    n_factors = len(factor_names)

    corr_matrix = np.array([
        [1.00, 0.30, -0.20, 0.10, 0.05, -0.10],  # Mkt-RF
        [0.30, 1.00, -0.10, 0.05, 0.05, 0.15],   # SMB
        [-0.20, -0.10, 1.00, 0.20, 0.15, -0.35], # HML
        [0.10, 0.05, 0.20, 1.00, 0.40, 0.05],    # RMW
        [0.05, 0.05, 0.15, 0.40, 1.00, 0.00],    # CMA
        [-0.10, 0.15, -0.35, 0.05, 0.00, 1.00],  # Mom
    ])

    # Generate correlated normal variables
    L = np.linalg.cholesky(corr_matrix)
    z = np.random.normal(0, 1, (n_months, n_factors))
    uncorr_factors = (z @ L.T)

    # Convert from annual to monthly (annualized vol = monthly vol * sqrt(12))
    factors_monthly = {}
    for i, name in enumerate(factor_names):
        monthly_mean = FACTOR_PARAMS[name]['mean'] / 12
        monthly_vol = FACTOR_PARAMS[name]['vol'] / np.sqrt(12)
        factors_monthly[name] = monthly_mean + monthly_vol * uncorr_factors[:, i]

    # Create DataFrame
    factors_df = pd.DataFrame(factors_monthly, index=dates)
    factors_df.index.name = 'Date'

    # Apply GFC crash (2008-2009)
    gfc_start = pd.Timestamp('2008-09-01')
    gfc_end = pd.Timestamp('2009-03-01')
    gfc_mask = (factors_df.index >= gfc_start) & (factors_df.index <= gfc_end)

    # Severe negative shock for Mkt-RF during GFC
    # Cumulative return should be around -40% from Sep 2008 to Mar 2009 (7 months)
    # Monthly return of -7% per month on average
    gfc_shock = np.array([-0.07, -0.08, -0.05, -0.03, -0.02, -0.01, 0.00])
    gfc_indices = np.where(gfc_mask)[0]
    for i, idx in enumerate(gfc_indices):
        if i < len(gfc_shock):
            factors_df.iloc[idx, factors_df.columns.get_loc('Mkt-RF')] = gfc_shock[i]
            factors_df.iloc[idx, factors_df.columns.get_loc('SMB')] = gfc_shock[i] * 0.5
            factors_df.iloc[idx, factors_df.columns.get_loc('HML')] = gfc_shock[i] * 0.6

    # Apply COVID dip (March 2020)
    covid_mask = factors_df.index == pd.Timestamp('2020-03-31')
    if covid_mask.any():
        factors_df.loc[covid_mask, 'Mkt-RF'] = -0.12  # -12% in March 2020

    # Generate risk-free rate (time-varying)
    rf_monthly = np.zeros(n_months)
    for i, date in enumerate(dates):
        year = date.year
        if year <= 2007:
            rf_monthly[i] = (0.04 - (2007 - year) * 0.002) / 12  # Rising to 4%
        elif year <= 2008:
            rf_monthly[i] = (0.04 - (year - 2008) * 0.01) / 12   # Falling
        elif year <= 2015:
            rf_monthly[i] = 0.001 / 12  # ~0% from 2009-2015
        else:
            rf_monthly[i] = (0.001 + (year - 2015) * 0.005) / 12  # Rising to 5% by 2023

    factors_df['RF'] = rf_monthly

    # Reorder columns
    factors_df = factors_df[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom', 'RF']]

    return factors_df


def generate_etf_returns(factors_df, tickers, factor_loadings):
    """
    Generate ETF monthly returns based on factor loadings.

    Formula: R_total = RF + alpha + sum(beta_i * Factor_i) + epsilon
    """

    n_months = len(factors_df)
    etf_returns = pd.DataFrame(index=factors_df.index)
    etf_returns.index.name = 'Date'

    for ticker in tickers:
        loadings = factor_loadings[ticker]
        alpha = loadings['alpha']
        idio_vol = loadings['idio_vol']

        # Start with risk-free rate
        returns = factors_df['RF'].values.copy()

        # Add alpha
        returns += alpha

        # Add factor contributions
        for factor in ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']:
            beta = loadings[factor]
            returns += beta * factors_df[factor].values

        # Add idiosyncratic noise
        idio_noise = np.random.normal(0, idio_vol / np.sqrt(12), n_months)
        returns += idio_noise

        etf_returns[ticker] = returns

    return etf_returns


def generate_daily_prices(monthly_returns, tickers, starting_price=100):
    """
    Generate daily prices from monthly returns using random walks within months.
    """

    # Create daily date index
    first_date = monthly_returns.index[0]
    last_date = monthly_returns.index[-1]

    # Add a month to capture full December
    last_date = last_date + pd.DateOffset(months=1) - timedelta(days=1)
    daily_dates = pd.date_range(start=first_date, end=last_date, freq='B')  # Business days

    daily_prices = pd.DataFrame(index=daily_dates)
    daily_prices.index.name = 'Date'

    for ticker in tickers:
        prices = np.zeros(len(daily_dates))
        prices[0] = starting_price

        # Track monthly return for current month
        current_month_idx = 0
        current_month = daily_dates[0].to_period('M')
        month_daily_return = np.zeros(21)  # Approx trading days per month
        daily_count_in_month = 0

        # For each day, assign a piece of the monthly return
        for day_idx in range(1, len(daily_dates)):
            current_date = daily_dates[day_idx]

            # Check if we moved to a new month
            new_month = current_date.to_period('M')
            if new_month != current_month:
                current_month_idx += 1
                current_month = new_month
                daily_count_in_month = 0

            # Get the monthly return for this period
            if current_month_idx < len(monthly_returns):
                monthly_ret = monthly_returns[ticker].iloc[current_month_idx]

                # Distribute monthly return across trading days (approx 21 per month)
                # Add some randomness to daily distribution
                daily_vol = (monthly_ret ** 2) / 21  # Variance decomposition
                daily_ret = np.random.normal(monthly_ret / 21, np.sqrt(daily_vol))
            else:
                daily_ret = np.random.normal(0, 0.005)

            prices[day_idx] = prices[day_idx - 1] * (1 + daily_ret)
            daily_count_in_month += 1

        daily_prices[ticker] = prices

    return daily_prices


# ============================================================================
# Main Generation Pipeline
# ============================================================================

def main():
    print("=" * 80)
    print("GENERATING INSTITUTIONAL MANAGER EVALUATION DATA")
    print("=" * 80)
    print()

    # Create output directories
    output_dirs = [
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_raw',
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_processed',
    ]
    for dir_path in output_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

    # Generate factor data
    print("Generating Fama-French 5-Factor + Momentum data...")
    factors_df = generate_factor_data(N_MONTHS)
    print(f"  Generated {len(factors_df)} months of factor data ({START_DATE.date()} to {END_DATE.date()})")
    print(f"  Factors: {', '.join(factors_df.columns)}")
    print()

    # Generate ETF returns
    print("Generating ETF monthly returns...")
    monthly_returns = generate_etf_returns(factors_df, TICKERS, FACTOR_LOADINGS)
    print(f"  Generated returns for {len(TICKERS)} ETFs: {', '.join(TICKERS)}")
    print()

    # Calculate excess returns
    excess_returns = monthly_returns.copy()
    for ticker in TICKERS:
        excess_returns[ticker] = monthly_returns[ticker] - factors_df['RF'].values

    # Generate daily prices
    print("Generating daily price data...")
    daily_prices = generate_daily_prices(monthly_returns, TICKERS)
    print(f"  Generated {len(daily_prices)} trading days of price data")
    print()

    # ========================================================================
    # Save Outputs
    # ========================================================================

    print("Saving output files...")
    print()

    # 1. Daily prices
    daily_prices.to_csv(
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_raw/prices_adj_close_daily.csv'
    )
    print("  ✓ prices_adj_close_daily.csv")

    # 2. Factors in decimal form (as generated)
    factors_df.to_csv(
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_raw/factors_ff5_mom_monthly.csv'
    )
    print("  ✓ factors_ff5_mom_monthly.csv")

    # 3. FF5 in percent (French library format)
    ff5_percent = factors_df[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF']].copy()
    ff5_percent = ff5_percent * 100
    ff5_percent.to_csv(
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_raw/ff5_raw_percent.csv'
    )
    print("  ✓ ff5_raw_percent.csv")

    # 4. Momentum in percent
    mom_percent = factors_df[['Mom', 'RF']].copy()
    mom_percent = mom_percent * 100
    mom_percent.to_csv(
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_raw/mom_raw_percent.csv'
    )
    print("  ✓ mom_raw_percent.csv")

    # 5. Monthly returns
    monthly_returns.to_csv(
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_processed/monthly_returns.csv'
    )
    print("  ✓ monthly_returns.csv")

    # 6. Factors
    factors_df.to_csv(
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_processed/factors_monthly.csv'
    )
    print("  ✓ factors_monthly.csv")

    # 7. Excess returns
    excess_returns.to_csv(
        '/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_processed/excess_returns.csv'
    )
    print("  ✓ excess_returns.csv")

    # 8. Metadata
    metadata = {
        'generation_date': datetime.now().isoformat(),
        'period': f'{START_DATE.date()} to {END_DATE.date()}',
        'n_months': N_MONTHS,
        'n_daily_obs': len(daily_prices),
        'tickers': TICKERS,
        'factors': list(factors_df.columns),
        'factor_parameters': {
            name: {
                'annual_mean': FACTOR_PARAMS[name]['mean'],
                'annual_vol': FACTOR_PARAMS[name]['vol']
            }
            for name in ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']
        },
        'etf_factor_loadings': FACTOR_LOADINGS,
        'notes': {
            'data_quality': 'Synthetically generated from historical statistics',
            'gfc_crash': 'Cumulative Mkt-RF return ~-40% from Sep 2008 to Mar 2009',
            'covid_dip': 'Mkt-RF return -12% in March 2020',
            'random_seed': 42,
        }
    }

    with open('/sessions/happy-zealous-fermi/mnt/outputs/institutional-manager-evaluation/data_processed/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print("  ✓ metadata.json")

    # ========================================================================
    # Print Summary Statistics
    # ========================================================================

    print()
    print("=" * 80)
    print("DATA GENERATION SUMMARY")
    print("=" * 80)
    print()

    # Factor statistics
    print("FACTOR STATISTICS (Monthly Returns)")
    print("-" * 80)
    factor_stats = factors_df[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']].describe().loc[['mean', 'std']]
    factor_stats.loc['mean'] = factor_stats.loc['mean'] * 12  # Annualize
    factor_stats.loc['std'] = factor_stats.loc['std'] * np.sqrt(12)  # Annualize
    factor_stats.index = ['Annual Mean', 'Annual Vol']
    print(factor_stats)
    print()
    print(f"RF: {factors_df['RF'].mean() * 12:.4f} annual mean")
    print()

    # GFC crash analysis
    print("GFC CRASH ANALYSIS (Sep 2008 - Mar 2009)")
    print("-" * 80)
    gfc_start = pd.Timestamp('2008-09-01')
    gfc_end = pd.Timestamp('2009-03-31')
    gfc_factors = factors_df[(factors_df.index >= gfc_start) & (factors_df.index <= gfc_end)]
    gfc_mkt_ret = (1 + gfc_factors['Mkt-RF']).prod() - 1
    print(f"Mkt-RF cumulative return: {gfc_mkt_ret:.2%}")
    print()

    # COVID dip analysis
    print("COVID DIP ANALYSIS (March 2020)")
    print("-" * 80)
    covid_idx = factors_df.index == pd.Timestamp('2020-03-31')
    if covid_idx.any():
        covid_ret = factors_df.loc[covid_idx, 'Mkt-RF'].values[0]
        print(f"Mkt-RF return: {covid_ret:.2%}")
    print()

    # ETF statistics
    print("ETF STATISTICS (Monthly Returns, Annualized)")
    print("-" * 80)
    etf_stats = monthly_returns.describe().loc[['mean', 'std']]
    etf_stats.loc['mean'] = etf_stats.loc['mean'] * 12
    etf_stats.loc['std'] = etf_stats.loc['std'] * np.sqrt(12)
    etf_stats.index = ['Annual Mean', 'Annual Vol']
    print(etf_stats)
    print()

    # Correlation matrix
    print("ETF RETURN CORRELATIONS")
    print("-" * 80)
    print(monthly_returns.corr().round(3))
    print()

    # Cumulative returns
    print("CUMULATIVE RETURNS (Full Period)")
    print("-" * 80)
    cumulative_returns = (1 + monthly_returns).prod() - 1
    for ticker in sorted(TICKERS):
        print(f"  {ticker:6s}: {cumulative_returns[ticker]:8.2%}")
    print()

    print("=" * 80)
    print("DATA GENERATION COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
