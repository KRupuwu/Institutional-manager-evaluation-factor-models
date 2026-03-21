"""
Institutional Manager Evaluation Dashboard
==========================================
Interactive Streamlit dashboard for exploring factor attribution,
risk analytics, manager scorecards, and portfolio construction.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import statsmodels.api as sm
from pathlib import Path
import sys
import json
import warnings

warnings.filterwarnings("ignore")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))
from metrics import (
    cagr, annualized_vol, sharpe_ratio, sortino_ratio,
    max_drawdown, drawdown_series, calmar_ratio, hit_rate,
    rolling_return, rolling_vol, rolling_sharpe, compute_summary_table
)
from factors import (
    run_factor_regression, annualize_alpha, extract_regression_summary,
    run_all_regressions, rolling_factor_betas, up_down_market_analysis,
    FACTOR_COLS
)
from optimizer import (
    optimize_max_sharpe, optimize_min_volatility,
    efficient_frontier, backtest_portfolio
)

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Institutional Manager Evaluation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .metric-card {
        background: #1e2130;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .stMetric label { font-size: 0.8rem; color: #888; }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #4da6ff;
        border-bottom: 1px solid #333;
        padding-bottom: 4px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Data Loading ─────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent / "data_processed"
RAW_DIR  = Path(__file__).parent / "data_raw"

@st.cache_data
def load_data():
    returns   = pd.read_csv(DATA_DIR / "monthly_returns.csv",  index_col=0, parse_dates=True)
    factors   = pd.read_csv(DATA_DIR / "factors_monthly.csv",  index_col=0, parse_dates=True)
    excess    = pd.read_csv(DATA_DIR / "excess_returns.csv",   index_col=0, parse_dates=True)
    with open(DATA_DIR / "metadata.json") as f:
        meta  = json.load(f)

    # Standardise index
    for df in [returns, factors, excess]:
        df.index = df.index.to_period("M").to_timestamp("M")

    return returns, factors, excess, meta

returns_df, factors_df, excess_df, meta = load_data()

STRATEGY_NAMES = meta.get("strategy_names", {t: t for t in returns_df.columns})
TICKERS        = list(returns_df.columns)
rf             = factors_df["RF"]
FACTOR_DISPLAY = {
    "Mkt-RF": "Market (Mkt-RF)",
    "SMB":    "Size (SMB)",
    "HML":    "Value (HML)",
    "RMW":    "Profitability (RMW)",
    "CMA":    "Investment (CMA)",
    "Mom":    "Momentum (Mom)",
}
AVAILABLE_FACTORS = [f for f in FACTOR_COLS if f in factors_df.columns]

# colour palette (one per ticker)
COLORS = px.colors.qualitative.Plotly

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bar-chart.png", width=60)
    st.title("Manager Evaluation")
    st.caption("Institutional-grade factor analytics")
    st.divider()

    page = st.radio(
        "Navigate",
        ["🏠 Overview",
         "📈 Performance & Risk",
         "🔬 Factor Attribution",
         "🏆 Manager Scorecard",
         "⚙️ Portfolio Builder"],
        label_visibility="collapsed"
    )

    st.divider()

    # Global date filter
    all_dates = returns_df.index
    min_date  = all_dates.min().to_pydatetime()
    max_date  = all_dates.max().to_pydatetime()

    date_range = st.slider(
        "Date Range",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
        format="YYYY-MM"
    )

    start_dt = pd.Timestamp(date_range[0]).to_period("M").to_timestamp("M")
    end_dt   = pd.Timestamp(date_range[1]).to_period("M").to_timestamp("M")

    rets = returns_df.loc[start_dt:end_dt]
    facs = factors_df.loc[start_dt:end_dt]
    exc  = excess_df.loc[start_dt:end_dt]
    rf_  = facs["RF"]

    st.caption(f"{len(rets)} months  ·  {rets.index[0].strftime('%b %Y')} – {rets.index[-1].strftime('%b %Y')}")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.title("Institutional Manager Evaluation Framework")
    st.markdown(
        "A systematic, factor-based framework for evaluating external investment managers — "
        "the same workflow used by pension funds, endowments, and foundations."
    )

    # Top KPIs
    spy = rets["SPY"]
    cols = st.columns(5)
    kpis = [
        ("Strategies",      f"{len(TICKERS)}",                             "Sleeves monitored"),
        ("Period",          f"{len(rets)} months",                         "Analysis window"),
        ("SPY CAGR",        f"{cagr(spy):.1%}",                           "Benchmark return"),
        ("SPY Sharpe",      f"{sharpe_ratio(spy, rf_):.2f}",              "Risk-adjusted"),
        ("SPY Max DD",      f"{max_drawdown(spy):.1%}",                   "Worst drawdown"),
    ]
    for col, (label, value, caption) in zip(cols, kpis):
        col.metric(label, value, caption)

    st.divider()

    # Cumulative returns
    st.subheader("Cumulative Returns")
    cum = (1 + rets).cumprod()
    fig = go.Figure()
    for i, col in enumerate(cum.columns):
        fig.add_trace(go.Scatter(
            x=cum.index, y=cum[col],
            name=f"{col} – {STRATEGY_NAMES.get(col, col)}",
            line=dict(color=COLORS[i % len(COLORS)], width=1.5)
        ))
    fig.update_layout(
        yaxis_type="log", height=420,
        yaxis_title="Growth of $1 (log scale)",
        xaxis_title="",
        legend=dict(orientation="h", y=-0.25, font_size=11),
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Quick stats table
    st.subheader("Quick Performance Summary")
    summary = compute_summary_table(rets, rf_)
    summary.index = [f"{t} – {STRATEGY_NAMES.get(t, t)}" for t in summary.index]
    st.dataframe(summary.style.background_gradient(subset=["Sharpe", "CAGR (%)"], cmap="RdYlGn"),
                 use_container_width=True)

    st.divider()
    st.markdown(
        "**How to use this dashboard:**  \n"
        "Use the sidebar to navigate between sections. "
        "The date slider at the bottom of the sidebar filters all charts globally. "
        "Start with **Factor Attribution** to understand how much of each strategy's "
        "returns comes from factor exposure vs. genuine skill."
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: PERFORMANCE & RISK
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Performance & Risk":
    st.title("Performance & Risk Analytics")

    selected = st.multiselect(
        "Select strategies to display",
        TICKERS,
        default=TICKERS,
        format_func=lambda t: f"{t} – {STRATEGY_NAMES.get(t, t)}"
    )
    if not selected:
        st.warning("Select at least one strategy.")
        st.stop()

    rets_sel = rets[selected]

    # ── Risk-Return Scatter ────────────────────────────────────────────────
    st.subheader("Risk / Return Scatter")
    ann_rets = [cagr(rets_sel[t]) for t in selected]
    ann_vols = [annualized_vol(rets_sel[t]) for t in selected]
    sharpes  = [sharpe_ratio(rets_sel[t], rf_) for t in selected]

    fig = go.Figure()
    for i, t in enumerate(selected):
        fig.add_trace(go.Scatter(
            x=[ann_vols[i]], y=[ann_rets[i]],
            mode="markers+text",
            text=[t],
            textposition="top center",
            marker=dict(size=14, color=COLORS[i % len(COLORS)]),
            name=t,
            hovertemplate=(
                f"<b>{t}</b><br>"
                f"Return: {ann_rets[i]:.1%}<br>"
                f"Vol: {ann_vols[i]:.1%}<br>"
                f"Sharpe: {sharpes[i]:.2f}<extra></extra>"
            )
        ))
    fig.update_layout(
        xaxis_title="Annualised Volatility", yaxis_title="Annualised Return",
        height=420, showlegend=False,
        xaxis_tickformat=".0%", yaxis_tickformat=".0%",
        margin=dict(l=0, r=0, t=10, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Drawdown Analysis ─────────────────────────────────────────────────
    st.subheader("Drawdown Analysis")
    fig = go.Figure()
    for i, t in enumerate(selected):
        dd = drawdown_series(rets_sel[t])
        fig.add_trace(go.Scatter(
            x=dd.index, y=dd.values,
            name=t, fill="tozeroy",
            line=dict(color=COLORS[i % len(COLORS)], width=1),
            opacity=0.6
        ))
    fig.update_layout(
        yaxis_tickformat=".0%", height=380,
        yaxis_title="Drawdown", xaxis_title="",
        legend=dict(orientation="h", y=-0.25),
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Rolling Stats ──────────────────────────────────────────────────────
    st.subheader("Rolling 12-Month Return")
    window = st.slider("Rolling window (months)", 6, 36, 12, key="roll_window")
    fig = go.Figure()
    for i, t in enumerate(selected):
        roll = rolling_return(rets_sel[t], window)
        fig.add_trace(go.Scatter(
            x=roll.index, y=roll.values,
            name=t, line=dict(color=COLORS[i % len(COLORS)], width=1.5)
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.4)
    fig.update_layout(
        yaxis_tickformat=".0%", height=350,
        yaxis_title=f"Rolling {window}M Return",
        legend=dict(orientation="h", y=-0.25),
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Correlation Heatmap ────────────────────────────────────────────────
    st.subheader("Correlation Matrix")
    corr = rets_sel.corr().round(2)
    fig = px.imshow(
        corr, text_auto=True, color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto", height=420
    )
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    # ── Summary Table ──────────────────────────────────────────────────────
    st.subheader("Full Statistics Table")
    summary = compute_summary_table(rets_sel, rf_)
    st.dataframe(summary.style.background_gradient(subset=["Sharpe", "CAGR (%)"], cmap="RdYlGn"),
                 use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: FACTOR ATTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔬 Factor Attribution":
    st.title("Factor Attribution")
    st.markdown(
        "Decompose each strategy's returns into **systematic factor exposure (beta)** "
        "vs **manager skill (alpha)** using the Fama-French 5-Factor + Momentum model."
    )

    tab1, tab2, tab3 = st.tabs(["Single Strategy Deep Dive", "Full Attribution Table", "Style Drift (Rolling Betas)"])

    # ── Tab 1: Single strategy ────────────────────────────────────────────
    with tab1:
        ticker = st.selectbox(
            "Select strategy",
            TICKERS,
            format_func=lambda t: f"{t} – {STRATEGY_NAMES.get(t, t)}"
        )
        factors_sel = st.multiselect(
            "Factors to include",
            AVAILABLE_FACTORS,
            default=AVAILABLE_FACTORS,
            format_func=lambda f: FACTOR_DISPLAY.get(f, f)
        )

        if len(factors_sel) == 0:
            st.warning("Select at least one factor.")
            st.stop()

        model = run_factor_regression(exc[ticker].dropna(), facs, factors_sel)
        summary_dict = extract_regression_summary(model, name=ticker)

        # KPI row
        alpha_ann = summary_dict["Alpha (annual, %)"]
        t_alpha   = summary_dict["Alpha t-stat"]
        r2        = summary_dict["R-squared"]
        mkt_beta  = summary_dict.get("Beta_Mkt-RF", np.nan)

        cols = st.columns(4)
        cols[0].metric("Alpha (annualised)", f"{alpha_ann:.2f}%",
                       "↑ Skill" if alpha_ann > 0 else "↓ Drag")
        cols[1].metric("Alpha t-stat",       f"{t_alpha:.2f}",
                       "Significant" if abs(t_alpha) > 2 else "Not significant")
        cols[2].metric("R-squared",           f"{r2:.2%}",
                       "Factor-driven" if r2 > 0.85 else "More idiosyncratic")
        cols[3].metric("Market Beta",          f"{mkt_beta:.2f}",
                       "vs benchmark")

        st.divider()

        # Factor betas bar chart
        st.subheader("Factor Exposures (Beta Coefficients)")
        beta_vals  = [summary_dict.get(f"Beta_{f}", np.nan) for f in factors_sel]
        tstat_vals = [summary_dict.get(f"t_{f}", np.nan)    for f in factors_sel]
        bar_colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in beta_vals]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=[FACTOR_DISPLAY.get(f, f) for f in factors_sel],
            y=beta_vals,
            marker_color=bar_colors,
            text=[f"t={t:.2f}" for t in tstat_vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Beta: %{y:.3f}<extra></extra>"
        ))
        fig.add_hline(y=0, line_dash="solid", line_color="white", opacity=0.3)
        fig.update_layout(
            height=350, yaxis_title="Beta",
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("📖 How to interpret these betas"):
            st.markdown("""
**Each beta shows how much of the strategy's returns comes from exposure to a known risk factor.**

- **Mkt-RF > 1.0**: More market risk than the index (leveraged equity exposure)
- **SMB > 0**: Tilted toward small-cap stocks
- **HML > 0**: Value tilt (cheap stocks); **HML < 0** = growth tilt
- **RMW > 0**: Holds more profitable companies
- **CMA > 0**: Holds conservative (low-investment) companies
- **Mom > 0**: Momentum tilt (recent winners)

**The t-stat tells you if the beta is statistically meaningful.**
A t-stat above 2 (or below -2) means the exposure is unlikely to be random noise.

**Key institutional insight**: If R-squared is above 0.90 and alpha is small,
the strategy is essentially delivering factor beta you could replicate with cheap index funds.
The question then becomes: is the fee justified?
""")

        # Regression summary table
        st.subheader("Full Regression Output")
        params = model.params
        tvals  = model.tvalues
        pvals  = model.pvalues
        conf   = model.conf_int()
        reg_df = pd.DataFrame({
            "Coefficient":  params,
            "Std Error":    model.bse,
            "t-statistic":  tvals,
            "p-value":      pvals,
            "CI Lower":     conf[0],
            "CI Upper":     conf[1],
        }).round(4)
        reg_df.index = ["Alpha (monthly)"] + [FACTOR_DISPLAY.get(f, f) for f in factors_sel]
        st.dataframe(reg_df.style.background_gradient(subset=["t-statistic"], cmap="RdYlGn"),
                     use_container_width=True)

        st.caption(f"R² = {r2:.4f} | Adj. R² = {model.rsquared_adj:.4f} | N = {int(model.nobs)} months")

    # ── Tab 2: Full attribution table ─────────────────────────────────────
    with tab2:
        st.subheader("Attribution Summary — All Strategies")
        attr = run_all_regressions(exc, facs, AVAILABLE_FACTORS)

        # Select columns to show
        display_cols = (
            ["Alpha (annual, %)", "Alpha t-stat", "R-squared"] +
            [f"Beta_{f}" for f in AVAILABLE_FACTORS if f"Beta_{f}" in attr.columns]
        )
        attr_display = attr[display_cols].copy()
        attr_display.index = [f"{t} – {STRATEGY_NAMES.get(t, t)}" for t in attr_display.index]
        attr_display.columns = (
            ["Alpha (ann. %)", "Alpha t-stat", "R²"] +
            [FACTOR_DISPLAY.get(f, f) for f in AVAILABLE_FACTORS if f"Beta_{f}" in attr.columns]
        )

        st.dataframe(
            attr_display.round(3)
            .style.background_gradient(subset=["Alpha (ann. %)"], cmap="RdYlGn")
            .background_gradient(subset=["R²"], cmap="Blues"),
            use_container_width=True
        )

        with st.expander("📖 How to read this table"):
            st.markdown("""
**Alpha (ann. %)**: Manager return not explained by any of the 6 factors, annualised.
Positive alpha = value added beyond factor exposure. Negative = value destroyed.

**Alpha t-stat**: Statistical confidence. Rule of thumb: |t| > 2 = meaningful signal.
Most strategies in this universe show near-zero, insignificant alpha — expected for ETFs.

**R²**: Proportion of returns explained by the factor model.
- R² > 0.90 → almost entirely factor-driven (cheap beta)
- R² < 0.70 → meaningful idiosyncratic component

**Factor Betas**: Style exposures. Compare across strategies to see which ones overlap
in their factor bets (hidden concentration risk in a multi-manager portfolio).
""")

    # ── Tab 3: Rolling betas ──────────────────────────────────────────────
    with tab3:
        st.subheader("Rolling Factor Exposures (Style Drift Detection)")
        st.markdown(
            "A manager who drifts from their stated style changes your portfolio's risk "
            "profile without authorisation. Rolling betas catch this early."
        )

        ticker_roll = st.selectbox(
            "Select strategy",
            TICKERS,
            format_func=lambda t: f"{t} – {STRATEGY_NAMES.get(t, t)}",
            key="roll_ticker"
        )
        roll_window = st.slider("Rolling window (months)", 24, 60, 36, key="roll_win")
        factor_roll = st.multiselect(
            "Factors to plot",
            AVAILABLE_FACTORS,
            default=["Mkt-RF", "HML", "Mom"],
            format_func=lambda f: FACTOR_DISPLAY.get(f, f),
            key="roll_factors"
        )

        if len(factor_roll) == 0:
            st.info("Select at least one factor.")
        else:
            roll_betas = rolling_factor_betas(
                exc[ticker_roll].dropna(), facs,
                window=roll_window, factor_cols=factor_roll
            )

            fig = go.Figure()
            for i, f in enumerate(factor_roll):
                if f in roll_betas.columns:
                    fig.add_trace(go.Scatter(
                        x=roll_betas.index,
                        y=roll_betas[f],
                        name=FACTOR_DISPLAY.get(f, f),
                        line=dict(color=COLORS[i % len(COLORS)], width=2)
                    ))
            fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.4)
            fig.update_layout(
                height=400, yaxis_title="Rolling Beta",
                title=f"{ticker_roll} – {roll_window}-Month Rolling Betas",
                legend=dict(orientation="h", y=-0.2),
                margin=dict(l=0, r=0, t=40, b=0),
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Rolling alpha
            if "Alpha" in roll_betas.columns:
                st.subheader("Rolling Alpha (annualised)")
                roll_alpha_ann = roll_betas["Alpha"].apply(
                    lambda a: (1 + a) ** 12 - 1
                )
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=roll_alpha_ann.index, y=roll_alpha_ann.values,
                    fill="tozeroy",
                    line=dict(color="#2ecc71", width=2),
                    name="Rolling Alpha"
                ))
                fig2.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
                fig2.update_layout(
                    height=280, yaxis_tickformat=".1%",
                    yaxis_title="Annualised Alpha",
                    margin=dict(l=0, r=0, t=10, b=0)
                )
                st.plotly_chart(fig2, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: MANAGER SCORECARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🏆 Manager Scorecard":
    st.title("Manager Scorecard")
    st.markdown(
        "A transparent 100-point evaluation rubric across four dimensions, "
        "mirroring institutional due diligence frameworks."
    )

    # Weights slider
    st.subheader("Scoring Weights")
    col1, col2, col3, col4 = st.columns(4)
    w_perf  = col1.slider("Performance",    0, 50, 30, key="w1")
    w_risk  = col2.slider("Risk Mgmt",      0, 50, 25, key="w2")
    w_alpha = col3.slider("Alpha Quality",  0, 50, 25, key="w3")
    w_fit   = col4.slider("Portfolio Fit",  0, 50, 20, key="w4")
    total_w = w_perf + w_risk + w_alpha + w_fit
    if total_w == 0:
        st.error("Weights must sum to more than 0.")
        st.stop()

    # ── Compute scores ────────────────────────────────────────────────────
    scores = {}
    mkt_ret = facs["Mkt-RF"]

    for t in TICKERS:
        r   = rets[t].dropna()
        ex  = exc[t].dropna()
        rf_s = rf_.reindex(r.index)

        # Performance (0-30)
        ann_r   = cagr(r)
        sh      = sharpe_ratio(r, rf_s)
        hr      = hit_rate(r)
        p_score = np.clip(
            (ann_r / 0.12) * 10 + (sh / 1.0) * 10 + (hr / 0.6) * 10,
            0, 30
        )

        # Risk (0-25)
        mdd  = max_drawdown(r)
        cal  = calmar_ratio(r)
        vol_ = annualized_vol(r)
        r_score = np.clip(
            (1 + mdd / 0.30) * 10 + (cal / 0.5) * 10 + (1 - vol_ / 0.20) * 5,
            0, 25
        )

        # Alpha quality (0-25)
        try:
            model   = run_factor_regression(ex, facs, AVAILABLE_FACTORS)
            s_dict  = extract_regression_summary(model, name=t)
            a_ann   = s_dict["Alpha (annual, %)"]
            t_stat  = s_dict["Alpha t-stat"]
            r2_val  = s_dict["R-squared"]
            a_score = np.clip(
                (a_ann / 2.0) * 10 + (abs(t_stat) / 2.0) * 10 + (1 - r2_val) * 5,
                0, 25
            )
        except Exception:
            a_score = 0.0

        # Portfolio fit (0-20)
        corr_spy = r.corr(rets["SPY"].reindex(r.index))
        ud       = up_down_market_analysis(ex, mkt_ret.reindex(ex.index).dropna())
        up_cap   = ud.get("Up Capture (%)", 100)
        dn_cap   = ud.get("Down Capture (%)", 100)
        fit_score = np.clip(
            (1 - corr_spy) * 10 + (up_cap / 100) * 5 + (1 - dn_cap / 100) * 5,
            0, 20
        )

        raw_total = p_score + r_score + a_score + fit_score
        # Rescale to 100 using actual weights
        scaled = (
            (p_score / 30)  * w_perf +
            (r_score / 25)  * w_risk +
            (a_score / 25)  * w_alpha +
            (fit_score / 20)* w_fit
        ) / (w_perf + w_risk + w_alpha + w_fit) * 100

        scores[t] = {
            "Strategy":       STRATEGY_NAMES.get(t, t),
            "Performance":    round(p_score  / 30  * w_perf,  1),
            "Risk Mgmt":      round(r_score  / 25  * w_risk,  1),
            "Alpha Quality":  round(a_score  / 25  * w_alpha, 1),
            "Portfolio Fit":  round(fit_score/ 20  * w_fit,   1),
            "Total Score":    round(scaled, 1),
        }

    sc_df = pd.DataFrame(scores).T.sort_values("Total Score", ascending=False)
    sc_df["Tier"] = sc_df["Total Score"].apply(
        lambda s: "⭐ Tier 1 – Retain" if s >= 65 else
                  "🔵 Tier 2 – Maintain" if s >= 45 else
                  "🔴 Tier 3 – Review"
    )

    # ── Tier summary ──────────────────────────────────────────────────────
    t1 = (sc_df["Tier"].str.contains("Tier 1")).sum()
    t2 = (sc_df["Tier"].str.contains("Tier 2")).sum()
    t3 = (sc_df["Tier"].str.contains("Tier 3")).sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("⭐ Tier 1 – Retain",   t1, "Score ≥ 65")
    c2.metric("🔵 Tier 2 – Maintain", t2, "45 ≤ Score < 65")
    c3.metric("🔴 Tier 3 – Review",   t3, "Score < 45")

    st.divider()

    # ── Horizontal bar chart ──────────────────────────────────────────────
    fig = go.Figure()
    cats = ["Performance", "Risk Mgmt", "Alpha Quality", "Portfolio Fit"]
    palette = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
    for i, cat in enumerate(cats):
        fig.add_trace(go.Bar(
            y=sc_df.index,
            x=sc_df[cat],
            name=cat,
            orientation="h",
            marker_color=palette[i]
        ))
    fig.update_layout(
        barmode="stack", height=420,
        xaxis_title="Score",
        legend=dict(orientation="h", y=1.05),
        margin=dict(l=0, r=0, t=10, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Scorecard table ───────────────────────────────────────────────────
    st.subheader("Full Scorecard")
    st.dataframe(
        sc_df.style.background_gradient(subset=["Total Score"], cmap="RdYlGn"),
        use_container_width=True
    )

    with st.expander("📖 Scoring Methodology"):
        st.markdown(f"""
| Dimension | Weight | What it measures |
|-----------|--------|-----------------|
| Performance | {w_perf} pts | CAGR, Sharpe ratio, hit rate |
| Risk Management | {w_risk} pts | Max drawdown, Calmar ratio, volatility |
| Alpha Quality | {w_alpha} pts | Alpha level, t-statistic, R-squared |
| Portfolio Fit | {w_fit} pts | Correlation vs benchmark, up/down capture |

**Tier thresholds** (adjust weights above to re-score dynamically):
- **Tier 1 (Retain)**: Score ≥ 65 — Consistent outperformers, well-suited to mandate
- **Tier 2 (Maintain)**: 45 ≤ Score < 65 — Acceptable, watch for improvement
- **Tier 3 (Review)**: Score < 45 — Consider replacing or renegotiating fees
""")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: PORTFOLIO BUILDER
# ─────────────────────────────────────────────────────────────────────────────
elif page == "⚙️ Portfolio Builder":
    st.title("Portfolio Construction & Optimisation")
    st.markdown(
        "Build an optimised multi-manager portfolio with institutional constraints. "
        "Adjust parameters and see the efficient frontier and backtest update in real time."
    )

    # Controls
    col1, col2, col3 = st.columns(3)
    max_w   = col1.slider("Max weight per strategy", 0.10, 0.50, 0.25, 0.05,
                           help="Concentration limit — most pension policies cap at 20-30%")
    min_w   = col2.slider("Min weight per strategy", 0.00, 0.10, 0.00, 0.01,
                           help="Minimum allocation — set > 0 to force diversification")
    obj     = col3.radio("Objective", ["Max Sharpe", "Min Volatility"], horizontal=True)

    incl    = st.multiselect(
        "Strategies to include in optimisation",
        TICKERS, default=TICKERS,
        format_func=lambda t: f"{t} – {STRATEGY_NAMES.get(t, t)}"
    )
    if len(incl) < 2:
        st.warning("Select at least 2 strategies.")
        st.stop()

    rets_opt = rets[incl]
    rf_ann   = rf_.mean() * 12

    # ── Optimise ──────────────────────────────────────────────────────────
    if obj == "Max Sharpe":
        result = optimize_max_sharpe(rets_opt, max_w, min_w, rf_ann)
    else:
        result = optimize_min_volatility(rets_opt, max_w, min_w)

    opt_w = result["weights"]

    # ── KPIs ──────────────────────────────────────────────────────────────
    st.subheader("Optimal Portfolio")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expected Return", f"{result['annual_return']:.2%}")
    c2.metric("Expected Vol",    f"{result['annual_volatility']:.2%}")
    c3.metric("Sharpe Ratio",    f"{result['sharpe']:.2f}")
    c4.metric("Converged",       "✅ Yes" if result["success"] else "⚠️ No")

    # ── Weights chart ─────────────────────────────────────────────────────
    st.subheader("Optimal Weights")
    w_display = opt_w[opt_w > 0.001].sort_values(ascending=False)
    fig = go.Figure(go.Bar(
        x=[f"{t} – {STRATEGY_NAMES.get(t,t)}" for t in w_display.index],
        y=w_display.values,
        marker_color=[COLORS[TICKERS.index(t) % len(COLORS)] for t in w_display.index],
        text=[f"{v:.1%}" for v in w_display.values],
        textposition="outside"
    ))
    fig.update_layout(
        yaxis_tickformat=".0%", height=350,
        yaxis_title="Weight", xaxis_title="",
        margin=dict(l=0, r=0, t=10, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Efficient Frontier ────────────────────────────────────────────────
    st.subheader("Efficient Frontier")
    with st.spinner("Computing frontier..."):
        frontier_df = efficient_frontier(rets_opt, n_points=40, max_weight=max_w, min_weight=min_w)

    if len(frontier_df) > 2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=frontier_df["Volatility"], y=frontier_df["Return"],
            mode="lines", name="Efficient Frontier",
            line=dict(color="#4da6ff", width=2)
        ))
        # Plot each strategy
        for i, t in enumerate(incl):
            fig.add_trace(go.Scatter(
                x=[annualized_vol(rets_opt[t])],
                y=[cagr(rets_opt[t])],
                mode="markers+text",
                text=[t], textposition="top center",
                marker=dict(size=10, color=COLORS[i % len(COLORS)]),
                name=t
            ))
        # Optimal portfolio
        fig.add_trace(go.Scatter(
            x=[result["annual_volatility"]],
            y=[result["annual_return"]],
            mode="markers",
            marker=dict(size=18, color="gold", symbol="star"),
            name="Optimal Portfolio"
        ))
        fig.update_layout(
            xaxis_title="Annualised Volatility",
            yaxis_title="Annualised Return",
            xaxis_tickformat=".0%", yaxis_tickformat=".0%",
            height=450,
            legend=dict(orientation="h", y=-0.2),
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Backtest ──────────────────────────────────────────────────────────
    st.subheader("Backtest: Optimised vs Benchmarks")

    opt_rets  = backtest_portfolio(rets_opt, opt_w)
    eq_w      = pd.Series(1 / len(incl), index=incl)
    eq_rets   = backtest_portfolio(rets_opt, eq_w)
    spy_rets  = rets["SPY"] if "SPY" in rets.columns else None

    cum_opt = (1 + opt_rets).cumprod()
    cum_eq  = (1 + eq_rets).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum_opt.index, y=cum_opt.values,
                             name=f"Optimised ({obj})",
                             line=dict(color="gold", width=2.5)))
    fig.add_trace(go.Scatter(x=cum_eq.index, y=cum_eq.values,
                             name="Equal Weight",
                             line=dict(color="#4da6ff", width=1.5, dash="dash")))
    if spy_rets is not None:
        cum_spy = (1 + spy_rets).cumprod()
        fig.add_trace(go.Scatter(x=cum_spy.index, y=cum_spy.values,
                                 name="SPY (S&P 500)",
                                 line=dict(color="#aaa", width=1.5, dash="dot")))
    fig.update_layout(
        yaxis_type="log", height=400,
        yaxis_title="Growth of $1 (log)", xaxis_title="",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Comparison stats
    st.subheader("Backtest Statistics")
    port_names   = [f"Optimised ({obj})", "Equal Weight"]
    port_returns = [opt_rets, eq_rets]
    if spy_rets is not None:
        port_names.append("SPY")
        port_returns.append(spy_rets)

    bt_rows = {}
    for name, r in zip(port_names, port_returns):
        bt_rows[name] = {
            "CAGR (%)":        round(cagr(r) * 100, 2),
            "Vol (%)":         round(annualized_vol(r) * 100, 2),
            "Sharpe":          round(sharpe_ratio(r, rf_.reindex(r.index)), 2),
            "Max Drawdown (%)":round(max_drawdown(r) * 100, 2),
            "Calmar":          round(calmar_ratio(r), 2),
        }
    bt_df = pd.DataFrame(bt_rows).T
    st.dataframe(
        bt_df.style.background_gradient(subset=["Sharpe", "CAGR (%)"], cmap="RdYlGn"),
        use_container_width=True
    )

    with st.expander("📖 How this optimisation works"):
        st.markdown("""
**Mean-Variance Optimisation** (Markowitz, 1952) finds the portfolio weights that maximise
the Sharpe ratio subject to your constraints.

**Objective:**
Maximise: (Expected Return – Risk-Free Rate) / Portfolio Volatility

**Constraints applied:**
- Long-only (no short selling external managers)
- Max weight cap per strategy (your concentration limit above)
- Min weight floor (your diversification requirement)
- Fully invested (weights sum to 100%)

**Important caveat — institutional practice:**
Mean-variance optimisation is sensitive to estimation error in expected returns.
Real pension funds typically blend the quantitative output with qualitative judgement,
and use robust estimation methods (Black-Litterman, shrinkage) to avoid extreme weights.
This is exactly the kind of nuance you would discuss in an investment committee.
""")
