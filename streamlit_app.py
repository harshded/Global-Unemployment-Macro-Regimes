"""Interactive Streamlit Dashboard for Global Unemployment & Macroeconomic Regime Analytics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import streamlit as st

from src.macro_analytics import (
    LAG_FEATURES,
    NUMERIC_COLUMNS,
    ORIGINAL_KAGGLE_BENCHMARKS,
    compute_data_quality_report,
    compute_ethical_audit,
    compute_pca_projection,
    compute_rolling_averages,
    compute_volatility_ranking,
    engineer_lag_features,
    evaluate_country_timeseries_models,
    evaluate_pooled_baseline,
    fit_economic_regimes,
    load_macro_data,
    load_uploaded_csv,
    tune_kmeans_clusters,
)


def _classify_correlation(r_val: float) -> str:
    """Classify linear correlation magnitude using standard thresholds."""
    abs_r = abs(r_val)
    if abs_r >= 0.70:
        return "strong"
    if abs_r >= 0.30:
        return "moderate"
    return "weak / negligible"


def main() -> None:
    st.set_page_config(
        page_title="Global Unemployment & Macroeconomic Regimes",
        page_icon="📊",
        layout="wide",
    )

    st.title("Global Unemployment & Macroeconomic Regime Analytics (2010–2023)")
    st.caption(
        "Macroeconomic & Financial Regime Analytics — Leak-Free Lagged Time-Series "
        "Modeling, Volatility Ranking, K-Means Regime Discovery, and Ethical Governance"
    )

    with st.expander("Quick Guide: How to Use This App & Key Concepts Explained", expanded=False):
        st.markdown(
            """
            **How to explore this dashboard:**
            - Use the **left sidebar** to choose a focus country, adjust the lag period, change time-series cross-validation folds, or tune the number of K-Means economic regimes (`k`).
            - Optionally upload your own 7-column macroeconomic CSV in the sidebar—otherwise the app runs seamlessly on the local Kaggle dataset or a reproducible synthetic fallback.

            **Key concepts in plain English:**
            - **CV% (Coefficient of Variation):** Volatility relative to the average (`Std Dev ÷ Mean × 100`), allowing fair comparisons across countries with different unemployment levels.
            - **Leak-Free Lagging:** Shifts each country's indicators separately by date so one country's data never bleeds into another country's rows.
            - **TimeSeriesSplit & Negative R²:** Always trains on past dates and tests on future dates; a negative `R²` honestly tells us a model underperforms a simple historical average.
            - **K-Means & PCA:** Groups economic periods into interpretable regimes (*Boom*, *Stable*, *Distress*) and projects 5 indicators onto a 2D map.
            """
        )

    # --- Sidebar Controls ---
    st.sidebar.header("Configuration & Controls")

    uploaded_file = st.sidebar.file_uploader(
        "Upload Custom Macroeconomic CSV",
        type=["csv"],
        help=(
            "Optional: upload a CSV containing Date, Country, Inflation Rate (%), "
            "GDP Growth Rate (%), Unemployment Rate (%), Interest Rate (%), and Stock Index Value."
        ),
    )

    default_df, default_source = load_macro_data()
    df_raw = default_df
    data_source = default_source
    upload_error_msg: str | None = None

    if uploaded_file is not None:
        try:
            df_raw = load_uploaded_csv(uploaded_file)
            data_source = "uploaded"
        except ValueError as exc:
            upload_error_msg = (
                f"Uploaded CSV could not be loaded ({exc}). "
                f"Fell back gracefully to the active `{default_source}` dataset."
            )
            df_raw = default_df
            data_source = default_source
        except Exception as exc:
            upload_error_msg = (
                f"Unexpected error reading uploaded CSV ({exc}). "
                f"Fell back gracefully to the active `{default_source}` dataset."
            )
            df_raw = default_df
            data_source = default_source

    if upload_error_msg:
        st.sidebar.error(upload_error_msg)
        st.error(upload_error_msg)

    available_countries = sorted(df_raw["Country"].unique().tolist())
    default_country_idx = (
        available_countries.index("India") if "India" in available_countries else 0
    )
    selected_country = st.sidebar.selectbox(
        "Focus Country (Correlation & Regimes)",
        options=available_countries,
        index=default_country_idx,
    )

    lag_period = st.sidebar.slider(
        "Lag Period (Periods per Country)",
        min_value=1,
        max_value=3,
        value=1,
        step=1,
    )
    n_splits = st.sidebar.slider(
        "TimeSeriesSplit Folds",
        min_value=2,
        max_value=5,
        value=3,
        step=1,
    )
    ridge_alpha = st.sidebar.slider(
        "Ridge Regularization (alpha)",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1,
    )
    k_clusters = st.sidebar.slider(
        "K-Means Regimes (k)",
        min_value=2,
        max_value=6,
        value=3,
        step=1,
    )

    with st.sidebar.expander("Verified Original Kaggle Dataset Benchmarks", expanded=False):
        st.markdown(
            "**Reference Constants Only** (observed on the original Kaggle CSV; "
            "distinct from runtime synthetic fallback metrics):"
        )
        st.markdown(
            f"- **Raw -> Lagged Shape:** `{ORIGINAL_KAGGLE_BENCHMARKS['dataset_shape']}` "
            f"-> `{ORIGINAL_KAGGLE_BENCHMARKS['lagged_shape']}`"
        )
        st.markdown(
            f"- **Date Span:** `{ORIGINAL_KAGGLE_BENCHMARKS['date_range'][0]}` to "
            f"`{ORIGINAL_KAGGLE_BENCHMARKS['date_range'][1]}`"
        )
        cv_bench_df = pd.DataFrame(
            [
                {"Country": k, "Kaggle CV (%)": v}
                for k, v in ORIGINAL_KAGGLE_BENCHMARKS["unemployment_cv_pct"].items()
            ]
        )
        st.markdown("**Unemployment Volatility CV% (Lowest UK 34.11% -> Highest China 52.96%)**")
        st.dataframe(cv_bench_df)
        r2_bench_df = pd.DataFrame(
            [
                {"Country": k, "Kaggle Ridge Avg R2": v}
                for k, v in ORIGINAL_KAGGLE_BENCHMARKS["ridge_avg_r2"].items()
            ]
        )
        st.markdown("**Per-Country Ridge(alpha=1.0) TimeSeriesSplit(3) Avg R2**")
        st.dataframe(r2_bench_df)
        st.markdown("**India K-Means (k=3) Unscaled Centroids**")
        st.dataframe(pd.DataFrame(ORIGINAL_KAGGLE_BENCHMARKS["india_kmeans_centroids"]))

    # --- Data Source Transparency Banner ---
    if data_source == "csv":
        st.success(
            "**Active Data Source: Local Kaggle CSV (`csv`)** — Loaded directly from "
            "`data/economic_indicators_dataset_2010_2023.csv`."
        )
    elif data_source == "uploaded":
        st.info(
            "**Active Data Source: User Uploaded CSV (`uploaded`)** — Validated against the "
            "7-column macroeconomic schema."
        )
    else:
        st.warning(
            "**Active Data Source: Deterministic Synthetic Fallback (`synthetic`, seed=42)** — "
            "`data/economic_indicators_dataset_2010_2023.csv` is not present. Runtime metrics below "
            "are computed dynamically from the synthetic fallback panel; see the sidebar expander "
            "for Verified Original Kaggle Dataset Benchmarks."
        )

    # --- Core Feature Engineering ---
    try:
        df_lagged = engineer_lag_features(
            df_raw, lag_features=LAG_FEATURES, lag_period=lag_period
        )
    except Exception as exc:
        st.error(f"Lag feature engineering failed: {exc}")
        return

    df_rolling = compute_rolling_averages(df_raw, window=3)
    quality_report = compute_data_quality_report(df_raw)
    volatility_df = compute_volatility_ranking(df_lagged, target_col="Unemployment Rate (%)")
    audit_report = compute_ethical_audit(df_raw)

    # --- 6 Structured Tabs ---
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Executive Overview",
            "2. Comparative Macro EDA & Volatility",
            "3. Data Quality & Diagnostics",
            "4. Time-Series Regression & Honest R²",
            "5. K-Means Economic Regimes & PCA",
            "6. Ethical Audit & Governance",
        ]
    )

    # =========================================================================
    # TAB 1: EXECUTIVE OVERVIEW
    # =========================================================================
    with tab1:
        st.subheader("Executive Analytical Overview")
        st.caption(
            "What this view shows: Summarizes the active macroeconomic panel, verified Kaggle benchmark findings, and cross-country indicator averages at a glance."
        )

        raw_dates = pd.to_datetime(df_raw["Date"])
        date_span_label = f"{raw_dates.min():%Y-%m} to {raw_dates.max():%Y-%m}"

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Dataset Shape (Raw -> Lagged)",
            f"{df_raw.shape[0]} -> {df_lagged.shape[0]} rows",
            delta=f"{df_lagged.shape[0] - df_raw.shape[0]} lag-drop rows",
            help="First period(s) per country are dropped after lagging so no cross-country data leakage occurs.",
        )
        col2.metric(
            "Countries Tracked",
            f"{df_raw['Country'].nunique()}",
            help="Number of distinct sovereign economies included in the active panel.",
        )
        col3.metric(
            "Observation Horizon",
            date_span_label,
            help="Chronological date span covered by the active macroeconomic dataset.",
        )
        col4.metric(
            "Active Data Mode",
            data_source.upper(),
            help="Shows whether metrics are computed from local Kaggle CSV, an uploaded CSV, or the deterministic synthetic fallback.",
        )

        st.markdown(
            """
            ### Analytical Framing & Key Findings
            - **Leak-Free Panel Engineering:** Raw observations (`500 × 7` in the canonical panel) are grouped
              strictly by `Country`, sorted chronologically by `Date`, and lagged (`shift(lag_period)`) per
              country to produce `490 × 10` rows (at `lag_period=1`) with **zero cross-country boundary leakage**.
            - **Volatility Hierarchy:** Coefficient of Variation (`CV% = std / mean × 100`) quantifies structural
              labor-market dispersion across economies rather than relying solely on raw standard deviation.
            - **Honest Out-of-Sample Predictability:** Both global pooled baselines and per-country
              `TimeSeriesSplit` linear/tree models demonstrate why short, non-stationary macro panels (`n ≈ 49`
              per country) exhibit **negative out-of-sample $R^2$**—rigorously guarded against look-ahead scaling
              leakage by fitting `StandardScaler` strictly inside training folds.
            - **Unsupervised Regime Discovery:** Standardized `KMeans` clustering segments country-level cycles into
              interpretable macroeconomic regimes (*Boom / High-Growth*, *Stable / Normal Growth*, and
              *Stagnation / Distress* for `k=3`) projected onto 2D PCA coordinates.
            """
        )

        st.markdown("#### Dataset Preview (Lagged Modeling Panel)")
        st.dataframe(df_lagged.head(10))

    # =========================================================================
    # TAB 2: COMPARATIVE MACRO EDA & VOLATILITY
    # =========================================================================
    with tab2:
        st.subheader("Comparative Macroeconomic EDA & Volatility Ranking")
        st.caption(
            "What this view shows: Tracks unemployment trends, smooths short-term noise with 3-period rolling averages, and ranks countries by relative volatility (CV%) and indicator correlations."
        )

        eda_countries = st.multiselect(
            "Select Countries for Unemployment Trend Comparison",
            options=available_countries,
            default=available_countries[:5] if len(available_countries) >= 5 else available_countries,
        )
        trend_source = (
            df_rolling[df_rolling["Country"].isin(eda_countries)]
            if eda_countries
            else df_rolling
        )
        fig_unemp = px.line(
            trend_source,
            x="Date",
            y="Unemployment Rate (%)",
            color="Country",
            title="Unemployment Rate (%) Over Time (2010–2023)",
            markers=True,
        )
        st.plotly_chart(fig_unemp)

        st.markdown(f"#### 3-Period Rolling Averages — {selected_country}")
        country_roll = df_rolling[df_rolling["Country"] == selected_country].sort_values("Date")
        fig_roll = go.Figure()
        for col_name, label, color in [
            ("Unemployment Rate (%)_MA3", "Unemployment MA(3)", "#ef553b"),
            ("GDP Growth Rate (%)_MA3", "GDP Growth MA(3)", "#00cc96"),
            ("Inflation Rate (%)_MA3", "Inflation MA(3)", "#636efa"),
        ]:
            if col_name in country_roll.columns:
                fig_roll.add_trace(
                    go.Scatter(
                        x=country_roll["Date"],
                        y=country_roll[col_name],
                        mode="lines+markers",
                        name=label,
                        line={"color": color},
                    )
                )
        fig_roll.update_layout(
            title=f"{selected_country}: 3-Period Chronological Rolling Averages",
            xaxis_title="Date",
            yaxis_title="Rate (%)",
        )
        st.plotly_chart(fig_roll)

        col_vol, col_stock = st.columns(2)
        with col_vol:
            st.markdown("#### Job-Market Volatility Ranking (CV%)")
            fig_cv = px.bar(
                volatility_df,
                x="Country",
                y="CV (%)",
                color="CV (%)",
                color_continuous_scale="YlOrRd",
                title="Unemployment Coefficient of Variation (CV%) by Country",
            )
            st.plotly_chart(fig_cv)
            st.dataframe(volatility_df.round(2))
            st.caption(
                "Verified Original Kaggle CV% Benchmarks: UK 34.11% (lowest) to China 52.96% (highest)."
            )

        with col_stock:
            st.markdown("#### Average Stock Index Value by Country")
            avg_stock = (
                df_raw.groupby("Country", as_index=False)["Stock Index Value"]
                .mean()
                .sort_values("Stock Index Value", ascending=False)
            )
            fig_stock = px.bar(
                avg_stock,
                x="Country",
                y="Stock Index Value",
                color="Stock Index Value",
                color_continuous_scale="Blues",
                title="Mean Equity Index Level by Country (2010–2023)",
            )
            st.plotly_chart(fig_stock)
            st.dataframe(avg_stock.round(2))

        st.markdown(f"#### {selected_country}: Indicator & Lag-1 Correlation Heatmap")
        country_df = df_lagged[df_lagged["Country"] == selected_country].copy()
        if country_df.empty:
            st.warning(f"Skipping {selected_country} correlation heatmap: no lagged rows found.")
        else:
            corr_cols = [
                c
                for c in list(NUMERIC_COLUMNS) + [f"{f}_Lag{lag_period}" for f in LAG_FEATURES]
                if c in country_df.columns
            ]
            corr_matrix = country_df[corr_cols].corr()
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1.0,
                zmax=1.0,
                title=f"{selected_country}: Pearson Correlation Matrix (Indicators & Lag-{lag_period})",
            )
            st.plotly_chart(fig_corr)

            lag1_col = f"Unemployment Rate (%)_Lag{lag_period}"
            if lag1_col in corr_matrix.columns:
                r_lag = float(corr_matrix.loc["Unemployment Rate (%)", lag1_col])
                strength = _classify_correlation(r_lag)
                st.info(
                    f"**Autocorrelation Diagnostic ({selected_country}):** Pearson correlation between "
                    f"`Unemployment Rate (%)` and `{lag1_col}` is **`r = {r_lag:+.3f}`**, which represents "
                    f"a **{strength}** linear relationship (`|r| < 0.30` = weak/negligible, "
                    "`0.30–0.70` = moderate, `>= 0.70` = strong). Weak lag-1 linear persistence "
                    "helps explain why univariate/lagged linear models struggle out-of-sample."
                )

    # =========================================================================
    # TAB 3: DATA QUALITY & STATISTICAL DIAGNOSTICS
    # =========================================================================
    with tab3:
        st.subheader("Data Quality, Outliers, Normality & Scaling Diagnostics")
        st.caption(
            "What this view shows: Audits missing values, duplicates, statistical outliers (IQR and Z-score), normality (Shapiro-Wilk), and how feature scaling preserves distribution shape."
        )

        q1, q2, q3, q4 = st.columns(4)
        q1.metric(
            "Total Missing Cells",
            f"{quality_report['total_missing']}",
            help="Count of blank or NaN entries across all columns in the active dataset.",
        )
        q2.metric(
            "Missing %",
            f"{quality_report['missing_pct']:.2f}%",
            help="Percentage of all dataset cells that are missing.",
        )
        q3.metric(
            "Duplicate Rows",
            f"{quality_report['duplicate_rows']}",
            help="Exact duplicate records detected in the dataset (0 indicates clean deduplicated ingestion).",
        )
        q4.metric(
            "Row-Level |Z| > 3 Outliers",
            f"{quality_report['zscore_outlier_rows']}",
            help="Rows where at least one macroeconomic indicator sits more than 3 standard deviations from its mean.",
        )

        col_iqr, col_shap = st.columns(2)
        with col_iqr:
            st.markdown("#### 1.5 × IQR Outlier Counts by Indicator")
            iqr_df = pd.DataFrame(
                [
                    {"Indicator": k, "IQR Outliers": v}
                    for k, v in quality_report["iqr_outliers"].items()
                ]
            )
            st.dataframe(iqr_df)

        with col_shap:
            st.markdown("#### Shapiro-Wilk Normality Tests (alpha = 0.05)")
            shapiro_rows = [
                {
                    "Indicator": k,
                    "W Statistic": round(v["statistic"], 4) if np.isfinite(v["statistic"]) else None,
                    "p-value": round(v["p_value"], 6) if np.isfinite(v["p_value"]) else None,
                    "Normal (p > 0.05)": v["is_normal"],
                }
                for k, v in quality_report["shapiro_normality"].items()
            ]
            st.dataframe(pd.DataFrame(shapiro_rows))

        st.markdown("#### Descriptive Percentiles")
        st.dataframe(quality_report["summary_stats"].round(3))

        st.markdown("#### Feature Scaling Comparison: Raw vs. StandardScaler vs. MinMaxScaler")
        scale_col = st.selectbox(
            "Select Indicator to Inspect Scaling Distributions",
            options=list(NUMERIC_COLUMNS),
            index=2,
        )
        raw_vals = df_raw[[scale_col]].to_numpy(dtype=float)
        std_vals = StandardScaler().fit_transform(raw_vals).ravel()
        mm_vals = MinMaxScaler().fit_transform(raw_vals).ravel()

        fig_scale = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=(
                f"Raw {scale_col}",
                "StandardScaler (mean=0, std=1)",
                "MinMaxScaler ([0, 1])",
            ),
        )
        fig_scale.add_trace(
            go.Histogram(x=raw_vals.ravel(), nbinsx=20, name="Raw", marker_color="#636efa"),
            row=1,
            col=1,
        )
        fig_scale.add_trace(
            go.Histogram(x=std_vals, nbinsx=20, name="StandardScaler", marker_color="#00cc96"),
            row=1,
            col=2,
        )
        fig_scale.add_trace(
            go.Histogram(x=mm_vals, nbinsx=20, name="MinMaxScaler", marker_color="#ef553b"),
            row=1,
            col=3,
        )
        fig_scale.update_layout(
            showlegend=False,
            title=f"Distribution Shape Preservation Under Feature Scaling ({scale_col})",
        )
        st.plotly_chart(fig_scale)

    # =========================================================================
    # TAB 4: TIME-SERIES REGRESSION & HONEST R2 DIAGNOSTICS
    # =========================================================================
    with tab4:
        st.subheader("Time-Series Regression & Honest Out-of-Sample R² Diagnostics")
        st.caption(
            "What this view shows: Compares a pooled regression against leak-free per-country TimeSeriesSplit models (Ridge & Random Forest) to test whether 1-step lags beat a simple historical average."
        )

        st.markdown("#### 1. Global Pooled Baseline (Why Cross-Country Pooling Fails)")
        try:
            pooled_df = evaluate_pooled_baseline(df_lagged, target_col="Unemployment Rate (%)")
            st.dataframe(pooled_df.round(4))
        except Exception as exc:
            st.warning(f"Pooled baseline evaluation unavailable: {exc}")

        st.markdown(
            f"#### 2. Per-Country `TimeSeriesSplit(n_splits={n_splits})` "
            f"(Inside-Fold `StandardScaler` + `Ridge(alpha={ridge_alpha:.1f})` & `RandomForest`)"
        )
        try:
            ts_df = evaluate_country_timeseries_models(
                df_lagged,
                target_col="Unemployment Rate (%)",
                n_splits=n_splits,
                alpha=ridge_alpha,
                scale_inside_cv=True,
            )
            st.dataframe(ts_df.round(4))

            fig_r2 = go.Figure()
            fig_r2.add_trace(
                go.Bar(
                    x=ts_df["Country"],
                    y=ts_df["Ridge Avg R2"],
                    name=f"Ridge (alpha={ridge_alpha:.1f})",
                    marker_color="#636efa",
                )
            )
            fig_r2.add_trace(
                go.Bar(
                    x=ts_df["Country"],
                    y=ts_df["RF Avg R2"],
                    name="Random Forest (100 trees)",
                    marker_color="#ef553b",
                )
            )
            fig_r2.add_hline(
                y=0.0,
                line_dash="dot",
                line_color="gray",
                annotation_text="Baseline Mean Predictor (R² = 0.00)",
                annotation_position="bottom right",
            )
            fig_r2.add_hline(
                y=0.70,
                line_dash="dash",
                line_color="red",
                annotation_text="Target R² = 0.70 (Unattained)",
                annotation_position="top right",
            )
            fig_r2.update_layout(
                barmode="group",
                title="Per-Country Out-of-Sample TimeSeriesSplit Avg R² vs. Unattained 0.70 Benchmark",
                xaxis_title="Country",
                yaxis_title="Average Out-of-Sample R²",
            )
            st.plotly_chart(fig_r2)

            best_row = ts_df.iloc[0]
            worst_row = ts_df.iloc[-1]
            all_neg = bool((ts_df["Ridge Avg R2"] < 0).all())
            st.warning(
                f"**Honest Negative-R² Interpretation:** "
                f"{'All evaluated countries exhibit negative out-of-sample Ridge R²' if all_neg else 'Most countries exhibit low or negative out-of-sample Ridge R²'} "
                f"(ranging from least-negative/highest **{best_row['Country']}** at "
                f"`{best_row['Ridge Avg R2']:.3f}` to **{worst_row['Country']}** at "
                f"`{worst_row['Ridge Avg R2']:.3f}`). On small country panels (`n ≈ 49` after lag drop) "
                "with weak lag-1 autocorrelation and non-stationary macro shocks, regularized models "
                "underperform a naive expanding-mean baseline—confirming that short macro panels are "
                "better suited for **regime segmentation** than point-value forecasting."
            )
        except Exception as exc:
            st.warning(f"Per-country TimeSeriesSplit evaluation unavailable: {exc}")

    # =========================================================================
    # TAB 5: K-MEANS ECONOMIC REGIMES & PCA
    # =========================================================================
    with tab5:
        st.subheader(f"K-Means Economic Regime Discovery & 2D PCA ({selected_country})")
        st.caption(
            "What this view shows: Uses Elbow Inertia and Silhouette scores to choose cluster count, then groups periods into readable macro regimes (Boom, Stable, Distress) mapped onto 2D PCA axes."
        )

        country_subset = df_lagged[df_lagged["Country"] == selected_country].copy()
        max_k_tune = min(8, max(2, len(country_subset) - 1))

        if len(country_subset) <= k_clusters or len(country_subset) < 3:
            st.warning(
                f"Insufficient observations for '{selected_country}' ({len(country_subset)} rows) "
                f"with k={k_clusters}."
            )
        else:
            try:
                tune_df = tune_kmeans_clusters(
                    country_subset, features=NUMERIC_COLUMNS, k_min=2, k_max=max_k_tune
                )
                fig_tune = make_subplots(
                    rows=1,
                    cols=2,
                    subplot_titles=("Elbow Curve (Inertia)", "Silhouette Score by k"),
                )
                fig_tune.add_trace(
                    go.Scatter(
                        x=tune_df["k"],
                        y=tune_df["Inertia"],
                        mode="lines+markers",
                        name="Inertia",
                        line={"color": "#636efa"},
                    ),
                    row=1,
                    col=1,
                )
                fig_tune.add_trace(
                    go.Scatter(
                        x=tune_df["k"],
                        y=tune_df["Silhouette Score"],
                        mode="lines+markers",
                        name="Silhouette",
                        line={"color": "#00cc96"},
                    ),
                    row=1,
                    col=2,
                )
                fig_tune.update_layout(
                    title=f"{selected_country}: K-Means Hyperparameter Tuning (k = 2..{max_k_tune})"
                )
                st.plotly_chart(fig_tune)
            except Exception as exc:
                st.warning(f"K-Means tuning skipped: {exc}")

            try:
                df_regimes, centroids_df, sil_score = fit_economic_regimes(
                    df_lagged,
                    country=selected_country,
                    n_clusters=k_clusters,
                    features=NUMERIC_COLUMNS,
                )

                r1, r2, r3 = st.columns(3)
                r1.metric(
                    "Selected Country",
                    selected_country,
                    help="Economy currently segmented into unsupervised macroeconomic regimes.",
                )
                r2.metric(
                    "Clusters (k)",
                    f"{k_clusters}",
                    help="Number of K-Means macro regimes fitted on standardized economic indicators.",
                )
                r3.metric(
                    "Silhouette Score",
                    f"{sil_score:.3f}",
                    help="Measures cluster separation from −1 to +1; higher positive scores indicate cleaner, more distinct economic regimes.",
                )

                col_cent, col_cnt = st.columns([2, 1])
                with col_cent:
                    st.markdown("#### Unscaled Regime Centroids")
                    st.dataframe(centroids_df.round(2))
                with col_cnt:
                    st.markdown("#### Regime Observation Counts")
                    counts_df = (
                        df_regimes["Regime Label"]
                        .value_counts()
                        .rename_axis("Regime Label")
                        .reset_index(name="Periods")
                    )
                    fig_counts = px.bar(
                        counts_df,
                        x="Regime Label",
                        y="Periods",
                        color="Regime Label",
                        title=f"{selected_country}: Periods per Regime",
                    )
                    st.plotly_chart(fig_counts)

                pca_coords, exp_var = compute_pca_projection(df_regimes, features=NUMERIC_COLUMNS)
                pca_plot_df = pd.DataFrame(
                    {
                        "PC1": pca_coords[:, 0],
                        "PC2": pca_coords[:, 1],
                        "Regime Label": df_regimes["Regime Label"],
                        "Date": pd.to_datetime(df_regimes["Date"]).dt.strftime("%Y-%m-%d"),
                        "Unemployment Rate (%)": df_regimes["Unemployment Rate (%)"],
                        "GDP Growth Rate (%)": df_regimes["GDP Growth Rate (%)"],
                    }
                )
                fig_pca = px.scatter(
                    pca_plot_df,
                    x="PC1",
                    y="PC2",
                    color="Regime Label",
                    hover_data=["Date", "Unemployment Rate (%)", "GDP Growth Rate (%)"],
                    title=(
                        f"{selected_country}: 2D PCA Regime Projection "
                        f"(Explained Variance: PC1={exp_var[0]*100:.1f}%, PC2={exp_var[1]*100:.1f}%)"
                    ),
                )
                st.plotly_chart(fig_pca)
            except Exception as exc:
                st.warning(f"K-Means regime clustering failed: {exc}")

    # =========================================================================
    # TAB 6: ETHICAL AUDIT & GOVERNANCE
    # =========================================================================
    with tab6:
        st.subheader("Ethical Reflection & Responsible Data Science Audit")
        st.caption(
            "What this view shows: Evaluates data privacy, temporal drift, fairness, and explainability across an 8-point responsible analytics checklist."
        )

        st.markdown(
            """
            ### Four-Pillar Responsible Macroeconomic Analytics Framework
            1. **Data Representativeness & Aggregation Bias:** National-level indicators smooth over
               sub-national regional inequality, informal labor participation, and demographic disparities.
            2. **Scientific Honesty & Uncertainty Communication:** Reporting negative out-of-sample $R^2$
               transparently prevents over-confident automated policy decisions on underpowered panels.
            3. **Decision-Support Guardrails:** Unsupervised K-Means regimes should inform macro risk triage
               and human analyst review—never replace central-bank or fiscal oversight.
            4. **Privacy & Open Reproducibility:** Zero individual-level PII, explicit separation of verified
               Kaggle benchmarks vs. deterministic synthetic fallback, and reproducible open code.
            """
        )

        e1, e2, e3, e4 = st.columns(4)
        e1.metric(
            "Overall Ethical Score",
            f"{audit_report['overall_ethical_score']:.1f} / 100",
            help="Composite responsible-analytics score combining privacy, fairness, explainability, and compliance checks.",
        )
        e2.metric(
            "Governance Rating",
            audit_report["ethical_rating"],
            help="Qualitative governance tier derived from the overall ethical audit score.",
        )
        e3.metric(
            "Privacy Risk Score",
            f"{audit_report['privacy_risk_score']} / 100",
            help="Higher score means lower privacy risk (macro-level national aggregates contain zero personal PII).",
        )
        e4.metric(
            "Compliance Rate",
            f"{audit_report['compliant_count']}/{audit_report['total_items']} "
            f"({audit_report['compliance_rate_pct']:.1f}%)",
            help="Share of responsible data-science governance criteria satisfied by the pipeline.",
        )

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Fairness Score",
            f"{audit_report['fairness_score']} / 100",
            help="Assesses balanced country representation and absence of demographic leakage across the macro panel.",
        )
        m2.metric(
            "Explainability Score",
            f"{audit_report['model_complexity_score']} / 100",
            help="Rates how transparent and interpretable the analytical models are for policy and management review.",
        )
        m3.metric(
            "Temporal Drift (First vs. Last Third)",
            f"{audit_report['avg_temporal_change_pct']:.2f}%",
            help="Average percentage shift in indicator distributions between the earliest and most recent third of the time span.",
        )

        st.markdown("#### Automated Ethical Compliance Checklist")
        compliance_df = pd.DataFrame(
            [
                {
                    "Governance Criterion": k,
                    "Status": v,
                    "Compliant": v.startswith("COMPLIANT"),
                }
                for k, v in audit_report["compliance_items"].items()
            ]
        )
        st.dataframe(compliance_df)


if __name__ == "__main__":
    main()
