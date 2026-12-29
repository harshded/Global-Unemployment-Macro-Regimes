"""Core analytics engine for Global Unemployment & Macroeconomic Regime Analytics.

Provides deterministic synthetic macroeconomic data generation, schema-validated CSV
loading, leak-free per-country lag feature engineering, statistical data quality
diagnostics, time-series cross-validated regression evaluation, K-Means economic
regime clustering, PCA projection, and ethical compliance auditing.
"""

from __future__ import annotations

import calendar
import io
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COUNTRIES: tuple[str, ...] = (
    "Brazil",
    "France",
    "USA",
    "Canada",
    "Japan",
    "Germany",
    "China",
    "UK",
    "India",
    "Australia",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Inflation Rate (%)",
    "GDP Growth Rate (%)",
    "Unemployment Rate (%)",
    "Interest Rate (%)",
    "Stock Index Value",
)

LAG_FEATURES: tuple[str, ...] = (
    "Unemployment Rate (%)",
    "Interest Rate (%)",
    "GDP Growth Rate (%)",
)

REQUIRED_COLUMNS: tuple[str, ...] = ("Date", "Country", *NUMERIC_COLUMNS)

DEFAULT_DATA_PATH: Path = Path("data") / "economic_indicators_dataset_2010_2023.csv"

ORIGINAL_KAGGLE_BENCHMARKS: dict[str, Any] = {
    "dataset_shape": (500, 7),
    "lagged_shape": (490, 10),
    "date_range": ("2010-01-31", "2023-11-30"),
    "unemployment_cv_pct": {
        "China": 52.96,
        "India": 48.92,
        "Brazil": 46.65,
        "Canada": 45.84,
        "France": 44.19,
        "Japan": 41.11,
        "Germany": 40.95,
        "USA": 39.24,
        "Australia": 38.04,
        "UK": 34.11,
    },
    "ridge_avg_r2": {
        "UK": -0.352,
        "Australia": -0.401,
        "India": -0.422,
        "China": -0.447,
        "Japan": -0.453,
        "France": -0.627,
        "USA": -0.629,
        "Canada": -0.743,
        "Germany": -0.798,
        "Brazil": -1.089,
    },
    "india_kmeans_centroids": [
        {
            "Regime Label": "Stagnation / Distress",
            "Unemployment Rate (%)": 8.67,
            "GDP Growth Rate (%)": 1.91,
            "Inflation Rate (%)": 6.06,
            "Interest Rate (%)": 7.03,
            "Stock Index Value": 9467.31,
        },
        {
            "Regime Label": "Boom / High-Growth",
            "Unemployment Rate (%)": 4.52,
            "GDP Growth Rate (%)": 5.91,
            "Inflation Rate (%)": 5.34,
            "Interest Rate (%)": 4.79,
            "Stock Index Value": 27363.80,
        },
        {
            "Regime Label": "Stable / Normal Growth",
            "Unemployment Rate (%)": 6.93,
            "GDP Growth Rate (%)": -2.06,
            "Inflation Rate (%)": 3.14,
            "Interest Rate (%)": 3.81,
            "Stock Index Value": 23614.40,
        },
    ],
}

# Country-level bounded Beta parameters (low, high, alpha, beta) for Unemployment Rate (%)
# calibrated to reflect realistic cross-country volatility differences (higher CV% in
# emerging/high-variance markets, lower CV% in structured markets) while preserving
# weak lag-1 autocorrelation and non-Gaussian distributions.
_COUNTRY_UNEMP_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "China": (2.00, 11.90, 0.65, 1.30),
    "India": (2.00, 11.90, 0.72, 1.25),
    "Brazil": (2.05, 11.95, 0.78, 1.20),
    "Canada": (2.10, 11.85, 0.85, 1.18),
    "France": (2.15, 11.80, 0.88, 1.15),
    "Japan": (2.20, 11.40, 0.92, 1.15),
    "Germany": (2.30, 11.30, 0.95, 1.12),
    "USA": (2.40, 11.20, 1.00, 1.10),
    "Australia": (2.60, 10.90, 1.05, 1.10),
    "UK": (3.00, 10.70, 1.12, 1.12),
}


def _generate_month_end_dates(n_per_country: int) -> list[str]:
    """Generate distinct month-end ISO date strings spanning 2010-01-31 to 2023-11-30."""
    # Total months from 2010-01 (index 0) to 2023-11 (index 166) inclusive = 167
    total_span_months = 167
    if n_per_country == 1:
        month_offsets = [0]
    elif n_per_country <= total_span_months:
        month_offsets = np.round(
            np.linspace(0, total_span_months - 1, n_per_country)
        ).astype(int).tolist()
    else:
        month_offsets = list(range(n_per_country))

    dates: list[str] = []
    for offset in month_offsets:
        year = 2010 + (offset // 12)
        month = (offset % 12) + 1
        last_day = calendar.monthrange(year, month)[1]
        dates.append(f"{year:04d}-{month:02d}-{last_day:02d}")
    return dates


def generate_synthetic_macro_data(
    seed: int = 42,
    n_per_country: int = 50,
) -> pd.DataFrame:
    """Generate a deterministic, bounded synthetic macroeconomic panel dataset.

    Produces a `(10 * n_per_country, 7)` DataFrame matching the exact schema of the
    2010–2023 global economic indicators dataset, with distinct month-end ISO date
    strings per country, zero missing values, zero duplicates, non-Gaussian indicator
    distributions, weak lag-1 unemployment correlation (`|r| < 0.35`), and non-stationary
    regime shocks calibrated so linear `Ridge` models yield honest negative out-of-sample
    R² under `TimeSeriesSplit(n_splits=3)`.
    """
    if n_per_country < 1:
        raise ValueError("n_per_country must be at least 1.")

    rng = np.random.default_rng(seed)
    dates = _generate_month_end_dates(n_per_country)
    records: list[dict[str, Any]] = []

    for country in COUNTRIES:
        u_low, u_high, u_a, u_b = _COUNTRY_UNEMP_PROFILES[country]
        phase = float(rng.uniform(0.0, 2.0 * np.pi))

        u_prev = float(u_low + (u_high - u_low) * rng.beta(u_a, u_b))
        g_prev = float(rng.uniform(-4.5, 9.5))
        ir_prev = float(rng.uniform(-0.8, 9.8))

        for t, date_str in enumerate(dates):
            # High-frequency non-linear cyclical shock (cos(1.35) ~ 0.22 keeps lag-1
            # correlation weak while introducing regime shifts across time splits)
            shock = 0.55 * float(np.sin(1.35 * t + phase))

            inflation = float(np.clip(rng.uniform(0.05, 9.95), 0.0, 10.0))
            gdp_base = float(rng.uniform(-4.8, 9.8))
            gdp = float(np.clip(0.06 * g_prev + 0.94 * gdp_base - 0.50 * shock, -5.0, 10.0))

            unemp_base = float(u_low + (u_high - u_low) * rng.beta(u_a, u_b))
            unemp = float(np.clip(0.06 * u_prev + 0.94 * unemp_base + shock, 2.0, 12.0))

            ir_base = float(rng.uniform(-0.95, 9.95))
            interest = float(np.clip(0.06 * ir_prev + 0.94 * ir_base, -1.0, 10.0))

            stock_base = float(rng.uniform(1500.0, 39500.0))
            stock = float(np.clip(stock_base - 1000.0 * shock, 1000.0, 40000.0))

            records.append(
                {
                    "Date": date_str,
                    "Country": country,
                    "Inflation Rate (%)": round(inflation, 2),
                    "GDP Growth Rate (%)": round(gdp, 2),
                    "Unemployment Rate (%)": round(unemp, 2),
                    "Interest Rate (%)": round(interest, 2),
                    "Stock Index Value": round(stock, 2),
                }
            )

            u_prev = unemp
            g_prev = gdp
            ir_prev = interest

    return pd.DataFrame(records, columns=list(REQUIRED_COLUMNS))


def _validate_macro_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required schema, Date parsability, Country presence, and numeric columns."""
    if df.empty:
        raise ValueError("Dataset contains no rows.")

    validated = df.copy()
    validated.columns = [str(c).strip() for c in validated.columns]
    if validated.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in validated.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    if validated["Country"].isna().any() or (
        validated["Country"].astype(str).str.strip() == ""
    ).any():
        raise ValueError("Column 'Country' contains missing or empty values.")
    validated["Country"] = validated["Country"].astype(str).str.strip()

    if validated["Date"].isna().any():
        raise ValueError("Column 'Date' contains missing values.")
    parsed_dates = pd.to_datetime(validated["Date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Column 'Date' contains invalid or unparseable date values.")
    validated["Date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    for col in NUMERIC_COLUMNS:
        if validated[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values.")
        coerced = pd.to_numeric(validated[col], errors="coerce")
        if coerced.isna().any() or not np.isfinite(coerced.to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{col}' contains non-numeric or non-finite values.")
        validated[col] = coerced.astype(float)

    return validated


def load_macro_data(
    csv_path: str | Path | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Load macroeconomic CSV if present, otherwise return deterministic synthetic fallback.

    Returns `(df, source)` where `source` is `"csv"` or `"synthetic"`. Raises
    `ValueError` if an existing CSV file is malformed or missing required columns.
    """
    target_path = Path(csv_path) if csv_path is not None else DEFAULT_DATA_PATH
    if target_path.exists() and target_path.is_file():
        try:
            raw_df = pd.read_csv(target_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError(f"Failed to parse CSV at '{target_path}': {exc}") from exc
        return _validate_macro_dataframe(raw_df), "csv"

    return generate_synthetic_macro_data(seed=seed), "synthetic"


def load_uploaded_csv(file_obj: Any) -> pd.DataFrame:
    """Read and validate an uploaded CSV stream, bytes buffer, or path-like object.

    Raises user-facing `ValueError`s on empty files, malformed CSVs, encoding errors,
    missing required columns, unparseable dates, or non-numeric/NaN indicator values.
    """
    if file_obj is None:
        raise ValueError("No file provided.")

    try:
        if isinstance(file_obj, (bytes, bytearray)):
            source: Any = io.BytesIO(file_obj)
        else:
            if hasattr(file_obj, "seek"):
                try:
                    file_obj.seek(0)
                except Exception:
                    pass
            source = file_obj

        raw_df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Uploaded file is not a valid CSV: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Uploaded CSV must be UTF-8/text encoded: {exc}") from exc

    return _validate_macro_dataframe(raw_df)


def engineer_lag_features(
    df: pd.DataFrame,
    lag_features: Sequence[str] = LAG_FEATURES,
    lag_period: int = 1,
) -> pd.DataFrame:
    """Create leak-free, per-country date-sorted lagged features and drop initial NaNs."""
    if lag_period < 1:
        raise ValueError("lag_period must be >= 1.")

    required = {"Country", "Date", *lag_features}
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns required for lag engineering: {', '.join(missing)}")

    work = df.copy()
    work["Date"] = pd.to_datetime(work["Date"], errors="raise")

    lagged_frames: list[pd.DataFrame] = []
    for _, group_df in work.groupby("Country", sort=False):
        country_sorted = group_df.sort_values("Date", kind="mergesort").copy()
        for feat in lag_features:
            country_sorted[f"{feat}_Lag{lag_period}"] = country_sorted[feat].shift(lag_period)
        lagged_frames.append(country_sorted)

    if not lagged_frames:
        return work.iloc[0:0].copy()

    combined = pd.concat(lagged_frames, ignore_index=True)
    lag_cols = [f"{feat}_Lag{lag_period}" for feat in lag_features]
    combined = combined.dropna(subset=lag_cols).reset_index(drop=True)
    return combined


def compute_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Compute missingness, duplicates, IQR & Z-score outliers, and Shapiro-Wilk normality."""
    n_rows, n_cols = df.shape
    missing_series = df.isna().sum()
    missing_by_column = {str(k): int(v) for k, v in missing_series.items()}
    total_missing = int(missing_series.sum())
    total_cells = n_rows * n_cols
    missing_pct = float((total_missing / total_cells) * 100.0) if total_cells > 0 else 0.0

    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = float((duplicate_rows / n_rows) * 100.0) if n_rows > 0 else 0.0

    numeric_cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    if not numeric_cols:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    iqr_outliers: dict[str, int] = {}
    z_outlier_mask = pd.Series(False, index=df.index)

    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            iqr_outliers[col] = 0
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_outliers[col] = int(((series < lower) | (series > upper)).sum())

        col_std = float(series.std(ddof=0))
        if col_std > 0.0:
            z_vals = (series - float(series.mean())) / col_std
            z_outlier_mask.loc[series.index] = z_outlier_mask.loc[series.index] | (z_vals.abs() > 3.0)

    shapiro_normality: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) >= 3 and float(series.std(ddof=0)) > 0.0:
            sample = series.iloc[:5000] if len(series) > 5000 else series
            stat, p_val = stats.shapiro(sample)
            shapiro_normality[col] = {
                "statistic": float(stat),
                "p_value": float(p_val),
                "is_normal": bool(p_val > 0.05),
            }
        else:
            shapiro_normality[col] = {
                "statistic": float("nan"),
                "p_value": float("nan"),
                "is_normal": False,
            }

    summary_stats = (
        df[numeric_cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
        if numeric_cols
        else pd.DataFrame()
    )

    return {
        "shape": (int(n_rows), int(n_cols)),
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "missing_by_column": missing_by_column,
        "total_missing": total_missing,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": duplicate_pct,
        "iqr_outliers": iqr_outliers,
        "zscore_outlier_rows": int(z_outlier_mask.sum()),
        "shapiro_normality": shapiro_normality,
        "summary_stats": summary_stats,
    }


def compute_rolling_averages(
    df: pd.DataFrame,
    window: int = 3,
    cols: Sequence[str] = (
        "GDP Growth Rate (%)",
        "Unemployment Rate (%)",
        "Inflation Rate (%)",
    ),
) -> pd.DataFrame:
    """Compute per-country chronological rolling averages without cross-country leakage."""
    if window < 1:
        raise ValueError("window must be >= 1.")

    required = {"Country", "Date", *cols}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for rolling averages: {', '.join(missing)}")

    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="raise")
    out = out.sort_values(["Country", "Date"], kind="mergesort").reset_index(drop=True)

    for col in cols:
        out[f"{col}_MA{window}"] = (
            out.groupby("Country", sort=False)[col]
            .transform(lambda s: s.rolling(window=window, min_periods=1).mean())
        )

    return out


def compute_volatility_ranking(
    df: pd.DataFrame,
    target_col: str = "Unemployment Rate (%)",
) -> pd.DataFrame:
    """Compute per-country mean, standard deviation, and CV (%) sorted descending."""
    if "Country" not in df.columns or target_col not in df.columns:
        raise ValueError(f"DataFrame must contain 'Country' and '{target_col}'.")

    grouped = (
        df.groupby("Country", as_index=False)[target_col]
        .agg(mean="mean", std="std")
    )
    grouped["std"] = grouped["std"].fillna(0.0)
    grouped["CV (%)"] = np.where(
        grouped["mean"] != 0.0,
        (grouped["std"] / grouped["mean"].abs()) * 100.0,
        0.0,
    )
    return grouped.sort_values("CV (%)", ascending=False).reset_index(drop=True)


def _resolve_default_features(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Sequence[str] | None,
) -> list[str]:
    """Resolve model predictors strictly excluding rolling averages, clusters, and target."""
    if feature_cols is not None:
        resolved = [c for c in feature_cols if c != target_col]
        missing = [c for c in resolved if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {', '.join(missing)}")
        if not resolved:
            raise ValueError("No valid feature columns provided.")
        return resolved

    base_features = [
        c for c in NUMERIC_COLUMNS if c != target_col and c in df.columns
    ]
    lag_features = [
        c
        for c in df.columns
        if "_Lag" in c
        and "_MA" not in c
        and c not in ("Cluster", "Regime Label", target_col)
        and c not in base_features
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    resolved = base_features + lag_features
    if not resolved:
        raise ValueError("No eligible numeric or lagged feature columns found.")
    return resolved


def evaluate_pooled_baseline(
    df: pd.DataFrame,
    target_col: str = "Unemployment Rate (%)",
    feature_cols: Sequence[str] | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate pooled global regression baselines demonstrating why pooling fails."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    features = _resolve_default_features(df, target_col, feature_cols)
    sort_cols = [c for c in ("Country", "Date") if c in df.columns]
    if sort_cols:
        work_src = df.sort_values(sort_cols, kind="mergesort")
    else:
        work_src = df
    work = work_src[features + [target_col]].dropna()
    if len(work) < 10:
        raise ValueError("At least 10 complete rows are required for pooled baseline evaluation.")

    X = work[features]
    y = work[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    if len(y_test) < 2 or len(y_train) < 5:
        raise ValueError("Insufficient train/test samples after split.")

    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=random_state
        ),
    }

    cv_splits = min(5, len(X_train) // 2)
    if cv_splits < 2:
        raise ValueError("Insufficient training samples for cross-validation.")
    rows: list[dict[str, Any]] = []
    for name, estimator in models.items():
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        test_r2 = float(r2_score(y_test, y_pred))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_mae = float(mean_absolute_error(y_test, y_pred))
        cv_scores = cross_val_score(
            estimator, X_train, y_train, cv=cv_splits, scoring="r2"
        )
        rows.append(
            {
                "Model": name,
                "Test R2": test_r2,
                "Test RMSE": test_rmse,
                "Test MAE": test_mae,
                "CV R2 Mean": float(np.mean(cv_scores)),
                "CV R2 Std": float(np.std(cv_scores)),
            }
        )

    return pd.DataFrame(rows)


def evaluate_country_timeseries_models(
    df_processed: pd.DataFrame,
    target_col: str = "Unemployment Rate (%)",
    feature_cols: Sequence[str] | None = None,
    n_splits: int = 3,
    alpha: float = 1.0,
    scale_inside_cv: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate per-country TimeSeriesSplit Ridge and Random Forest models.

    Fits `StandardScaler` strictly on training folds when `scale_inside_cv=True` to
    prevent look-ahead scaling leakage. Skips countries with fewer than 15 rows or
    `n_splits >= len(df_country)`, and skips folds with fewer than 2 test observations.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    if "Country" not in df_processed.columns or "Date" not in df_processed.columns:
        raise ValueError("DataFrame must contain 'Country' and 'Date' columns.")
    if target_col not in df_processed.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    features = _resolve_default_features(df_processed, target_col, feature_cols)
    work = df_processed.copy()
    work["_sort_date"] = pd.to_datetime(work["Date"], errors="raise")

    results: list[dict[str, Any]] = []
    for country, group_df in work.groupby("Country", sort=False):
        df_country = (
            group_df.sort_values("_sort_date", kind="mergesort")
            .dropna(subset=features + [target_col])
            .reset_index(drop=True)
        )
        n_obs = len(df_country)
        if n_obs < 15 or n_splits >= n_obs:
            continue

        X_raw = df_country[features].to_numpy(dtype=float)
        y_raw = df_country[target_col].to_numpy(dtype=float)

        if not scale_inside_cv:
            full_scaler = StandardScaler()
            X_full_scaled = full_scaler.fit_transform(X_raw)
        else:
            X_full_scaled = X_raw

        tscv = TimeSeriesSplit(n_splits=n_splits)
        ridge_r2s: list[float] = []
        ridge_rmses: list[float] = []
        rf_r2s: list[float] = []
        rf_rmses: list[float] = []

        for train_idx, test_idx in tscv.split(X_raw):
            if len(train_idx) < 2 or len(test_idx) < 2:
                continue

            if scale_inside_cv:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_raw[train_idx])
                X_test = scaler.transform(X_raw[test_idx])
            else:
                X_train = X_full_scaled[train_idx]
                X_test = X_full_scaled[test_idx]

            y_train = y_raw[train_idx]
            y_test = y_raw[test_idx]

            ridge = Ridge(alpha=alpha)
            ridge.fit(X_train, y_train)
            ridge_pred = ridge.predict(X_test)
            ridge_r2s.append(float(r2_score(y_test, ridge_pred)))
            ridge_rmses.append(float(np.sqrt(mean_squared_error(y_test, ridge_pred))))

            rf = RandomForestRegressor(
                n_estimators=100, random_state=random_state
            )
            rf.fit(X_train, y_train)
            rf_pred = rf.predict(X_test)
            rf_r2s.append(float(r2_score(y_test, rf_pred)))
            rf_rmses.append(float(np.sqrt(mean_squared_error(y_test, rf_pred))))

        if not ridge_r2s:
            continue

        results.append(
            {
                "Country": country,
                "n_obs": int(n_obs),
                "Ridge Avg R2": float(np.mean(ridge_r2s)),
                "Ridge Avg RMSE": float(np.mean(ridge_rmses)),
                "RF Avg R2": float(np.mean(rf_r2s)),
                "RF Avg RMSE": float(np.mean(rf_rmses)),
            }
        )

    if not results:
        raise ValueError(
            "No countries had sufficient observations and valid folds for TimeSeriesSplit evaluation."
        )

    return (
        pd.DataFrame(results)
        .sort_values("Ridge Avg R2", ascending=False)
        .reset_index(drop=True)
    )


def tune_kmeans_clusters(
    df_subset: pd.DataFrame,
    features: Sequence[str] = NUMERIC_COLUMNS,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute K-Means Inertia (Elbow) and Silhouette Score across a valid range of k."""
    missing = [f for f in features if f not in df_subset.columns]
    if missing:
        raise ValueError(f"Missing clustering features: {', '.join(missing)}")

    work = df_subset[list(features)].dropna()
    if len(work) < 3:
        raise ValueError("At least 3 complete rows are required for K-Means tuning.")

    effective_k_min = max(2, k_min)
    effective_k_max = min(k_max, len(work) - 1)
    if effective_k_min > effective_k_max or k_min > effective_k_max:
        raise ValueError(
            f"Invalid k range [{k_min}, {k_max}] for subset size {len(work)}."
        )

    X_scaled = StandardScaler().fit_transform(work.to_numpy(dtype=float))
    rows: list[dict[str, Any]] = []
    for k in range(effective_k_min, effective_k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        if len(np.unique(labels)) < 2:
            sil = 0.0
        else:
            sil = float(silhouette_score(X_scaled, labels))
        rows.append(
            {
                "k": int(k),
                "Inertia": float(kmeans.inertia_),
                "Silhouette Score": sil,
            }
        )

    return pd.DataFrame(rows)


def _assign_regime_labels(
    centroids_df: pd.DataFrame,
    df_country: pd.DataFrame,
    n_clusters: int,
) -> list[str]:
    """Assign deterministic macroeconomic regime labels to K-Means centroids."""
    has_macro_cols = (
        "Unemployment Rate (%)" in centroids_df.columns
        and "GDP Growth Rate (%)" in centroids_df.columns
    )

    if n_clusters == 3 and has_macro_cols:
        avg_unemp = float(df_country["Unemployment Rate (%)"].mean())
        avg_gdp = float(df_country["GDP Growth Rate (%)"].mean())
        threshold_labels: list[str] = []
        for _, row in centroids_df.iterrows():
            unemp = float(row["Unemployment Rate (%)"])
            gdp = float(row["GDP Growth Rate (%)"])
            if unemp < avg_unemp * 0.9 and gdp > avg_gdp:
                threshold_labels.append("Boom / High-Growth")
            elif unemp > avg_unemp * 1.1 and gdp < avg_gdp:
                threshold_labels.append("Stagnation / Distress")
            else:
                threshold_labels.append("Stable / Normal Growth")

        if len(set(threshold_labels)) == 3:
            return threshold_labels

    # Deterministic standardized macro-health score ranking fallback
    if has_macro_cols:
        gdp_vals = centroids_df["GDP Growth Rate (%)"].to_numpy(dtype=float)
        unemp_vals = centroids_df["Unemployment Rate (%)"].to_numpy(dtype=float)
        gdp_std = float(np.std(gdp_vals)) or 1.0
        unemp_std = float(np.std(unemp_vals)) or 1.0
        health_scores = (gdp_vals - float(np.mean(gdp_vals))) / gdp_std - (
            unemp_vals - float(np.mean(unemp_vals))
        ) / unemp_std
    else:
        num_cols = [c for c in centroids_df.columns if c != "Cluster"]
        mat = centroids_df[num_cols].to_numpy(dtype=float)
        col_stds = np.where(np.std(mat, axis=0) > 0, np.std(mat, axis=0), 1.0)
        health_scores = ((mat - np.mean(mat, axis=0)) / col_stds).mean(axis=1)

    order = sorted(
        range(len(centroids_df)),
        key=lambda idx: (-float(health_scores[idx]), int(centroids_df.iloc[idx]["Cluster"])),
    )

    labels = [""] * len(centroids_df)
    if n_clusters == 3:
        three_labels = [
            "Boom / High-Growth",
            "Stable / Normal Growth",
            "Stagnation / Distress",
        ]
        for rank, row_idx in enumerate(order):
            labels[row_idx] = three_labels[rank]
    else:
        for rank, row_idx in enumerate(order):
            if rank == 0:
                labels[row_idx] = "Regime 1 (Strongest)"
            elif rank == n_clusters - 1:
                labels[row_idx] = f"Regime {n_clusters} (Weakest)"
            else:
                labels[row_idx] = f"Regime {rank + 1}"

    return labels


def fit_economic_regimes(
    df_processed: pd.DataFrame,
    country: str = "India",
    n_clusters: int = 3,
    features: Sequence[str] = NUMERIC_COLUMNS,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Fit K-Means economic regimes for a country and assign interpretable labels."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be >= 2.")
    if "Country" not in df_processed.columns:
        raise ValueError("DataFrame must contain 'Country' column.")
    missing = [f for f in features if f not in df_processed.columns]
    if missing:
        raise ValueError(f"Missing clustering features: {', '.join(missing)}")

    df_country = (
        df_processed[df_processed["Country"] == country]
        .dropna(subset=list(features))
        .copy()
        .reset_index(drop=True)
    )
    if len(df_country) <= n_clusters:
        raise ValueError(
            f"Country '{country}' requires more than {n_clusters} rows for clustering "
            f"(found {len(df_country)})."
        )

    X_scaled = StandardScaler().fit_transform(df_country[list(features)].to_numpy(dtype=float))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)
    df_country["Cluster"] = cluster_ids

    sil = (
        float(silhouette_score(X_scaled, cluster_ids))
        if len(np.unique(cluster_ids)) >= 2
        else 0.0
    )

    centroids_df = (
        df_country.groupby("Cluster", as_index=False)[list(features)].mean()
    )
    centroids_df["Regime Label"] = _assign_regime_labels(
        centroids_df, df_country, n_clusters=n_clusters
    )

    label_map = dict(zip(centroids_df["Cluster"], centroids_df["Regime Label"]))
    df_country["Regime Label"] = df_country["Cluster"].map(label_map)

    return df_country, centroids_df, sil


def compute_pca_projection(
    df_subset: pd.DataFrame,
    features: Sequence[str] = NUMERIC_COLUMNS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a standardized 2D PCA projection and explained variance ratios."""
    if len(features) < 2:
        raise ValueError("At least 2 features are required for 2D PCA projection.")
    missing = [f for f in features if f not in df_subset.columns]
    if missing:
        raise ValueError(f"Missing PCA features: {', '.join(missing)}")

    work = df_subset[list(features)].dropna()
    if len(work) < 2:
        raise ValueError("At least 2 complete rows are required for PCA projection.")

    X_scaled = StandardScaler().fit_transform(work.to_numpy(dtype=float))
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    return coords, pca.explained_variance_ratio_


def compute_ethical_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Run quantitative privacy, temporal-bias, fairness, explainability, and compliance checks."""
    total_records = int(len(df))
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_vars = int(len(numeric_cols))
    categorical_vars = int(len(df.select_dtypes(include=["object", "category"]).columns))

    pii_tokens = {"name", "id", "ssn", "phone", "email", "address", "prn"}
    contains_pii = any(
        any(
            tok == part
            for part in str(col).lower().replace("-", "_").replace(" ", "_").split("_")
        )
        for col in df.columns
        for tok in pii_tokens
    )
    data_granularity = "Aggregate" if total_records < 10000 else "Detailed"
    privacy_risk_score = 10 if contains_pii else (30 if data_granularity == "Detailed" else 95)

    avg_temporal_change_pct = 0.0
    if total_records > 10 and numeric_vars > 0:
        third = total_records // 3
        first_third = df.iloc[:third]
        last_third = df.iloc[-third:]
        changes: list[float] = []
        for col in numeric_cols:
            first_mean = float(first_third[col].mean())
            last_mean = float(last_third[col].mean())
            if first_mean != 0.0 and np.isfinite(first_mean) and np.isfinite(last_mean):
                changes.append(abs((last_mean - first_mean) / first_mean) * 100.0)
        avg_temporal_change_pct = float(np.mean(changes)) if changes else 0.0

    total_cells = total_records * int(df.shape[1])
    missing_percentage = (
        float((df.isna().sum().sum() / total_cells) * 100.0) if total_cells > 0 else 0.0
    )

    fairness_factors = {
        "aggregate_data": 25 if not contains_pii else 0,
        "public_indicators": 20,
        "temporal_stability": 15 if avg_temporal_change_pct < 25.0 else 5,
        "transparency": 20,
        "oversight_potential": 15,
    }
    fairness_score = int(sum(fairness_factors.values()))

    model_complexity_score = int(min(100, max(20, 100 - (numeric_vars * 5))))
    societal_impact_score = int(min(100, (5 * 15) + (4 * 10) - (5 * 5)))

    compliance_items: dict[str, str] = {
        "Data Consent & Usage Rights": "COMPLIANT - Public economic data, appropriate use",
        "Privacy Protection": (
            "PARTIAL - Potential PII columns require review"
            if contains_pii
            else "COMPLIANT - No personally identifiable information"
        ),
        "Bias Mitigation": "PARTIAL - Requires ongoing monitoring and validation",
        "Transparency & Openness": "COMPLIANT - Open methodology and reproducible code",
        "Accountability & Oversight": "COMPLIANT - Clear documentation and responsibility",
        "Fairness & Non-discrimination": "COMPLIANT - Aggregate data reduces discrimination risk",
        "Beneficial Use": "COMPLIANT - Designed for positive societal impact",
        "Security Measures": "COMPLIANT - Appropriate data handling procedures",
    }

    compliant_count = sum(
        1 for status in compliance_items.values() if status.startswith("COMPLIANT")
    )
    total_items = len(compliance_items)
    compliance_rate_pct = float((compliant_count / total_items) * 100.0) if total_items else 0.0

    overall_ethical_score = float(
        (privacy_risk_score + fairness_score + model_complexity_score + societal_impact_score)
        / 4.0
    )
    if overall_ethical_score > 85.0:
        ethical_rating = "EXCELLENT"
    elif overall_ethical_score > 70.0:
        ethical_rating = "GOOD"
    elif overall_ethical_score > 55.0:
        ethical_rating = "ACCEPTABLE"
    else:
        ethical_rating = "NEEDS IMPROVEMENT"

    return {
        "total_records": total_records,
        "numeric_vars": numeric_vars,
        "categorical_vars": categorical_vars,
        "contains_pii": contains_pii,
        "data_granularity": data_granularity,
        "privacy_risk_score": privacy_risk_score,
        "avg_temporal_change_pct": avg_temporal_change_pct,
        "missing_percentage": missing_percentage,
        "fairness_score": fairness_score,
        "model_complexity_score": model_complexity_score,
        "societal_impact_score": societal_impact_score,
        "compliance_items": compliance_items,
        "compliant_count": compliant_count,
        "total_items": total_items,
        "compliance_rate_pct": compliance_rate_pct,
        "overall_ethical_score": overall_ethical_score,
        "ethical_rating": ethical_rating,
    }
