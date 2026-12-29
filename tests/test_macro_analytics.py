"""Black-box acceptance, unit, sanitization, and structural tests for macro_analytics."""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.macro_analytics import (  # noqa: E402
    COUNTRIES,
    LAG_FEATURES,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    compute_data_quality_report,
    compute_ethical_audit,
    compute_pca_projection,
    compute_rolling_averages,
    compute_volatility_ranking,
    engineer_lag_features,
    evaluate_country_timeseries_models,
    evaluate_pooled_baseline,
    fit_economic_regimes,
    generate_synthetic_macro_data,
    load_macro_data,
    load_uploaded_csv,
    tune_kmeans_clusters,
)


# ---------------------------------------------------------------------------
# 1. Synthetic Macroeconomic Data Generator
# ---------------------------------------------------------------------------


def test_generate_synthetic_macro_data_determinism_and_schema() -> None:
    df1 = generate_synthetic_macro_data(seed=42)
    df2 = generate_synthetic_macro_data(seed=42)
    df_other = generate_synthetic_macro_data(seed=99)

    pd.testing.assert_frame_equal(df1, df2)
    assert not df1.equals(df_other)

    assert df1.shape == (500, 7)
    assert tuple(df1.columns) == REQUIRED_COLUMNS
    assert set(df1["Country"].unique()) == set(COUNTRIES)
    assert df1["Country"].value_counts().to_dict() == {c: 50 for c in COUNTRIES}

    assert int(df1.isna().sum().sum()) == 0
    assert int(df1.duplicated().sum()) == 0
    assert int(df1.duplicated(subset=["Country", "Date"]).sum()) == 0

    parsed_dates = pd.to_datetime(df1["Date"], format="%Y-%m-%d", errors="raise")
    assert (parsed_dates == parsed_dates + pd.offsets.MonthEnd(0)).all()
    assert df1.groupby("Country")["Date"].nunique().eq(50).all()

    assert df1["Inflation Rate (%)"].between(0.0, 10.0).all()
    assert df1["GDP Growth Rate (%)"].between(-5.0, 10.0).all()
    assert df1["Unemployment Rate (%)"].between(2.0, 12.0).all()
    assert df1["Interest Rate (%)"].between(-1.0, 10.0).all()
    assert df1["Stock Index Value"].between(1000.0, 40000.0).all()


def test_generate_synthetic_macro_data_weak_lag_and_negative_ridge_r2() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    df_lagged = engineer_lag_features(df_raw)

    corr = float(
        df_lagged["Unemployment Rate (%)"].corr(df_lagged["Unemployment Rate (%)_Lag1"])
    )
    assert abs(corr) < 0.35

    ts_results = evaluate_country_timeseries_models(df_lagged, n_splits=3, alpha=1.0)
    assert len(ts_results) == len(COUNTRIES)
    assert (ts_results["Ridge Avg R2"] < 0.0).all()


def test_generate_synthetic_macro_data_invalid_count() -> None:
    with pytest.raises(ValueError):
        generate_synthetic_macro_data(seed=42, n_per_country=0)


# ---------------------------------------------------------------------------
# 2. Data Loading & Uploaded CSV Validation
# ---------------------------------------------------------------------------


def test_load_macro_data_synthetic_fallback_and_csv_mode(tmp_path: Path) -> None:
    missing_path = tmp_path / "nonexistent.csv"
    df_syn, source_syn = load_macro_data(csv_path=missing_path, seed=42)
    assert source_syn == "synthetic"
    assert df_syn.shape == (500, 7)

    valid_csv = tmp_path / "valid_macro.csv"
    df_syn.to_csv(valid_csv, index=False)
    df_csv, source_csv = load_macro_data(csv_path=valid_csv, seed=42)
    assert source_csv == "csv"
    assert df_csv.shape == (500, 7)
    assert tuple(df_csv.columns) == REQUIRED_COLUMNS


def test_load_macro_data_rejects_missing_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad_cols.csv"
    pd.DataFrame({"Date": ["2020-01-31"], "Country": ["India"]}).to_csv(
        bad_csv, index=False
    )
    with pytest.raises(ValueError, match="Missing required columns"):
        load_macro_data(csv_path=bad_csv)


def test_load_uploaded_csv_valid_bytes_and_stream() -> None:
    df_sample = generate_synthetic_macro_data(seed=42, n_per_country=5)
    csv_bytes = df_sample.to_csv(index=False).encode("utf-8")

    loaded_bytes = load_uploaded_csv(csv_bytes)
    assert loaded_bytes.shape == df_sample.shape

    stream = io.StringIO(df_sample.to_csv(index=False))
    loaded_stream = load_uploaded_csv(stream)
    assert loaded_stream.shape == df_sample.shape


def test_load_uploaded_csv_strips_column_whitespace() -> None:
    df_sample = generate_synthetic_macro_data(seed=42, n_per_country=3)
    df_spaced = df_sample.rename(columns={col: f" {col} " for col in df_sample.columns})
    csv_bytes = df_spaced.to_csv(index=False).encode("utf-8")

    loaded = load_uploaded_csv(csv_bytes)
    assert tuple(loaded.columns) == REQUIRED_COLUMNS
    assert loaded.shape == df_sample.shape


@pytest.mark.parametrize(
    "payload",
    [
        None,
        b"",
        b"   \n",
        b"Date,Country\n2020-01-31,India\n",
        b'Date,Country,"Inflation Rate (%)"\n"unclosed,India,4.5\n',
        b"\xff\xfe\x00\x00invalid_utf8",
        (
            "Date,Country,Inflation Rate (%),GDP Growth Rate (%),"
            "Unemployment Rate (%),Interest Rate (%),Stock Index Value\n"
            "not-a-date,India,5.0,6.0,7.0,4.0,20000\n"
        ).encode("utf-8"),
        (
            "Date,Country,Inflation Rate (%),GDP Growth Rate (%),"
            "Unemployment Rate (%),Interest Rate (%),Stock Index Value\n"
            "2020-01-31,India,abc,6.0,7.0,4.0,20000\n"
        ).encode("utf-8"),
        (
            "Date,Country,Inflation Rate (%),GDP Growth Rate (%),"
            "Unemployment Rate (%),Interest Rate (%),Stock Index Value\n"
            "2020-01-31,,5.0,6.0,7.0,4.0,20000\n"
        ).encode("utf-8"),
    ],
)
def test_load_uploaded_csv_rejects_invalid_inputs(payload: object) -> None:
    with pytest.raises(ValueError):
        load_uploaded_csv(payload)


# ---------------------------------------------------------------------------
# 3. Leak-Free Lag Feature Engineering
# ---------------------------------------------------------------------------


def test_engineer_lag_features_shape_and_columns() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    df_lagged = engineer_lag_features(df_raw, lag_features=LAG_FEATURES, lag_period=1)

    assert df_lagged.shape == (490, 10)
    assert int(df_lagged.isna().sum().sum()) == 0
    for feat in LAG_FEATURES:
        assert f"{feat}_Lag1" in df_lagged.columns


def test_engineer_lag_features_zero_cross_country_leakage() -> None:
    # Interleaved, out-of-chronological-order rows for two countries
    df_interleaved = pd.DataFrame(
        [
            {
                "Date": "2020-03-31",
                "Country": "CountryB",
                "Inflation Rate (%)": 4.0,
                "GDP Growth Rate (%)": 2.3,
                "Unemployment Rate (%)": 30.0,
                "Interest Rate (%)": 3.3,
                "Stock Index Value": 12000.0,
            },
            {
                "Date": "2020-02-29",
                "Country": "CountryA",
                "Inflation Rate (%)": 5.0,
                "GDP Growth Rate (%)": 1.2,
                "Unemployment Rate (%)": 99.0,
                "Interest Rate (%)": 2.2,
                "Stock Index Value": 10000.0,
            },
            {
                "Date": "2020-01-31",
                "Country": "CountryB",
                "Inflation Rate (%)": 4.1,
                "GDP Growth Rate (%)": 2.1,
                "Unemployment Rate (%)": 10.0,
                "Interest Rate (%)": 3.1,
                "Stock Index Value": 11000.0,
            },
            {
                "Date": "2020-01-31",
                "Country": "CountryA",
                "Inflation Rate (%)": 5.1,
                "GDP Growth Rate (%)": 1.1,
                "Unemployment Rate (%)": 1.0,
                "Interest Rate (%)": 2.1,
                "Stock Index Value": 9000.0,
            },
            {
                "Date": "2020-02-29",
                "Country": "CountryB",
                "Inflation Rate (%)": 4.2,
                "GDP Growth Rate (%)": 2.2,
                "Unemployment Rate (%)": 20.0,
                "Interest Rate (%)": 3.2,
                "Stock Index Value": 11500.0,
            },
        ]
    )

    lagged = engineer_lag_features(df_interleaved)
    assert len(lagged) == 3  # 1 dropped per country (2 from CountryB, 1 from CountryA)

    b_rows = lagged[lagged["Country"] == "CountryB"].sort_values("Date")
    assert b_rows["Date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-02-29",
        "2020-03-31",
    ]
    # CountryB's 2020-02-29 row must lag CountryB's 2020-01-31 (10.0), NEVER CountryA's 99.0
    assert b_rows["Unemployment Rate (%)_Lag1"].tolist() == [10.0, 20.0]

    a_rows = lagged[lagged["Country"] == "CountryA"]
    assert a_rows["Unemployment Rate (%)_Lag1"].tolist() == [1.0]


# ---------------------------------------------------------------------------
# 4. Data Quality, Rolling Averages & Volatility Ranking
# ---------------------------------------------------------------------------


def test_compute_data_quality_report() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    report = compute_data_quality_report(df_raw)

    assert report["shape"] == (500, 7)
    assert report["total_missing"] == 0
    assert report["duplicate_rows"] == 0
    assert set(report["iqr_outliers"].keys()) == set(NUMERIC_COLUMNS)
    assert set(report["shapiro_normality"].keys()) == set(NUMERIC_COLUMNS)
    for col in NUMERIC_COLUMNS:
        assert 0.0 <= report["shapiro_normality"][col]["p_value"] <= 1.0

    # Inject a clear Z-score > 3 outlier
    df_outlier = df_raw.copy()
    df_outlier.loc[0, "Unemployment Rate (%)"] = 500.0
    report_outlier = compute_data_quality_report(df_outlier)
    assert report_outlier["zscore_outlier_rows"] >= 1


def test_compute_rolling_averages_per_country_sorted() -> None:
    df_small = pd.DataFrame(
        [
            {
                "Date": "2020-02-29",
                "Country": "Alpha",
                "GDP Growth Rate (%)": 4.0,
                "Unemployment Rate (%)": 6.0,
                "Inflation Rate (%)": 2.0,
            },
            {
                "Date": "2020-01-31",
                "Country": "Beta",
                "GDP Growth Rate (%)": 100.0,
                "Unemployment Rate (%)": 100.0,
                "Inflation Rate (%)": 100.0,
            },
            {
                "Date": "2020-01-31",
                "Country": "Alpha",
                "GDP Growth Rate (%)": 2.0,
                "Unemployment Rate (%)": 4.0,
                "Inflation Rate (%)": 2.0,
            },
        ]
    )

    rolled = compute_rolling_averages(df_small, window=3)
    alpha = rolled[rolled["Country"] == "Alpha"].sort_values("Date")
    # Alpha's first date must equal itself (2.0), untouched by Beta's 100.0
    assert alpha["GDP Growth Rate (%)_MA3"].tolist() == pytest.approx([2.0, 3.0])


def test_compute_volatility_ranking_order_and_zero_mean() -> None:
    df_vol = pd.DataFrame(
        {
            "Country": ["Steady", "Steady", "Volatile", "Volatile", "ZeroMean", "ZeroMean"],
            "Unemployment Rate (%)": [5.0, 5.0, 2.0, 10.0, 0.0, 0.0],
        }
    )
    ranked = compute_volatility_ranking(df_vol)

    assert ranked["Country"].tolist()[0] == "Volatile"
    assert ranked.loc[ranked["Country"] == "Steady", "CV (%)"].iloc[0] == pytest.approx(0.0)
    assert ranked.loc[ranked["Country"] == "ZeroMean", "CV (%)"].iloc[0] == pytest.approx(0.0)
    assert ranked["CV (%)"].is_monotonic_decreasing


# ---------------------------------------------------------------------------
# 5. Modeling: Pooled Baseline & Per-Country TimeSeriesSplit
# ---------------------------------------------------------------------------


def test_modeling_excludes_derived_ma_cluster_and_regime_columns() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    df_lagged = engineer_lag_features(df_raw)

    pooled_clean = evaluate_pooled_baseline(df_lagged, random_state=42)
    ts_clean = evaluate_country_timeseries_models(df_lagged, n_splits=3, random_state=42)

    # Inject target-leaking derived columns that must be excluded by default
    df_augmented = compute_rolling_averages(df_lagged, window=3)
    df_augmented["Unemployment Rate (%)_MA3"] = df_augmented["Unemployment Rate (%)"]
    df_augmented["Cluster"] = 1
    df_augmented["Regime Label"] = "Boom / High-Growth"

    pooled_aug = evaluate_pooled_baseline(df_augmented, random_state=42)
    ts_aug = evaluate_country_timeseries_models(df_augmented, n_splits=3, random_state=42)

    pd.testing.assert_frame_equal(pooled_clean, pooled_aug)
    pd.testing.assert_frame_equal(ts_clean, ts_aug)


@pytest.mark.parametrize("n_rows", [10, 11, 12])
def test_evaluate_pooled_baseline_small_n_finite_cv_r2(n_rows: int) -> None:
    df_small = generate_synthetic_macro_data(seed=42, n_per_country=2).iloc[:n_rows].copy()
    res = evaluate_pooled_baseline(df_small, random_state=42)

    assert len(res) == 3
    metric_cols = ["Test R2", "Test RMSE", "Test MAE", "CV R2 Mean", "CV R2 Std"]
    assert np.isfinite(res[metric_cols].to_numpy()).all()


def test_evaluate_country_timeseries_models_inside_fold_scaling_and_guards() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    df_lagged = engineer_lag_features(df_raw)

    res_in = evaluate_country_timeseries_models(
        df_lagged, n_splits=3, scale_inside_cv=True
    )
    res_out = evaluate_country_timeseries_models(
        df_lagged, n_splits=3, scale_inside_cv=False
    )
    assert list(res_in.columns) == [
        "Country",
        "n_obs",
        "Ridge Avg R2",
        "Ridge Avg RMSE",
        "RF Avg R2",
        "RF Avg RMSE",
    ]
    assert np.isfinite(res_in[["Ridge Avg R2", "Ridge Avg RMSE", "RF Avg R2", "RF Avg RMSE"]].to_numpy()).all()
    assert not res_in["Ridge Avg R2"].equals(res_out["Ridge Avg R2"])

    # Guard: n_splits < 2
    with pytest.raises(ValueError, match="n_splits must be >= 2"):
        evaluate_country_timeseries_models(df_lagged, n_splits=1)

    # Guard: country with < 15 observations is skipped; if none qualify, raise ValueError
    tiny_df = df_lagged[df_lagged["Country"] == "India"].iloc[:14].copy()
    with pytest.raises(ValueError, match="sufficient observations"):
        evaluate_country_timeseries_models(tiny_df, n_splits=3)

    # Guard: mixed dataset skips tiny country and keeps valid ones
    mixed_df = pd.concat(
        [
            df_lagged[df_lagged["Country"] == "India"].iloc[:14],
            df_lagged[df_lagged["Country"] == "UK"],
        ],
        ignore_index=True,
    )
    mixed_res = evaluate_country_timeseries_models(mixed_df, n_splits=3)
    assert mixed_res["Country"].tolist() == ["UK"]

    # Guard: n_splits >= len(df_country) skips country; folds with len(y_test) < 2 skipped
    one_country = df_lagged[df_lagged["Country"] == "India"].iloc[:20].copy()
    with pytest.raises(ValueError):
        evaluate_country_timeseries_models(one_country, n_splits=20)
    with pytest.raises(ValueError):
        # 20 rows with n_splits=19 produces 1-sample test folds (< 2), all skipped cleanly
        evaluate_country_timeseries_models(one_country, n_splits=19)


# ---------------------------------------------------------------------------
# 6. K-Means Tuning, Economic Regime Labeling & PCA Projection
# ---------------------------------------------------------------------------


def test_tune_kmeans_clusters_clamping_and_validation() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    india_small = df_raw[df_raw["Country"] == "India"].iloc[:6].copy()

    tuning = tune_kmeans_clusters(india_small, k_min=2, k_max=10)
    assert tuning["k"].tolist() == [2, 3, 4, 5]
    assert tuning["Silhouette Score"].between(-1.0, 1.0).all()

    too_small = india_small.iloc[:2].copy()
    with pytest.raises(ValueError):
        tune_kmeans_clusters(too_small, k_min=2, k_max=5)


def test_fit_economic_regimes_three_distinct_labels_even_on_collision() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    df_lagged = engineer_lag_features(df_raw)

    labeled, centroids, sil = fit_economic_regimes(df_lagged, country="India", n_clusters=3)
    expected_labels = {
        "Boom / High-Growth",
        "Stable / Normal Growth",
        "Stagnation / Distress",
    }
    assert set(centroids["Regime Label"]) == expected_labels
    assert set(labeled["Regime Label"]) == expected_labels
    assert -1.0 <= sil <= 1.0

    # Constructed dataset where centroids sit close to mean (triggering threshold-rule
    # collision) so composite macro-health ranking fallback must guarantee 3 distinct labels
    collision_rows = pd.DataFrame(
        {
            "Country": ["TestLand"] * 12,
            "Inflation Rate (%)": [4.0] * 12,
            "GDP Growth Rate (%)": [2.00, 2.02, 2.01, 2.00, 2.10, 2.12, 2.11, 2.10, 1.90, 1.92, 1.91, 1.90],
            "Unemployment Rate (%)": [6.00, 6.01, 6.00, 6.02, 5.95, 5.94, 5.96, 5.95, 6.05, 6.06, 6.04, 6.05],
            "Interest Rate (%)": [3.0] * 12,
            "Stock Index Value": [10000.0] * 12,
        }
    )
    _, collision_centroids, collision_sil = fit_economic_regimes(
        collision_rows, country="TestLand", n_clusters=3
    )
    assert len(collision_centroids) == 3
    assert set(collision_centroids["Regime Label"]) == expected_labels
    assert -1.0 <= collision_sil <= 1.0


def test_fit_economic_regimes_k4_and_pca_projection() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    india = df_raw[df_raw["Country"] == "India"].copy()

    _, centroids4, _ = fit_economic_regimes(df_raw, country="India", n_clusters=4)
    assert len(centroids4) == 4
    assert centroids4["Regime Label"].nunique() == 4

    with pytest.raises(ValueError):
        fit_economic_regimes(df_raw.iloc[:3], country="Brazil", n_clusters=3)

    coords, var_ratio = compute_pca_projection(india)
    assert coords.shape == (len(india), 2)
    assert len(var_ratio) == 2
    assert float(var_ratio.sum()) <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# 7. Ethical Audit
# ---------------------------------------------------------------------------


def test_compute_ethical_audit_accurate_compliance_counts() -> None:
    df_raw = generate_synthetic_macro_data(seed=42)
    audit = compute_ethical_audit(df_raw)

    assert audit["contains_pii"] is False
    assert audit["total_items"] == 8
    assert audit["compliant_count"] == 7
    assert audit["compliance_rate_pct"] == pytest.approx(87.5)
    assert audit["compliance_rate_pct"] < 100.0

    df_with_pii = df_raw.copy()
    df_with_pii["Email"] = "anon@example.org"
    audit_pii = compute_ethical_audit(df_with_pii)
    assert audit_pii["contains_pii"] is True
    assert audit_pii["compliant_count"] == 6
    assert audit_pii["compliance_rate_pct"] == pytest.approx(75.0)


# ---------------------------------------------------------------------------
# 8. Sanitization, Omission & Structural Acceptance Checks
# ---------------------------------------------------------------------------


def test_sanitization_and_omissions() -> None:
    # Split string concatenation ensures zero literal forbidden strings in this file
    forbidden_patterns = [
        "10622415" + "95",
        "C:\\Users\\" + "harsh\\" + "Downloads",
        "C:/Users/" + "harsh/" + "Downloads",
        "see" + "ya",
        "Novy" + "Pro",
        "Leet" + "Code",
        "global-economic-indicators" + "-dataset.ipynb",
        "Unemployment_Economic_Trends_Analysis" + "_Fixed.ipynb",
        "pmpml-" + "key.pem",
        "Assignment" + "1.ipynb",
        "Pan" + "das.ipynb",
        "Untit" + "led",
        "-check" + "point.ipynb",
    ]
    excluded_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ipynb_checkpoints",
    }

    for path in REPO_ROOT.rglob("*"):
        if any(part in excluded_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue

        lower_name = path.name.lower()
        assert not lower_name.endswith(".pem"), f"Forbidden key file: {path}"
        assert not lower_name.endswith(".key"), f"Forbidden key file: {path}"
        assert lower_name != ".env", f"Forbidden .env file: {path}"
        assert not lower_name.endswith(".csv"), f"Forbidden raw CSV file: {path}"

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        lower_text = text.lower()
        for pattern in forbidden_patterns:
            assert pattern.lower() not in lower_text, (
                f"Forbidden pattern detected in {path.relative_to(REPO_ROOT)}"
            )


def test_notebook_structure_and_bug_fixes() -> None:
    nb_path = REPO_ROOT / "global_unemployment_macro_regimes.ipynb"
    assert nb_path.exists(), f"Missing unified notebook: {nb_path}"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells", [])
    assert len(cells) > 0

    forbidden_bug_phrases = [
        "usa_" + "df",
        "Skipping " + "USA",
        "very high positive " + "correlation",
        "highly predictable (" + "e.g., Japan)",
    ]

    for idx, cell in enumerate(cells):
        raw_source = cell.get("source", "")
        source_text = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)

        for phrase in forbidden_bug_phrases:
            assert phrase not in source_text, (
                f"Legacy bug phrase found in notebook cell {idx}"
            )

        for output in cell.get("outputs", []):
            output_str = json.dumps(output)
            for phrase in forbidden_bug_phrases:
                assert phrase not in output_str, (
                    f"Legacy bug phrase found in notebook cell {idx} output"
                )

        if cell.get("cell_type") == "code":
            py_lines = [
                line
                for line in source_text.splitlines()
                if not line.lstrip().startswith(("%", "!"))
            ]
            ast.parse("\n".join(py_lines), filename=f"{nb_path.name}:cell_{idx}")


def test_streamlit_app_structure() -> None:
    app_path = REPO_ROOT / "streamlit_app.py"
    assert app_path.exists(), f"Missing Streamlit app: {app_path}"

    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))

    has_st_tabs = any(
        isinstance(node, ast.Attribute) and node.attr == "tabs"
        for node in ast.walk(tree)
    )
    assert has_st_tabs, "streamlit_app.py must organize views using st.tabs"

    catches_value_error = any(
        isinstance(node, ast.ExceptHandler)
        and (
            (isinstance(node.type, ast.Name) and node.type.id == "ValueError")
            or (
                isinstance(node.type, ast.Tuple)
                and any(isinstance(elt, ast.Name) and elt.id == "ValueError" for elt in node.type.elts)
            )
        )
        for node in ast.walk(tree)
    )
    assert catches_value_error, "streamlit_app.py must catch upload ValueError gracefully"
