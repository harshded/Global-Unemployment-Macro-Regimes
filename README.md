# Global Unemployment & Macroeconomic Regime Analytics (2010–2023)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B.svg)](https://global-unemployment-macro-regimes.streamlit.app/)
[![License: Portfolio](https://img.shields.io/badge/Focus-Macroeconomic%20%26%20Financial%20Analytics-0A66C2.svg)](#)

> **Live Interactive Dashboard:** [`https://global-unemployment-macro-regimes.streamlit.app`](https://global-unemployment-macro-regimes.streamlit.app)  
> **Repository:** [`https://github.com/harshded/Global-Unemployment-Macro-Regimes`](https://github.com/harshded/Global-Unemployment-Macro-Regimes)

A **Macroeconomic & Financial Regime Analytics** portfolio project built for **Business Analyst / Data Analyst** and **Financial Analytics / Quant-adjacent** roles. It combines a reusable Python analytics engine (`src/macro_analytics.py`), a unified end-to-end Jupyter notebook (`global_unemployment_macro_regimes.ipynb`), an interactive 6-tab Streamlit dashboard (`streamlit_app.py`), and an automated unit/sanitization test suite (`tests/test_macro_analytics.py`).

---

## Executive Impact & Contribution Highlights

- **Consolidated** fragmented exploratory notebooks into a clean, leak-free **33-cell Python pipeline** (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`) with grouped per-country lag engineering and chronological `TimeSeriesSplit` validation.
- **Audited & Fixed** three critical analytical bugs (country-variable mix-up, overstated correlation prose, and negative-$R^2$ narrative contradiction), demonstrating honest reporting when weak macro lags fail to beat naive baselines.
- **Engineered** K-Means + PCA macroeconomic regime clustering, a 6-tab **Streamlit Macro Regimes App**, and a **33-test `pytest` suite (33/33 passed)** verifying zero cross-country or target leakage.

---

## Executive Summary & Analytical Positioning

Macroeconomic decision-making across sovereign markets requires separating **structural labor-market volatility**, **short-horizon forecasting limits**, and **interpretable cyclical regimes**. Across a 10-country panel (`2010–2023`, 50 observations per country, `500 × 7` raw -> `490 × 10` after leak-free per-country `shift(1)` lag engineering), this project demonstrates:

1. **Leak-Free Panel Feature Engineering:** Grouping strictly by `Country`, sorting chronologically by `Date`, and lagging indicators (`Unemployment Rate (%)`, `Interest Rate (%)`, `GDP Growth Rate (%)`) per country so no country's final period ever leaks into another country's `Lag1` row (`500 -> 490` rows).
2. **Relative Labor-Market Volatility (`CV%`):** Ranking cross-country unemployment dispersion using Coefficient of Variation (`std / mean × 100`) alongside 3-period chronological rolling averages.
3. **Methodological Honesty in Small-Sample Forecasting:** Comparing pooled regressions against per-country `TimeSeriesSplit(n_splits=3)` with **inside-fold `StandardScaler`** (`Ridge` & `RandomForestRegressor`)—showing transparently why short, non-stationary macro panels (`n ≈ 49` per country) yield **negative out-of-sample $R^2$** rather than forcing overstated predictive claims.
4. **Unsupervised Economic Regime Discovery (`KMeans` + PCA):** Segmenting country-level macro states into deterministic, interpretable regimes (*Boom / High-Growth*, *Stable / Normal Growth*, *Stagnation / Distress*) tuned via Elbow Inertia and Silhouette scoring.
5. **Responsible Data Science & Ethical Governance:** Quantitative auditing for PII absence, temporal drift, fairness, explainability, and compliance rate.

---

## Verified Original Kaggle Benchmarks vs. Deterministic Synthetic Fallback

To respect dataset redistribution boundaries while keeping the repository 100% runnable out-of-the-box (including on Streamlit Community Cloud), raw Kaggle `.csv` files are excluded via `.gitignore`.

| Operating Mode | Trigger Condition | Purpose & Reporting Rule |
|---|---|---|
| **Local Kaggle CSV (`csv`)** | `data/economic_indicators_dataset_2010_2023.csv` exists (or valid CSV uploaded in Streamlit sidebar) | Runs the full pipeline on the original 10-country Kaggle dataset (`500 × 7` -> `490 × 10`). |
| **Deterministic Synthetic Fallback (`synthetic`)** | No CSV present under `data/` | `src.macro_analytics.load_macro_data(seed=42)` generates a bounded `500 × 7` synthetic panel (`10` countries × `50` distinct month-end dates) calibrated to preserve non-Gaussian shapes, weak lag-1 autocorrelation (`\|r\| < 0.35`), and honest negative Ridge $R^2$. |

**Scientific Honesty Policy:** Both the notebook and `streamlit_app.py` display an active data-source banner and never present synthetic fallback metrics as original Kaggle measurements.

### Verified Original Kaggle Dataset Benchmarks (Reference Constants)

Observed directly on the original Kaggle `economic_indicators_dataset_2010_2023.csv` dataset (`ORIGINAL_KAGGLE_BENCHMARKS` in `src/macro_analytics.py`):

- **Unemployment Volatility (`CV%`, 490 lagged rows):**
  - Lowest volatility: **UK (`34.11%`)**, Australia (`38.04%`), USA (`39.24%`), Germany (`40.95%`), Japan (`41.11%`)
  - Highest volatility: **China (`52.96%`)**, India (`48.92%`), Brazil (`46.65%`), Canada (`45.84%`), France (`44.19%`)
- **Per-Country `Ridge(alpha=1.0)` + `TimeSeriesSplit(n_splits=3)` Avg $R^2$ (All 10 Negative):**
  - Least negative to most negative: **UK (`-0.352`)**, Australia (`-0.401`), India (`-0.422`), China (`-0.447`), Japan (`-0.453`), France (`-0.627`), USA (`-0.629`), Canada (`-0.743`), Germany (`-0.798`), **Brazil (`-1.089`)**
- **India `KMeans(n_clusters=3, random_state=42, n_init=10)` Unscaled Centroids:**
  - **Boom / High-Growth:** Unemployment `4.52%`, GDP Growth `5.91%`, Inflation `5.34%`, Interest Rate `4.79%`, Stock Index `27,363.80`
  - **Stable / Normal Growth:** Unemployment `6.93%`, GDP Growth `-2.06%`, Inflation `3.14%`, Interest Rate `3.81%`, Stock Index `23,614.40`
  - **Stagnation / Distress:** Unemployment `8.67%`, GDP Growth `1.91%`, Inflation `6.06%`, Interest Rate `7.03%`, Stock Index `9,467.31`

---

## Engineering & Analytical Rigor Fixes

During consolidation of the exploratory coursework notebooks into a production-ready portfolio codebase, the following analytical and software defects were resolved and regression-tested:

1. **Path Portability & Synthetic Fallback:** Replaced hardcoded local user machine paths with relative `data/economic_indicators_dataset_2010_2023.csv` resolution plus a deterministic (`seed=42`) synthetic generator and schema-validated Streamlit upload handler (`load_uploaded_csv`).
2. **Focus-Country Variable & Message Consistency (Cell 15 fix):** Corrected the India correlation heatmap variable naming (`india_df`) and skip message so country labels and diagnostics match.
3. **Correlation Magnitude Honesty (Cell 19 fix):** Replaced overstated interpretation of weak `~ +0.10` lag-1 correlation with dynamic threshold classification (`|r| < 0.30` weak/negligible, `0.30–0.70` moderate, `>= 0.70` strong).
4. **Honest Negative-$R^2$ Alignment (Cell 25 & Summary fix):** Aligned narrative conclusions strictly with empirical cross-validation tables—reporting that all 10 countries exhibit negative out-of-sample $R^2$ on `n ≈ 49`/country panels and labeling `R² = 0.70` clearly as an unattained viability benchmark.
5. **Inside-Fold Scaling (Look-Ahead Leakage Fix):** Moved `StandardScaler` strictly inside `TimeSeriesSplit` training folds (`scale_inside_cv=True`) and explicitly excluded derived rolling-average (`*_MA*`), `Cluster`, and `Regime Label` columns from default model predictors.
6. **Schema-Aligned Rolling & Regime Labeling:** Fixed broken underscore column references in per-country 3-period rolling averages and added deterministic composite macro-health ranking (`z(GDP) - z(Unemployment)`) fallback for `KMeans(n_clusters=3)` so all 3 regimes receive distinct labels even under centroid threshold collisions.
7. **Accurate Ethical Compliance Accounting:** Replaced a broken empty-prefix string check that inflated compliance to 100% with explicit `"COMPLIANT"` vs. `"PARTIAL"` evaluation (`7/8 = 87.5%` on clean aggregate macro data) and dynamic score rendering.

---

## Repository Layout

```text
06-global-unemployment-macro-regimes/
├── .gitignore
├── README.md
├── requirements.txt
├── streamlit_app.py
├── global_unemployment_macro_regimes.ipynb
├── data/
│   ├── .gitkeep
│   └── README.md
├── docs/
│   ├── gemini_notebook_upload_pack.md
│   └── showcase_and_git_plan.md
├── src/
│   ├── __init__.py
│   └── macro_analytics.py
└── tests/
    ├── __init__.py
    └── test_macro_analytics.py
```

---

## Quickstart & Verification Commands

### 1. Environment Setup
```bash
git clone https://github.com/<your-github-username>/global-unemployment-macro-regimes.git
cd global-unemployment-macro-regimes
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* To run against the original Kaggle dataset instead of the synthetic fallback, follow [`data/README.md`](data/README.md) to place `economic_indicators_dataset_2010_2023.csv` inside `data/`.

### 2. Launch the Interactive Streamlit Dashboard
```bash
streamlit run streamlit_app.py
```
The dashboard renders 6 structured tabs:
1. **Executive Overview** (data-source banner, shape `500 -> 490`, horizon, preview)
2. **Comparative Macro EDA & Volatility** (trends, 3-period rolling averages, `CV%` ranking, stock index, correlation heatmap & lag-1 diagnostic)
3. **Data Quality & Diagnostics** (missingness, duplicates, `1.5 × IQR` & `|Z| > 3` outliers, Shapiro-Wilk normality, Raw vs. `StandardScaler` vs. `MinMaxScaler`)
4. **Time-Series Regression & Honest $R^2$** (global pooled baseline vs. per-country `TimeSeriesSplit` Ridge & Random Forest)
5. **K-Means Economic Regimes & PCA** (Elbow/Silhouette tuning, unscaled centroids, regime counts, 2D PCA projection)
6. **Ethical Audit & Governance** (4-pillar framework + quantitative compliance checklist)

### 3. Execute the Unified Notebook
```bash
jupyter lab global_unemployment_macro_regimes.ipynb
# Or headless end-to-end execution:
jupyter nbconvert --to notebook --execute --inplace global_unemployment_macro_regimes.ipynb
```

### 4. Run Automated Unit & Sanitization Tests
```bash
pytest -v tests/
```

---

## Responsible Data Science & Ethics Note

- **Aggregate Macro Scope (Zero PII):** All indicators represent country-level aggregates (`Inflation Rate (%)`, `GDP Growth Rate (%)`, `Unemployment Rate (%)`, `Interest Rate (%)`, `Stock Index Value`) with zero individual-level identifiers.
- **Aggregation & Regime-Shift Limits:** National averages mask sub-national regional disparities and informal labor dynamics; short panels (`n ≈ 49` per country) are vulnerable to structural breaks (e.g., pandemic-era shocks).
- **Human-in-the-Loop Decision Support:** Outputs—especially unsupervised `KMeans` regimes and negative-$R^2$ diagnostic forecasts—are designed strictly for exploratory macro triage and risk communication, never automated fiscal or monetary execution.