# Global Unemployment & Macroeconomic Regime Analytics (2010–2023)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B.svg)](https://global-unemployment-macro-regimes.streamlit.app/)
[![Pytest](https://img.shields.io/badge/Pytest-33%20Tests%20Passing-2E7D32.svg)](tests/test_macro_analytics.py)
[![Domain](https://img.shields.io/badge/Domain-Macroeconomic%20%26%20Financial%20Analytics-0A66C2.svg)](#)

> **Live Interactive Dashboard:** [Global Unemployment & Macroeconomic Regimes](https://global-unemployment-macro-regimes.streamlit.app)

A **Macroeconomic & Financial Regime Analytics** project analyzing labor-market volatility, short-horizon forecasting limits, and economic regime shifts across **10 major economies (2010–2023)**. It combines a reusable Python engine (`src/macro_analytics.py`), a unified end-to-end Jupyter notebook (`global_unemployment_macro_regimes.ipynb`), an interactive 6-tab Streamlit dashboard (`streamlit_app.py`), and an automated 33-test `pytest` suite (`tests/test_macro_analytics.py`).

| Project Snapshot | Details |
|---|---|
| **Business Domain** | Macroeconomic Risk, Labor-Market Volatility & Sovereign Regime Analysis |
| **Panel Scope** | 10 countries × 50 observations (`500 × 7` raw → `490 × 10` after leak-free per-country lag engineering) |
| **Core Tools** | Python (`pandas`, `numpy`, `scikit-learn`, `scipy`, `plotly`, `streamlit`, `pytest`) |
| **Primary Deliverable** | Leak-free time-series & clustering engine, 6-tab Streamlit dashboard, and 33 automated unit/sanitization tests |
| **Key Business Insight** | Short macro panels (`n ≈ 49`/country) fail point forecasting (all 10 countries show negative Ridge $R^2$), making **regime clustering** the right decision tool |

---

## 1. Business Context & Problem Statement

Macroeconomic analysts and risk teams often need to compare labor-market stability across countries, test whether recent indicators can predict next-period unemployment, and classify economies into actionable cyclical states (*Boom*, *Stable*, *Distress*). However, small cross-country panels frequently suffer from two common modeling traps: **data leakage** (accidentally shifting one country's last value into another country's first row, or scaling before cross-validation) and **overstated forecasts** when weak lag signals fail to beat a simple average.

This project solves both problems by building a leak-free, transparent analytics pipeline that honestly separates what the data can prove (volatility rankings and cyclical regimes) from what it cannot (short-panel point forecasting).

---

## 2. What I Did, How I Did It & Business Impact

- **Built a leak-free multi-country feature pipeline:** Consolidated exploratory notebooks into a modular Python package (`src/macro_analytics.py`) and 33-cell notebook that groups strictly by `Country`, sorts chronologically by `Date`, and applies `shift(1)` per country (`500 → 490` rows), eliminating cross-country boundary leakage.
- **Audited and fixed 7 analytical and software bugs:** Corrected a country-variable mix-up in correlation heatmaps, replaced overstated correlation language (`r ≈ +0.10`) with objective strength thresholds, moved `StandardScaler` strictly inside `TimeSeriesSplit` training folds to remove look-ahead bias, and fixed an ethical compliance calculation that had inflated scores to 100%.
- **Demonstrated honest out-of-sample model evaluation:** Benchmarked pooled regressions against per-country `TimeSeriesSplit(n_splits=3)` Ridge and Random Forest models—showing transparently that **all 10 countries yield negative out-of-sample $R^2$** (`-0.352` UK to `-1.089` Brazil) so decision-makers avoid trusting fragile point forecasts.
- **Engineered interpretable macroeconomic regime discovery:** Applied standardized `KMeans` clustering (tuned via Elbow Inertia and Silhouette score) with 2D PCA visualization to classify country periods into *Boom / High-Growth*, *Stable / Normal Growth*, and *Stagnation / Distress* regimes.
- **Delivered an interactive management dashboard & automated test suite:** Built a 6-tab Streamlit app with CSV upload validation and a deterministic synthetic fallback (`seed=42`), backed by **33 passing `pytest` tests** guarding against data leakage, schema errors, and privacy issues.

### Key Findings & Management Decisions Supported

| Analytical Question | Verified Kaggle Benchmark Finding | Management Takeaway |
|---|---|---|
| **Which labor markets are most volatile?** | Lowest `CV%`: **UK (`34.11%`)**, Australia (`38.04%`), USA (`39.24%`). Highest `CV%`: **China (`52.96%`)**, India (`48.92%`), Brazil (`46.65%`) | Use `CV%` (relative volatility) rather than raw standard deviation when setting country risk buffers |
| **Can 1-step lags reliably forecast unemployment?** | Per-country `Ridge(alpha=1.0)` `TimeSeriesSplit(3)` avg $R^2$ is **negative for all 10 countries** (`-0.352` to `-1.089`) | Do not deploy automated point forecasts on short (`n ≈ 49`) macro panels; rely on regime monitoring instead |
| **How do India's macro regimes separate?** | **Boom:** Unemp `4.52%`, GDP `5.91%`, Stock `27,364` · **Stable:** Unemp `6.93%`, GDP `-2.06%`, Stock `23,614` · **Distress:** Unemp `8.67%`, Inflation `6.06%`, Stock `9,467` | Track shifts across the 5 indicators together to spot early transitions into high-inflation/high-unemployment stress |

---

## 3. End-to-End Analytical Workflow

```mermaid
flowchart LR
    A["1. Data Ingestion<br/>Kaggle CSV or<br/>Synthetic Fallback (500×7)"] --> B["2. Quality & Diagnostics<br/>Missingness, IQR/Z Outliers<br/>Shapiro-Wilk Normality"]
    B --> C["3. Leak-Free Features<br/>Per-Country Sort + shift(1)<br/>490×10 Lagged Panel + MA(3)"]
    C --> D["4. Honest Time-Series CV<br/>TimeSeriesSplit + Inside-Fold<br/>StandardScaler (Ridge & RF)"]
    C --> E["5. Unsupervised Regimes<br/>K-Means (Elbow/Silhouette)<br/>+ 2D PCA Projection"]
    D --> F["6. Governance & Delivery<br/>Ethical Audit + 6-Tab Streamlit<br/>+ 33 Pytest Checks"]
    E --> F
```

1. **Data Loading & Transparency:** Automatically loads `data/economic_indicators_dataset_2010_2023.csv` when present, validates user-uploaded CSVs in the Streamlit sidebar, or falls back to a deterministic synthetic panel (`seed=42`) while displaying a clear active-source banner.
2. **Exploratory & Quality Diagnostics:** Computes missingness, duplicate checks, `1.5 × IQR` and `|Z| > 3` outlier counts, Shapiro-Wilk normality tests, 3-period rolling averages, and cross-country `CV%` rankings.
3. **Leak-Free Feature Engineering:** Sorts chronologically within each country before lagging `Unemployment Rate (%)`, `Interest Rate (%)`, and `GDP Growth Rate (%)`, ensuring zero cross-country bleed.
4. **Honest Forecasting Evaluation:** Runs per-country `TimeSeriesSplit` with `StandardScaler` fitted strictly inside each training fold, comparing Ridge and Random Forest against a naive mean baseline ($R^2 = 0.00$) and the unattained `0.70` viability bar.
5. **Regime Clustering & Ethical Audit:** Segments country cycles using K-Means + PCA and evaluates 8 quantitative ethical governance criteria (privacy, drift, fairness, explainability).

---

## 4. Key Concepts Explained Simply

- **Coefficient of Variation (`CV%`):** Measures volatility relative to the average (`Std Dev ÷ Mean × 100`), letting you fairly compare unemployment swings across countries with very different baseline rates.
- **Leak-Free Lag Engineering (`shift(1)` per country):** Uses last period's values to predict today's values strictly within each country so future data or another country's numbers never sneak into the model.
- **`TimeSeriesSplit` & Inside-Fold Scaling:** A chronological validation method that always trains on earlier dates and tests on later dates, fitting feature scalers only on past data to prevent look-ahead bias.
- **Negative Out-of-Sample $R^2$:** Means a model's predictions are less accurate than simply guessing the historical average—an honest warning that the dataset is too small or noisy for reliable point forecasting.
- **K-Means Regime Clustering & Silhouette Score:** Groups similar economic periods into distinct states (Boom, Stable, Distress); the Silhouette Score (`-1` to `+1`) checks how cleanly separated those groups are.
- **PCA (Principal Component Analysis):** Compresses 5 macroeconomic indicators into 2 summary axes (`PC1` and `PC2`) so clusters can be visualized on a simple 2D scatter plot.

---

## 5. Operating Modes & Verified Kaggle Benchmarks

Raw Kaggle `.csv` files are excluded via `.gitignore` to respect dataset redistribution boundaries while keeping the app runnable anywhere.

| Operating Mode | Trigger Condition | Behavior |
|---|---|---|
| **Local Kaggle CSV (`csv`)** | `data/economic_indicators_dataset_2010_2023.csv` exists (or valid CSV uploaded in sidebar) | Runs full pipeline on the original `500 × 7` → `490 × 10` dataset. |
| **Deterministic Synthetic Fallback (`synthetic`)** | No CSV found in `data/` | `load_macro_data(seed=42)` generates a bounded `500 × 7` panel preserving weak lag-1 autocorrelation (`\|r\| < 0.35`) and honest negative Ridge $R^2$. |

Both the notebook and `streamlit_app.py` clearly label the active data source and never report synthetic fallback numbers as original Kaggle measurements. Reference Kaggle constants are preserved in `ORIGINAL_KAGGLE_BENCHMARKS` inside [src/macro_analytics.py](src/macro_analytics.py).

---

## 6. Repository Structure & Quick Start

```text
Global-Unemployment-Macro-Regimes/
├── data/
│   ├── .gitkeep
│   └── README.md                             # Instructions to place optional Kaggle CSV
├── docs/
│   ├── gemini_notebook_upload_pack.md
│   └── showcase_and_git_plan.md
├── src/
│   ├── __init__.py
│   └── macro_analytics.py                    # Core data, CV, K-Means, PCA & audit engine
├── tests/
│   ├── __init__.py
│   └── test_macro_analytics.py               # 33 automated unit, leakage & sanitization tests
├── global_unemployment_macro_regimes.ipynb   # Unified 33-cell end-to-end notebook
├── streamlit_app.py                          # 6-tab interactive Streamlit dashboard
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

### Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the 33-test automated verification suite
pytest -v tests/

# 3. Launch the 6-tab interactive dashboard
streamlit run streamlit_app.py
```

*(Optional)* Follow [data/README.md](data/README.md) to place `economic_indicators_dataset_2010_2023.csv` in `data/` to run against the original Kaggle file instead of the synthetic fallback.

---

## 7. Responsible Data Science & Governance Note

- **Zero PII:** All indicators are national-level macroeconomic aggregates (`Inflation`, `GDP Growth`, `Unemployment`, `Interest Rate`, `Stock Index`).
- **Scope & Limitations:** National averages mask regional and informal-sector disparities, and short panels (`n ≈ 49` per country) are sensitive to structural shocks. Outputs are designed for exploratory risk triage and executive decision support—not automated fiscal or monetary execution.
