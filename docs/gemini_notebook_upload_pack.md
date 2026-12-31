# Gemini & NotebookLM Upload Pack — Global Unemployment & Macroeconomic Regimes

Use this sanitized upload pack to ground **Google Gemini** or **NotebookLM** as an accurate, citation-backed interview prep and technical Q&A assistant for the **Global Unemployment & Macroeconomic Regime Analytics** portfolio project.

---

## 1. Exact Safe Files to Upload

Upload **ONLY** the following sanitized repository files to your Gemini Gem or NotebookLM notebook:

1. `README.md` — Project framing, benchmark separation, bug-fix log, and architecture summary.
2. `src/macro_analytics.py` — Authoritative implementation of synthetic fallback, schema validation, leak-free lag engineering, `TimeSeriesSplit` modeling, `KMeans` regime labeling, PCA, and ethical audit.
3. `global_unemployment_macro_regimes.ipynb` — Unified 33-cell analytical walkthrough (Steps 0–6).
4. `streamlit_app.py` — 6-tab interactive Streamlit dashboard and sidebar CSV/benchmark controls.
5. `data/README.md` — Schema contract (`7` columns) and Kaggle sourcing instructions.
6. `tests/test_macro_analytics.py` — Unit, leakage, edge-case, and sanitization verification suite.
7. `docs/gemini_notebook_upload_pack.md` — This grounding guide and Q&A prompt bank.

### Explicitly Do NOT Upload
- Any raw Kaggle `.csv` files (`data/*.csv`)
- Any local `.env`, `.pem`, `.key`, or virtual environment directories (`.venv/`, `__pycache__/`)
- Any external personal, academic, or scratch files outside this repository

---

## 2. Grounding Summary: Verified Kaggle Benchmarks vs. Synthetic Fallback

When answering questions, Gemini / NotebookLM MUST keep these two data regimes strictly separate:

### A. Verified Original Kaggle Dataset Benchmarks (`ORIGINAL_KAGGLE_BENCHMARKS`)
- **Panel Dimensions:** `(500, 7)` raw (`10` countries × `50` observations, `2010-01-31` to `2023-11-30`) -> `(490, 10)` after leak-free per-country `shift(1)` lag engineering.
- **Unemployment Volatility (`CV% = std / mean × 100`):**
  - Lowest: **UK (`34.11%`)**, Australia (`38.04%`), USA (`39.24%`), Germany (`40.95%`), Japan (`41.11%`)
  - Highest: **China (`52.96%`)**, India (`48.92%`), Brazil (`46.65%`), Canada (`45.84%`), France (`44.19%`)
- **Per-Country `Ridge(alpha=1.0)` + `TimeSeriesSplit(n_splits=3)` Avg $R^2$:**
  - All 10 countries are negative: UK (`-0.352`), Australia (`-0.401`), India (`-0.422`), China (`-0.447`), Japan (`-0.453`), France (`-0.627`), USA (`-0.629`), Canada (`-0.743`), Germany (`-0.798`), Brazil (`-1.089`).
- **India `KMeans(n_clusters=3, random_state=42, n_init=10)` Unscaled Centroids:**
  - `Boom / High-Growth`: Unemp `4.52%`, GDP `5.91%`, Infl `5.34%`, Int `4.79%`, Stock `27,363.80`
  - `Stable / Normal Growth`: Unemp `6.93%`, GDP `-2.06%`, Infl `3.14%`, Int `3.81%`, Stock `23,614.40`
  - `Stagnation / Distress`: Unemp `8.67%`, GDP `1.91%`, Infl `6.06%`, Int `7.03%`, Stock `9,467.31`

### B. Deterministic Synthetic Fallback (`generate_synthetic_macro_data(seed=42)`)
- Triggered automatically by `load_macro_data()` whenever `data/economic_indicators_dataset_2010_2023.csv` is absent (e.g., fresh clones, CI tests, Streamlit Community Cloud).
- Generates `(500, 7)` deterministic rows (`10` countries × `50` distinct month-end dates) with bounded indicator profiles, non-Gaussian distributions, weak lag-1 unemployment correlation (`|r| < 0.35`), and negative out-of-sample Ridge $R^2$ under `TimeSeriesSplit(n_splits=3)`.
- Exact runtime numbers computed on the synthetic fallback MUST always be labeled as **synthetic fallback outputs**, never cited as Kaggle dataset measurements.

---

## 3. Targeted BA / Data Analyst / Quant-Adjacent Interview Q&A Prompts

Paste any of the prompts below into Gemini / NotebookLM to rehearse crisp, defensible answers grounded in your actual code:

1. **Leak-Free Grouped Lagging (`engineer_lag_features`)**  
   *Prompt:* "Walk me through how `engineer_lag_features` in `src/macro_analytics.py` transforms 500 rows into 490 rows without cross-country boundary leakage, and how `test_engineer_lag_features_zero_cross_country_leakage` proves it."
2. **Inside-Fold Scaling vs. Look-Ahead Bias (`evaluate_country_timeseries_models`)**  
   *Prompt:* "Why did we refactor `evaluate_country_timeseries_models` to fit `StandardScaler` strictly inside each `TimeSeriesSplit` training fold (`scale_inside_cv=True`), and why do `_resolve_default_features` and our tests explicitly block `*_MA3` and `Cluster` columns from entering regression predictors?"
3. **Explaining Negative Out-of-Sample $R^2$ to Stakeholders**  
   *Prompt:* "In a Business Analyst or Financial Analytics interview, how do I explain why all 10 countries have negative `Ridge` $R^2$ (`-0.352` UK to `-1.089` Brazil) under `TimeSeriesSplit(n_splits=3)` on `n ≈ 49`/country panels—and why reporting negative $R^2$ honestly builds credibility?"
4. **Pooled Global Regression vs. Per-Country Time-Series Validation**  
   *Prompt:* "Compare `evaluate_pooled_baseline` against `evaluate_country_timeseries_models`. Why does random `train_test_split` pooling across countries give misleadingly optimistic or confounded performance compared with chronological per-country splits?"
5. **Volatility Ranking (`CV%`) vs. Raw Standard Deviation**  
   *Prompt:* "Why did we rank job-market volatility across countries using Coefficient of Variation (`CV% = std / mean * 100`, where UK is `34.11%` and China is `52.96%` on Kaggle) instead of raw standard deviation, and how does `compute_volatility_ranking` handle zero-mean edge cases?"
6. **Weak Lag-1 Autocorrelation Diagnostic**  
   *Prompt:* "Explain the diagnostic connection between weak lag-1 unemployment correlation (`|r| < 0.30`, such as `~+0.10`) and the failure of simple linear lag models, and contrast this with how correlation thresholds (`<0.30`, `0.30–0.70`, `>=0.70`) should be communicated to non-technical executives."
7. **K-Means Regime Discovery & Deterministic Label Disambiguation (`fit_economic_regimes`)**  
   *Prompt:* "How does `fit_economic_regimes` combine standardized `KMeans` clustering, unscaled centroid interpretation, Elbow/Silhouette tuning (`tune_kmeans_clusters`), and the composite macro-health `z(GDP) - z(Unemployment)` fallback when threshold rules collide?"
8. **2D PCA Projection for Multi-Indicator Regime Communication**  
   *Prompt:* "How does `compute_pca_projection` help translate 5-dimensional macroeconomic clusters into an executive-readable 2D visualization in `streamlit_app.py`, and what caveats should I state about explained variance?"
9. **Ethical Governance & Audit Rigor (`compute_ethical_audit`)**  
   *Prompt:* "Explain the 4-pillar Responsible Data Science framework in this project and how `compute_ethical_audit` replaces superficial 100% checklists with accurate compliance accounting (`7/8 = 87.5%`, flagging `Bias Mitigation` as `PARTIAL`) plus temporal drift and PII checks."
