# Data Directory & Kaggle Sourcing Instructions

Raw Kaggle CSV files are excluded from version control via `.gitignore` (`data/*.csv`) to respect dataset redistribution boundaries and keep the repository lightweight.

## How to Use the Original Kaggle Dataset Locally

1. Download **`economic_indicators_dataset_2010_2023.csv`** from Kaggle (Global Economic Indicators Dataset 2010–2023).
2. Place the file directly inside this `data/` folder:
   ```text
   data/economic_indicators_dataset_2010_2023.csv
   ```
3. Both `global_unemployment_macro_regimes.ipynb` and `streamlit_app.py` automatically detect `data/economic_indicators_dataset_2010_2023.csv` when present (or you can upload a schema-compatible CSV in the Streamlit sidebar).

## Required Dataset Schema (7 Columns)

| Column | Expected Type | Notes |
|---|---|---|
| `Date` | ISO-8601 date string (`YYYY-MM-DD`) | Parsed to `datetime64[ns]`; spans `2010-01-31` to `2023-11-30` |
| `Country` | String | Non-empty country name (10 countries in canonical panel) |
| `Inflation Rate (%)` | Float | Annualized inflation rate (%) |
| `GDP Growth Rate (%)` | Float | GDP growth rate (%) |
| `Unemployment Rate (%)` | Float | Unemployment rate (%) |
| `Interest Rate (%)` | Float | Policy / benchmark interest rate (%) |
| `Stock Index Value` | Float | Equity market index level |

## Automatic Deterministic Synthetic Fallback

When `data/economic_indicators_dataset_2010_2023.csv` is absent (e.g., on a fresh clone or Streamlit Community Cloud deployment), `src.macro_analytics.load_macro_data()` automatically generates a deterministic (`seed=42`) `500 × 7` synthetic macroeconomic panel (`10` countries × `50` distinct month-end dates) matching the schema above.

All outputs clearly distinguish **Verified Original Kaggle Dataset Benchmarks** from **Runtime Synthetic Fallback Metrics** so baseline historical benchmarks are never conflated with synthetic runs.
