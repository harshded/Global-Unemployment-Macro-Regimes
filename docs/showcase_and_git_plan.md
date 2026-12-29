# 4-Part Portfolio Showcase & Local Git Push Plan

This document outlines the deployment and showcase roadmap for **Global Unemployment & Macroeconomic Regime Analytics (2010–2023)** across **active, industry-standard platforms**, followed by copy-paste PowerShell commands for local repository initialization and publishing.

---

## 1. 4-Part Showcase Plan (Active Platforms Only)

### Part 1 — GitHub (Canonical Codebase & Engineering Proof)
- **Target URL (Placeholder):** `https://github.com/<your-github-username>/global-unemployment-macro-regimes`
- **What to Highlight:**
  - Clean modular separation: `src/macro_analytics.py` (reusable analytics engine), `global_unemployment_macro_regimes.ipynb` (narrative walkthrough), `streamlit_app.py` (interactive product), and `tests/test_macro_analytics.py` (leakage, edge-case, and sanitization tests).
  - Explicit `.gitignore` exclusion of raw Kaggle `.csv` files (`data/*.csv`) paired with `data/README.md` and deterministic (`seed=42`) fallback so recruiters can clone and run `pytest -v tests/` or `streamlit run streamlit_app.py` in under 60 seconds.
  - Repository description & GitHub topics: `macroeconomics`, `time-series`, `kmeans-clustering`, `streamlit`, `financial-analytics`, `scikit-learn`.

### Part 2 — Streamlit Community Cloud (Live Interactive Product)
- **Platform:** `https://share.streamlit.io`
- **Target Live URL (Placeholder):** `https://<your-app-name>.streamlit.app`
- **Deployment Settings:**
  - Repository: `<your-github-username>/global-unemployment-macro-regimes`
  - Branch: `main`
  - Main file path: `streamlit_app.py`
  - Dependencies: `requirements.txt` (runs automatically out-of-the-box using the deterministic synthetic fallback, while supporting user CSV upload in the sidebar).
- **Post-Deploy Step:** Replace `https://<your-app-name>.streamlit.app` and `<your-github-username>` placeholders in `README.md` with your live deployed URLs.

### Part 3 — Kaggle Notebooks (Real-Data Benchmark Execution)
- **Platform:** Kaggle Notebooks (`https://www.kaggle.com/code`)
- **Workflow:**
  1. Create a new Kaggle Notebook attached to the **Global Economic Indicators Dataset (2010–2023)** (`economic_indicators_dataset_2010_2023.csv`).
  2. Upload or copy `global_unemployment_macro_regimes.ipynb` (pointing `DEFAULT_DATA_PATH` / `/kaggle/input/.../economic_indicators_dataset_2010_2023.csv` to the attached dataset) and `src/macro_analytics.py`.
  3. Run **Save & Run All (Commit)** so the public Kaggle notebook displays the executed **Verified Original Kaggle Dataset Benchmarks** (`UK 34.11%` – `China 52.96%` CV%, honest negative Ridge $R^2$ `-0.352` to `-1.089`, and India K-Means `k=3` centroids).
  4. Cross-link the Kaggle Notebook URL in your GitHub `README.md` and LinkedIn post.

### Part 4 — Maven Analytics Showcase, GitHub Pages & LinkedIn (Case-Study Storytelling)
- **Maven Analytics Showcase & LinkedIn Featured Post:**
  - Publish a concise **Macroeconomic & Financial Regime Analytics** case study featuring 3–4 crisp screenshots from the Streamlit dashboard (CV% Volatility Ranking, Honest Negative-$R^2$ `TimeSeriesSplit` comparison, India 2D PCA Regime Clusters, and Ethical Audit Scorecard).
  - Lead with analytical maturity: *"Why negative out-of-sample $R^2$ on short macro panels (`n ≈ 49`/country) matters more than chasing overfit metrics—and how K-Means regime discovery turns noisy indicators into actionable risk segmentation."*
- **Optional GitHub Pages Static Notebook View:**
  - Export a static HTML report (`jupyter nbconvert --to html global_unemployment_macro_regimes.ipynb --output-dir docs`) and serve via GitHub Pages for zero-install recruiter reading alongside the live Streamlit app.

---

## 2. 0-Credit Local `git` & `gh` PowerShell Push Commands

> **Note:** These commands are provided for you to run locally in Windows PowerShell when you are ready to publish. **Do not commit raw Kaggle `.csv` files** (`.gitignore` already excludes `data/*.csv`).

### Option A: Using GitHub CLI (`gh`) — Recommended
```powershell
# 1. Navigate to the staging project folder
cd "<path-to>\06-global-unemployment-macro-regimes"

# 2. Verify tests and ensure no raw CSVs or caches are staged
git init -b main
git status

# 3. Stage and commit all sanitized portfolio deliverables
git add .
git commit -m "feat: add Global Unemployment & Macroeconomic Regime Analytics showcase"

# 4. Create the public GitHub repository and push main (requires prior `gh auth login`)
gh repo create "<your-github-username>/global-unemployment-macro-regimes" `
  --public `
  --source . `
  --remote origin `
  --description "Macroeconomic & Financial Regime Analytics: leak-free lagged TimeSeriesSplit modeling, CV% volatility, K-Means regimes, and Streamlit dashboard" `
  --push
```

### Option B: Standard `git` Remote Push (if creating the repo in the GitHub Web UI)
```powershell
cd "<path-to>\06-global-unemployment-macro-regimes"

git init -b main
git add .
git commit -m "feat: add Global Unemployment & Macroeconomic Regime Analytics showcase"

git remote add origin "https://github.com/<your-github-username>/global-unemployment-macro-regimes.git"
git push -u origin main
```

### Pre-Push Local Verification Checklist (PowerShell)
```powershell
# Confirm no forbidden files or raw CSVs exist before pushing
Get-ChildItem -Recurse -Include *.csv,*.pem,*.key,.env

# Run automated unit and sanitization tests (using your Python environment with pytest installed)
pytest -v tests/
```
