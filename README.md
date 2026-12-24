# Brand-to-Generic Price Gap Auditor for Indian Medicines

An end-to-end Python pipeline, explainable ML system, **tool-calling AI agent**, and interactive Streamlit web application that audits Indian medicine prices across **256K+ branded SKUs** and the **official Dec 2026 PMBI Jan Aushadhi MRP list** — complete with 3-way benchmarking, **XGBoost + SHAP** explanations, live web-price fallback, and clinical safety guardrails.

> **Safety Disclaimer:** Informational price comparison only (based on the 2025 branded market snapshot and official Dec 2026 PMBI Jan Aushadhi MRP list). **Always consult a doctor or pharmacist before switching medicines.**

---

## Key Features

### 1. Data Parsing & Normalization
- **Official PMBI PDF Parser (`src/00_parse_pmbi_pdf.py`)**: Extracts all **2,453** items from the Dec 2026 PMBI Jan Aushadhi Product & MRP PDF using `pdfplumber` anchor-based coordinate clustering (0 sequence gaps, 0 missing MRPs).
- **Composition & Pack Normalization (`src/01_clean_and_parse.py`)**:
  - Dynamically parses the **2025 Kaggle Indian Medicines CSV** (`348,211` raw rows → `256,626` deduplicated SKUs, including recovering exact fields from `Product Name` where `Type of Medicine`/`Composition` are `NaN`).
  - Standardizes salt spellings (`amoxycillin` → `amoxicillin`), strips pharmacopoeia/salt/release modifiers (`IP`, `BP`, `USP`, `HCl`, `Sodium`, `w/w`, `w/v`, `gastro-resistant`, etc.), and sorts FDCs alphabetically into canonical `comp_key` IDs.
  - Parses heterogeneous pack sizes into numeric `pack_units` and normalized `dosage_form` to compute pack-size-agnostic `price_per_unit`.

### 2. Hybrid Matching & 3-Way Benchmarking
- **Two-Stage Hybrid Matcher (`src/02_match_and_score.py`)**:
  - *Stage 1 (Exact Match)*: Identical `(comp_key, dosage_form)` (`confidence = 1.0`).
  - *Stage 2 (Fuzzy Fallback)*: `rapidfuzz` `token_sort_ratio >= 88` within the same `dosage_form` with a **sorted strength-signature safety guard** (prevents equating `250mg` with `500mg`).
  - Benchmarks every medicine against both the **cheapest open-market equivalent** and **Jan Aushadhi MRP**, flagging cases where an open-market generic beats Jan Aushadhi.

### 3. Explainable ML Driver Model & Evaluation
- **XGBoost vs. Linear Baseline (`src/03_driver_model.py`)**: Trains Ridge Regression and **XGBoost Regressor** using **strictly non-price features** (`manufacturer_freq`, `manufacturer_top`, `competing_brand_count`, `dosage_form`, `num_ingredients`, `is_fdc`, `therapeutic_category`) to predict `log(price_premium_ratio)`, explained with global **SHAP (`TreeExplainer`)** plots.
- **Evaluation & Ablation (`src/evaluate.py`)**: Validates Precision, Recall, and F1 on `data/jan-aushadhi-brand-savings-list.csv` (`362` ground-truth rows) and compares Exact-only vs. Exact+Fuzzy coverage.

### 4. Dual-Mode Agentic AI Auditor (`src/agent_tools.py`, `src/agent.py`)
- **4 Grounded Python Tools** (prevents hallucinated prices):
  - `lookup_medicine_price(medicine_name)` — 3-way benchmark, `comp_key`, match confidence, and safety flags.
  - `find_alternatives(comp_key, dosage_form, top_k)` — cheapest open-market equivalents and PMBI Jan Aushadhi listing.
  - `explain_price_anomaly(medicine_name)` — XGBoost predicted vs. actual markup ratio + local SHAP drivers.
  - `audit_prescription_text(raw_text)` — parses multi-drug prescriptions, calculates total/annualized savings, and flags verification items.
- **Dual Execution Mode**:
  - **Gemini Tool-Calling Mode** (`google-genai`, `gemini-2.5-flash` / `gemini-2.0-flash`) when a `GEMINI_API_KEY` is provided.
  - **Offline Deterministic Fallback** — runs the exact same grounded Python tools without an API key so the demo never breaks.
- **Live Web-Price Fallback**: Uses Gemini **Google Search grounding** (`fetch_live_price_web`) with clickable source citations whenever a medicine is missing from the 2025 dataset or suspected to have an outdated MRP (plus direct Tata 1mg / PharmEasy / Apollo / Netmeds search links even offline).

### 5. Medical-Safety Guardrails
- **High-Caution Fuzzy Match Flag**: Automatically warns when `confidence < 0.92`, ingredient count differs, or strength is missing (e.g., catches look-alike pairs like `terazosin:5mg` vs. `prazosin:5mg` and missing-strength matches like `clindamycin` → `clindamycin:1%`).
- **Pack-Unit Outlier Detection**: Flags extreme unit-dose ratios (`> 50×`) caused by vial-vs-mL or L-vs-mL differences.
- **High-Risk Form Warnings**: Explicit physician/pharmacist cautions for `injection` and `inhaler` formulations.
- **Safe API Key Persistence**: Optional Gemini API key is stored locally in gitignored `.streamlit/local_key.json` (with **Save Key** / **Forget** buttons in the sidebar; environment variable `GEMINI_API_KEY` takes priority). Never committed to Git.

### 6. Interactive Streamlit Web App (`app.py`)
- **Tab 1 — Medicine Lookup**: Search + quick chips, match confidence badge, safety warnings, 3-way unit-dose KPIs, Plotly bar chart, cheapest open-market alternatives, and live web-price verifier.
- **Tab 2 — Market Insights**: Interactive Plotly charts (category, manufacturer, ratio distribution, cheapest source split), Ridge vs. XGBoost metrics, and global SHAP plots.
- **Tab 3 — Methodology & Evaluation**: Visual 4-step pipeline overview, dataset counts, ablation study table, fuzzy match quality audit, and Precision/Recall/F1 metrics.
- **Tab 4 — AI Auditor Agent**: Multi-drug prescription audit & SHAP anomaly Q&A, downloadable `.md` report/checklist, live web fallback for unmatched drugs, and expandable **Tool-Call Trace**.

---

## Project Structure

```text
COST_AUDITOR/
├── data/
│   ├── India Medicines and Drug Info Dataset.csv   # 2025 Kaggle branded medicines (~348K rows, Git LFS)
│   ├── Product List.pdf                            # Official Dec 2026 PMBI Jan Aushadhi MRP PDF (2,453 items)
│   ├── jan-aushadhi-brand-savings-list.csv         # Ground-truth validation set (362 rows)
│   ├── indian_medicine_data.csv                    # Legacy branded dataset (fallback)
│   └── jan-aushadhi-generic-medicines-list.csv     # Legacy Jan Aushadhi CSV (fallback)
├── src/
│   ├── 00_parse_pmbi_pdf.py                        # Parses PMBI PDF -> outputs/jan_aushadhi_2026.csv
│   ├── 01_clean_and_parse.py                       # Cleans & normalizes branded + Jan Aushadhi tables
│   ├── 02_match_and_score.py                       # Two-stage hybrid matcher + 3-way price scoring
│   ├── 03_driver_model.py                          # Ridge vs XGBoost + SHAP explanations
│   ├── evaluate.py                                 # Ground-truth eval (P/R/F1) + ablation study
│   ├── agent_tools.py                              # Grounded Python tools & clinical safety flags
│   └── agent.py                                    # Gemini tool-calling, offline fallback & live web lookup
├── outputs/
│   ├── jan_aushadhi_2026.csv
│   ├── cleaned_branded.csv                         # Git LFS
│   ├── cleaned_jan_aushadhi.csv
│   ├── scored_medicines.csv                        # Git LFS
│   ├── xgb_driver_model.joblib                     # Git LFS
│   ├── model_metrics.json
│   ├── evaluation_summary.json
│   ├── shap_summary.png
│   └── shap_bar.png
├── app.py                                          # Streamlit web application
├── requirements.txt
├── .gitattributes                                  # Git LFS tracking rules
├── .gitignore                                      # Ignores caches, .env, .streamlit/local_key.json
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

*(Note: Large CSVs and the trained `.joblib` model are tracked with **Git LFS**. Run `git lfs pull` after cloning if needed.)*

### 2. Run the Full Pipeline (Optional — Prebuilt Outputs Included)
```bash
python src/00_parse_pmbi_pdf.py
python src/01_clean_and_parse.py
python src/02_match_and_score.py
python src/03_driver_model.py
python src/evaluate.py
```

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```

*(Optional: Set `GEMINI_API_KEY` as an environment variable or paste & save it inside the sidebar **Live AI Settings** expander to enable live Gemini function calling and Google Search price grounding. Keys are stored only in gitignored `.streamlit/local_key.json`.)*

*(On Windows with multiple Python versions, prefix commands with `C:\Users\Admin\AppData\Local\Programs\Python\Python313\python.exe -m ...` if needed.)*

---

## Benchmark Results Summary

| Metric | Value |
|---|---|
| **Official PMBI PDF extracted** | `2,453 / 2,453` rows (`0` gaps, `2,100` positive-MRP, `319` surgical/consumable) |
| **Cleaned branded SKUs (2025 Kaggle)** | `256,626` (`17,322` unique `comp_key`, `47.7%` FDCs) |
| **Cleaned Jan Aushadhi SKUs (PMBI 2026)** | `1,817` medicines/nutraceuticals (`1,761` unique `comp_key`) |
| **Exact matches (Stage 1)** | `117,274` rows (`45.70%`, `1,135` unique `(comp_key, dosage_form)` pairs) |
| **Exact + Fuzzy matches (`≥ 88` + strength guard)** | `127,883` rows (`49.83%`, `1,847` unique pairs; `+9.05%` relative gain) |
| **Open-market generic beats Jan Aushadhi** | `100,084` rows (`78.26%` of JA-matched) |
| **Price-Premium Ratio (all 256.6K)** | Median `5.16×` · 75th `10.28×` · 90th `19.48×` |
| **Ground-truth validation (`362` rows)** | Precision **`0.9722`** · Recall **`0.7910`** · F1 **`0.8723`** |
| **Linear Regression baseline (`log` ratio)** | RMSE `0.8549` · R² `0.3716` |
| **XGBoost Regressor (non-price features only)** | RMSE **`0.5476`** · R² **`0.7422`** (`+0.3706` R² gain) |

Top SHAP drivers of `log(price_premium_ratio)`: `competing_brand_count` (`0.5911`), `dosage_form_injection` (`0.1727`), `num_ingredients` (`0.0355`), `dosage_form_tablet` (`0.0337`), and `manufacturer_freq` (`0.0314`).
