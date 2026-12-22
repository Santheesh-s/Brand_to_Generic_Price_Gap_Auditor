# Brand-to-Generic Price Gap Auditor for Indian Medicines

An end-to-end Python pipeline and interactive Streamlit web application that normalizes messy Indian medicine compositions (including fixed-dose combinations / FDCs), matches branded medicines to **official PMBI Jan Aushadhi generics**, benchmarks unit-dose prices 3 ways (Brand vs. Cheapest Open-Market Equivalent vs. Jan Aushadhi MRP), and explains price-premium drivers using **XGBoost + SHAP** trained strictly on non-price features.

> **Safety Disclaimer:** Informational price comparison only (based on the 2025 branded market snapshot and official Dec 2026 PMBI Jan Aushadhi MRP list). Always consult a doctor or pharmacist before switching medicines.

---

## Key Features

- **Official PMBI PDF Parser (`src/00_parse_pmbi_pdf.py`)**: Extracts all **2,453** items from the PMBI Jan Aushadhi Product & MRP PDF using `pdfplumber` anchor-based coordinate clustering (0 sequence gaps, 0 missing MRPs).
- **Composition & Pack Normalization (`src/01_clean_and_parse.py`)**:
  - Dynamically parses the **2025 Kaggle Indian Medicines CSV** (`348,211` raw rows → `256,626` deduplicated SKUs, including recovering fields from `Product Name` where `Type of Medicine`/`Composition` are `NaN`).
  - Standardizes Indian salt spellings (e.g., `amoxycillin` → `amoxicillin`), strips pharmacopoeia/salt/release modifiers (`IP`, `BP`, `USP`, `HCl`, `Sodium`, `w/w`, `w/v`, `gastro-resistant`, etc.), and sorts FDCs alphabetically into canonical `comp_key` identifiers.
  - Parses heterogeneous pack sizes into numeric `pack_units` and normalized `dosage_form` to compute pack-size-agnostic `price_per_unit`.
- **Two-Stage Hybrid Matcher & 3-Way Benchmark (`src/02_match_and_score.py`)**:
  - *Stage 1 (Exact Match)*: Identical `(comp_key, dosage_form)` (`confidence = 1.0`).
  - *Stage 2 (Fuzzy Fallback)*: `rapidfuzz` `token_sort_ratio >= 88` within the same `dosage_form` with a **sorted strength-signature safety guard** (prevents equating `250mg` with `500mg`).
  - Benchmarks every medicine against both the **cheapest open-market equivalent** and **Jan Aushadhi MRP**, flagging cases where an open-market generic beats Jan Aushadhi.
- **Explainable ML Driver Model (`src/03_driver_model.py`)**:
  - Trains a Linear Regression (Ridge) baseline and an **XGBoost Regressor** using **only non-price features** (`manufacturer_freq`, `manufacturer_top`, `competing_brand_count`, `dosage_form`, `num_ingredients`, `is_fdc`, `therapeutic_category`) to predict `log(price_premium_ratio)`.
  - Generates global **SHAP (`TreeExplainer`)** summary and bar plots.
- **Evaluation & Ablation (`src/evaluate.py`)**:
  - Validates Precision, Recall, and F1 against `data/jan-aushadhi-brand-savings-list.csv` (`362` ground-truth rows).
  - Runs an ablation study comparing Exact-only vs. Exact+Fuzzy matching.
- **Interactive Streamlit App (`app.py`)**:
  - **Medicine Lookup**: Partial-match search, Match Confidence Badge, 3-way comparison table & unit-dose bar chart, cheapest open-market alternatives.
  - **Market Insights**: Interactive Plotly charts (by therapeutic category, manufacturer, ratio distribution, cheapest source split), model metrics, and SHAP plots.
  - **Methodology & Evaluation**: Pipeline overview, dataset counts, ablation study table, qualitative fuzzy match audit, and ground-truth metrics.

---

## Project Structure

```text
COST_AUDITOR/
├── data/
│   ├── India Medicines and Drug Info Dataset.csv   # 2025 Kaggle branded medicines (~348K rows)
│   ├── Product List.pdf                            # Official Dec 2026 PMBI Jan Aushadhi MRP PDF (2,453 items)
│   ├── jan-aushadhi-brand-savings-list.csv         # Ground-truth validation set (362 rows)
│   ├── indian_medicine_data.csv                    # Legacy branded dataset (fallback)
│   └── jan-aushadhi-generic-medicines-list.csv     # Legacy Jan Aushadhi CSV (fallback)
├── src/
│   ├── 00_parse_pmbi_pdf.py                        # Parses PMBI PDF -> outputs/jan_aushadhi_2026.csv
│   ├── 01_clean_and_parse.py                       # Cleans & normalizes branded + Jan Aushadhi tables
│   ├── 02_match_and_score.py                       # Two-stage hybrid matcher + 3-way price scoring
│   ├── 03_driver_model.py                          # Ridge vs XGBoost + SHAP explanations
│   └── evaluate.py                                 # Ground-truth eval (P/R/F1) + ablation study
├── outputs/
│   ├── jan_aushadhi_2026.csv
│   ├── cleaned_branded.csv
│   ├── cleaned_jan_aushadhi.csv
│   ├── scored_medicines.csv
│   ├── xgb_driver_model.joblib
│   ├── model_metrics.json
│   ├── evaluation_summary.json
│   ├── shap_summary.png
│   └── shap_bar.png
├── app.py                                          # Streamlit web application
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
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
