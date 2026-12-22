"""
app.py
------
Interactive Streamlit web app for:
"Brand-to-Generic Price Gap Auditor for Indian Medicines"

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

st.set_page_config(
    page_title="Brand-to-Generic Price Gap Auditor",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .disclaimer-banner {
        background-color: #fff3cd;
        border-left: 6px solid #d97706;
        color: #78350f;
        padding: 0.9rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1.2rem;
        font-size: 0.98rem;
        font-weight: 500;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-exact { background-color: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .badge-fuzzy { background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .badge-market { background-color: #e0e7ff; color: #3730a3; border: 1px solid #a5b4fc; }
    .badge-none { background-color: #f3f4f6; color: #374151; border: 1px solid #d1d5db; }
    .badge-alert { background-color: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading scored medicine catalog...")
def load_scored_data() -> pd.DataFrame:
    path = OUTPUT_DIR / "scored_medicines.csv"
    df = pd.read_csv(path, low_memory=False)
    df["name_lower"] = df["name"].astype(str).str.lower()
    return df


@st.cache_data
def load_json(filename: str) -> dict:
    path = OUTPUT_DIR / filename
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_rs(val: float | None, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"₹{val:,.{decimals}f}"


def main() -> None:
    # Header
    st.title("💊 Brand-to-Generic Price Gap Auditor for Indian Medicines")
    st.caption(
        "Pack-size-agnostic unit-dose price benchmarking across **2025 Kaggle Indian branded medicines** "
        "(~257K unique SKUs) and the **official Dec 2026 PMBI Jan Aushadhi Product & MRP List** (2,453 items)."
    )

    # Mandatory Safety Disclaimer Banner
    st.markdown(
        '<div class="disclaimer-banner">'
        "⚠️ <strong>Safety Disclaimer:</strong> Informational price comparison only "
        "(based on 2025 branded market snapshot and official Dec 2026 PMBI Jan Aushadhi MRP list). "
        "Always consult a doctor or pharmacist before switching medicines."
        "</div>",
        unsafe_allow_html=True,
    )

    scored_path = OUTPUT_DIR / "scored_medicines.csv"
    if not scored_path.exists():
        st.error(
            "Processed pipeline outputs not found in `outputs/`. "
            "Please run `src/01_clean_and_parse.py`, `src/02_match_and_score.py`, "
            "`src/03_driver_model.py`, and `src/evaluate.py` first."
        )
        st.stop()

    df = load_scored_data()
    model_metrics = load_json("model_metrics.json")
    eval_summary = load_json("evaluation_summary.json")

    # Sidebar quick filters / summary
    with st.sidebar:
        st.header("Dataset Snapshot")
        st.metric("Branded Medicines Audited", f"{len(df):,}")
        st.metric("Unique Canonical Compositions", f"{df['comp_key'].nunique():,}")
        ja_matched = int(df["match_type"].isin(["exact", "fuzzy"]).sum())
        st.metric("Jan Aushadhi Matched", f"{ja_matched:,} ({ja_matched/len(df)*100:.1f}%)")
        st.divider()
        st.markdown(
            "**Quick Search Examples**\n"
            "- `Augmentin 625`\n"
            "- `Dolo 650`\n"
            "- `Pan 40`\n"
            "- `Azithral 500`\n"
            "- `Telma 40`"
        )

    tab1, tab2, tab3 = st.tabs([
        "🔍 Medicine Lookup",
        "📊 Market Insights",
        "🧪 Methodology & Evaluation",
    ])

    # ===================================================================
    # TAB 1: Medicine Lookup
    # ===================================================================
    with tab1:
        st.subheader("Search a Branded Medicine")
        query = st.text_input(
            "Enter brand name (partial match supported)",
            value="Augmentin 625",
            placeholder="e.g., Dolo 650, Pan 40, Azithral 500, Telma 40...",
        ).strip()

        if len(query) < 2:
            st.info("Type at least 2 characters to search branded medicines.")
        else:
            matches = df[df["name_lower"].str.contains(query.lower(), regex=False, na=False)].head(100)
            if matches.empty:
                st.warning(f"No medicines found matching **'{query}'**. Try a shorter brand name.")
            else:
                options = matches.index.tolist()

                def format_option(idx: int) -> str:
                    r = df.loc[idx]
                    return f"{r['name']}  |  {r['manufacturer_name']}  |  {r['pack_size_label']}  |  {fmt_rs(r['price'])}"

                selected_idx = st.selectbox(
                    f"Select a product ({len(matches)} matches shown)",
                    options=options,
                    format_func=format_option,
                )
                row = df.loc[selected_idx]

                # Match Confidence Badge + Cheapest Source Badge
                mtype = str(row["match_type"])
                conf = float(row["match_confidence"]) if pd.notna(row["match_confidence"]) else 0.0
                if mtype == "exact":
                    badge_html = f'<span class="badge badge-exact">✓ Exact Jan Aushadhi Match (Confidence: 1.00)</span>'
                elif mtype == "fuzzy":
                    badge_html = f'<span class="badge badge-fuzzy">≈ Fuzzy Jan Aushadhi Match (Confidence: {conf:.2f})</span>'
                else:
                    badge_html = '<span class="badge badge-none">No Jan Aushadhi Match (Open-Market Benchmark Only)</span>'

                src_badge = (
                    f'<span class="badge badge-alert">Cheapest Source: {row["cheapest_source"]}</span>'
                )
                if mtype in ("exact", "fuzzy") and row["cheapest_source"] == "Open Market Generic":
                    src_badge += ' <span class="badge badge-market">🏷 Open-Market Generic Beats Jan Aushadhi!</span>'

                st.markdown(f"{badge_html} {src_badge}", unsafe_allow_html=True)
                st.write("")

                # Parsed metadata cards
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Canonical Composition", f"{row['num_ingredients']} salt(s)" + (" (FDC)" if row["is_fdc"] else ""))
                c2.metric("Dosage Form", str(row["dosage_form"]).title())
                c3.metric("Therapeutic Category", str(row["therapeutic_category"]))
                c4.metric("Competing Brands", f"{int(row['competing_brand_count']):,}")
                st.caption(f"**Normalized `comp_key`:** `{row['comp_key']}`  |  **Manufacturer:** {row['manufacturer_name']}")

                # 3-Way Comparison KPIs
                pack_units = float(row["pack_units"])
                brand_ppu = float(row["price_per_unit"])
                mkt_ppu = float(row["cheapest_market_price_per_unit"])
                ja_ppu = float(row["ja_price_per_unit"]) if pd.notna(row["ja_price_per_unit"]) else None
                lowest_ppu = float(row["lowest_equiv_price_per_unit"])
                ratio = float(row["price_premium_ratio"])
                save_unit = float(row["abs_saving_per_unit"])
                save_pack = float(row["abs_saving_per_pack"])

                st.markdown("### 3-Way Price Benchmark")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Branded MRP (per pack)", fmt_rs(row["price"]), f"{fmt_rs(brand_ppu)} / unit")
                k2.metric(
                    "Cheapest Open-Market (equiv pack)",
                    fmt_rs(mkt_ppu * pack_units),
                    f"{fmt_rs(mkt_ppu)} / unit",
                )
                k3.metric(
                    "Jan Aushadhi MRP (equiv pack)",
                    fmt_rs(ja_ppu * pack_units) if ja_ppu is not None else "Not Listed",
                    f"{fmt_rs(ja_ppu)} / unit" if ja_ppu is not None else "—",
                )
                k4.metric(
                    "Max Potential Saving",
                    fmt_rs(max(save_pack, 0.0)),
                    f"{ratio:.2f}× price premium",
                )

                # Side-by-side comparison table
                comp_rows = [
                    {
                        "Option": f"Selected Brand: {row['name']}",
                        "Manufacturer / Scheme": row["manufacturer_name"],
                        "Original Pack": row["pack_size_label"],
                        "Price / Unit (₹)": round(brand_ppu, 2),
                        f"Est. Cost for {pack_units:g} Unit(s) (₹)": round(brand_ppu * pack_units, 2),
                        "Saving vs Brand (₹ / pack)": 0.0,
                    },
                    {
                        "Option": f"Cheapest Open-Market: {row['cheapest_market_brand']}",
                        "Manufacturer / Scheme": row["cheapest_market_manufacturer"],
                        "Original Pack": f"{row['cheapest_market_pack_units']:g} units ({fmt_rs(row['cheapest_market_pack_price'])})",
                        "Price / Unit (₹)": round(mkt_ppu, 2),
                        f"Est. Cost for {pack_units:g} Unit(s) (₹)": round(mkt_ppu * pack_units, 2),
                        "Saving vs Brand (₹ / pack)": round((brand_ppu - mkt_ppu) * pack_units, 2),
                    },
                ]
                if ja_ppu is not None:
                    comp_rows.append({
                        "Option": f"Jan Aushadhi: {row['generic_name']}",
                        "Manufacturer / Scheme": f"PMBJP ({row['drug_code']})",
                        "Original Pack": f"{row['ja_pack_units']:g} units ({fmt_rs(row['ja_mrp'])})",
                        "Price / Unit (₹)": round(ja_ppu, 2),
                        f"Est. Cost for {pack_units:g} Unit(s) (₹)": round(ja_ppu * pack_units, 2),
                        "Saving vs Brand (₹ / pack)": round((brand_ppu - ja_ppu) * pack_units, 2),
                    })

                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

                # Mini visual comparison chart
                chart_df = pd.DataFrame({
                    "Option": ["Selected Brand", "Cheapest Open Market"] + (["Jan Aushadhi"] if ja_ppu is not None else []),
                    "Price per Unit (₹)": [brand_ppu, mkt_ppu] + ([ja_ppu] if ja_ppu is not None else []),
                })
                fig_cmp = px.bar(
                    chart_df,
                    x="Option",
                    y="Price per Unit (₹)",
                    color="Option",
                    text_auto=".2f",
                    title="Unit-Dose Price Comparison (₹ per unit)",
                    color_discrete_sequence=["#ef4444", "#3b82f6", "#10b981"],
                )
                fig_cmp.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20))
                st.plotly_chart(fig_cmp, use_container_width=True)

                # Top cheapest open-market alternatives
                alts = (
                    df[(df["comp_key"] == row["comp_key"]) & (df["dosage_form"] == row["dosage_form"])]
                    .sort_values("price_per_unit", ascending=True)
                    .head(10)[["name", "manufacturer_name", "pack_size_label", "price", "price_per_unit"]]
                    .rename(columns={
                        "name": "Brand Name",
                        "manufacturer_name": "Manufacturer",
                        "pack_size_label": "Pack Size",
                        "price": "Pack MRP (₹)",
                        "price_per_unit": "Price / Unit (₹)",
                    })
                )
                with st.expander(f"View top {len(alts)} cheapest open-market equivalents for this composition"):
                    st.dataframe(alts, use_container_width=True, hide_index=True)

    # ===================================================================
    # TAB 2: Market Insights
    # ===================================================================
    with tab2:
        st.subheader("Indian Medicine Market Price-Gap Insights")

        ja_sub = df[df["match_type"].isin(["exact", "fuzzy"])]
        om_beats_cnt = int((ja_sub["cheapest_source"] == "Open Market Generic").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Median Price-Premium Ratio", f"{df['price_premium_ratio'].median():.2f}×")
        m2.metric("90th Percentile Ratio", f"{df['price_premium_ratio'].quantile(0.90):.2f}×")
        m3.metric("Jan Aushadhi Matched Rows", f"{len(ja_sub):,}")
        m4.metric(
            "Open Market Beats Jan Aushadhi",
            f"{om_beats_cnt:,}",
            f"{(om_beats_cnt/len(ja_sub)*100):.1f}% of JA-matched" if len(ja_sub) else "—",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            cat_stats = (
                df.groupby("therapeutic_category", as_index=False)
                .agg(
                    avg_ratio=("price_premium_ratio", "mean"),
                    median_ratio=("price_premium_ratio", "median"),
                    count=("id", "count"),
                )
                .query("count >= 100")
                .sort_values("avg_ratio", ascending=True)
                .tail(15)
            )
            fig_cat = px.bar(
                cat_stats,
                x="avg_ratio",
                y="therapeutic_category",
                orientation="h",
                color="avg_ratio",
                color_continuous_scale="OrRd",
                text_auto=".2f",
                title="Therapeutic Categories by Avg Price-Premium Ratio",
                labels={"avg_ratio": "Avg Price-Premium Ratio (×)", "therapeutic_category": ""},
                hover_data=["median_ratio", "count"],
            )
            fig_cat.update_layout(height=460, coloraxis_showscale=False, margin=dict(l=10, r=10, t=45, b=20))
            st.plotly_chart(fig_cat, use_container_width=True)

        with col_b:
            mfg_stats = (
                df.groupby("manufacturer_name", as_index=False)
                .agg(
                    avg_ratio=("price_premium_ratio", "mean"),
                    median_ratio=("price_premium_ratio", "median"),
                    count=("id", "count"),
                )
                .query("count >= 100")
                .sort_values("avg_ratio", ascending=False)
                .head(15)
                .sort_values("avg_ratio", ascending=True)
            )
            fig_mfg = px.bar(
                mfg_stats,
                x="avg_ratio",
                y="manufacturer_name",
                orientation="h",
                color="avg_ratio",
                color_continuous_scale="Blues",
                text_auto=".2f",
                title="Top Manufacturers (≥100 SKUs) by Avg Price-Premium Ratio",
                labels={"avg_ratio": "Avg Price-Premium Ratio (×)", "manufacturer_name": ""},
                hover_data=["median_ratio", "count"],
            )
            fig_mfg.update_layout(height=460, coloraxis_showscale=False, margin=dict(l=10, r=10, t=45, b=20))
            st.plotly_chart(fig_mfg, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            clipped = df["price_premium_ratio"].clip(upper=20)
            fig_hist = px.histogram(
                x=clipped,
                nbins=40,
                title="Distribution of Price-Premium Ratio (capped at 20×)",
                labels={"x": "Price-Premium Ratio (×)", "y": "Number of Medicines"},
                color_discrete_sequence=["#6366f1"],
            )
            fig_hist.update_layout(height=360, margin=dict(t=45, b=20))
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_d:
            if len(ja_sub):
                src_counts = ja_sub["cheapest_source"].value_counts().reset_index()
                src_counts.columns = ["Cheapest Source", "Count"]
                fig_pie = px.pie(
                    src_counts,
                    names="Cheapest Source",
                    values="Count",
                    hole=0.45,
                    title="Cheapest Source Among Jan Aushadhi–Matched Medicines",
                    color_discrete_sequence=["#10b981", "#3b82f6"],
                )
                fig_pie.update_layout(height=360, margin=dict(t=45, b=20))
                st.plotly_chart(fig_pie, use_container_width=True)

        st.divider()
        st.subheader("Explainable ML Driver Model: Predicting log(Price-Premium Ratio)")
        st.caption(
            "Trained using **ONLY non-price features** (manufacturer frequency/identity, competing brand count, "
            "dosage form, ingredient count / FDC flag, and therapeutic category)."
        )

        if model_metrics:
            lr_m = model_metrics.get("linear_regression", {})
            xgb_m = model_metrics.get("xgboost", {})
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Linear Regression RMSE", f"{lr_m.get('rmse', 0):.4f}")
            mc2.metric("Linear Regression R²", f"{lr_m.get('r2', 0):.4f}")
            mc3.metric("XGBoost RMSE", f"{xgb_m.get('rmse', 0):.4f}", f"{xgb_m.get('rmse', 0) - lr_m.get('rmse', 0):+.4f}")
            mc4.metric("XGBoost R²", f"{xgb_m.get('r2', 0):.4f}", f"{xgb_m.get('r2', 0) - lr_m.get('r2', 0):+.4f}")

        shap_sum = OUTPUT_DIR / "shap_summary.png"
        shap_bar = OUTPUT_DIR / "shap_bar.png"
        sc1, sc2 = st.columns(2)
        with sc1:
            if shap_sum.exists():
                st.image(str(shap_sum), caption="SHAP Summary Plot (Global Feature Impact)", use_container_width=True)
        with sc2:
            if shap_bar.exists():
                st.image(str(shap_bar), caption="SHAP Feature Importance (Mean |SHAP|)", use_container_width=True)

    # ===================================================================
    # TAB 3: Methodology & Evaluation
    # ===================================================================
    with tab3:
        st.subheader("Pipeline Architecture & Methodology")
        st.markdown(
            """
            1. **Cleaning & Composition Normalization (`src/01_clean_and_parse.py`)**:
               Filters discontinued, duplicate, and zero-price SKUs. Extracts numeric `pack_units` and normalized `dosage_form`
               via regex to compute pack-size-agnostic `price_per_unit`. Standardizes Indian salt spelling variants
               (e.g., `amoxycillin → amoxicillin`), strips pharmacopoeia/salt modifiers (`IP`, `BP`, `HCl`, `Sodium`, etc.),
               and sorts multi-ingredient Fixed-Dose Combinations (FDCs) alphabetically into a canonical `comp_key`.
            2. **Two-Stage Hybrid Matcher & 3-Way Benchmark (`src/02_match_and_score.py`)**:
               - *Stage 1 (Exact Match)*: Joins on identical `(comp_key, dosage_form)` (`confidence = 1.0`).
               - *Stage 2 (Fuzzy Fallback)*: Uses `rapidfuzz` `token_sort_ratio` (≥ 88) within the same `dosage_form` for unmatched rows.
               - Computes `price_premium_ratio` against the minimum of Cheapest Open-Market Equivalent and Jan Aushadhi MRP,
                 flagging when an open-market generic beats Jan Aushadhi.
            3. **Explainable ML Driver Model (`src/03_driver_model.py`)**:
               Trains a Linear Regression (Ridge) baseline and an XGBoost Regressor on non-price features only to predict
               `log(price_premium_ratio)`, explained globally with SHAP (`TreeExplainer`).
            4. **Ground-Truth Evaluation & Ablation (`src/evaluate.py`)**:
               Validates composition/price alignment against `jan-aushadhi-brand-savings-list.csv` and quantifies the
               coverage gain from adding fuzzy matching on top of exact matching.
            """
        )

        if eval_summary:
            st.subheader("Dataset Counts")
            dc = eval_summary.get("dataset_counts", {})
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Cleaned Branded Rows", f"{dc.get('cleaned_branded_rows', 0):,}")
            d2.metric("Unique Branded comp_keys", f"{dc.get('unique_branded_comp_keys', 0):,}")
            d3.metric("Cleaned Jan Aushadhi SKUs", f"{dc.get('cleaned_jan_aushadhi_rows', 0):,}")
            d4.metric("Ground-Truth Audit Rows", f"{dc.get('ground_truth_brand_savings_rows', 0):,}")

            st.subheader("Ablation Study: Exact Only vs. Exact + Fuzzy Matching")
            ab = eval_summary.get("ablation_study", {})
            ex = ab.get("exact_only", {})
            bo = ab.get("exact_plus_fuzzy", {})
            gain = ab.get("coverage_gain", {})

            ab_df = pd.DataFrame([
                {
                    "Strategy": "Stage 1: Exact Match Only",
                    "Matched Branded Rows": f"{ex.get('matched_rows', 0):,}",
                    "Row Coverage (%)": ex.get("row_coverage_pct", 0),
                    "Unique (comp_key, form) Pairs": f"{ex.get('matched_unique_pairs', 0):,}",
                    "Avg Match Confidence": "1.0000",
                    "Open Market Beats JA (rows)": f"{ex.get('open_market_beats_ja_rows', 0):,}",
                },
                {
                    "Strategy": f"Stage 1 + 2: Exact + Fuzzy (≥ {bo.get('fuzzy_threshold', 88)})",
                    "Matched Branded Rows": f"{bo.get('matched_rows', 0):,}",
                    "Row Coverage (%)": bo.get("row_coverage_pct", 0),
                    "Unique (comp_key, form) Pairs": f"{bo.get('matched_unique_pairs', 0):,}",
                    "Avg Match Confidence": f"Fuzzy avg: {bo.get('avg_fuzzy_confidence', 0):.4f}",
                    "Open Market Beats JA (rows)": f"{bo.get('open_market_beats_ja_rows', 0):,}",
                },
            ])
            st.dataframe(ab_df, use_container_width=True, hide_index=True)
            st.info(
                f"**Coverage Gain from Fuzzy Matching:** +{gain.get('additional_rows', 0):,} rows "
                f"(+{gain.get('row_coverage_pct_points', 0)} percentage points, "
                f"+{gain.get('relative_row_gain_pct', 0)}% relative gain) across "
                f"+{gain.get('additional_unique_pairs', 0):,} additional unique `(comp_key, dosage_form)` pairs."
            )

            sample_fuzzy = ab.get("sample_fuzzy_matches", [])
            if sample_fuzzy:
                with st.expander("Inspect Top Fuzzy Matches (Qualitative Quality Check)"):
                    st.dataframe(pd.DataFrame(sample_fuzzy), use_container_width=True, hide_index=True)

            st.subheader("Ground-Truth Validation (`jan-aushadhi-brand-savings-list.csv`)")
            gt = eval_summary.get("ground_truth_validation", {})
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("GT Salt Match Rate (Exact)", f"{gt.get('salt_match_rate_exact_pct', 0)}%")
            g2.metric("GT Salt Match Rate (Exact+Fuzzy)", f"{gt.get('salt_match_rate_total_pct', 0)}%")
            g3.metric("GT comp_key in Branded DB", f"{gt.get('gt_comp_present_in_branded_pct', 0)}%")
            g4.metric("JA Price/Unit MAE vs GT", fmt_rs(gt.get("ja_price_per_unit_mae_rs")))

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Precision", f"{gt.get('precision', 0):.4f}")
            p2.metric("Recall", f"{gt.get('recall', 0):.4f}")
            p3.metric("F1 Score", f"{gt.get('f1_score', 0):.4f}")
            p4.metric("Median % Error (JA PPU)", f"{gt.get('ja_price_per_unit_median_pct_error', 0)}%")


if __name__ == "__main__":
    main()
