"""
app.py
------
Interactive Streamlit web app for:
"Brand-to-Generic Price Gap Auditor for Indian Medicines"

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import os
import sys
import urllib.parse
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
SRC_DIR = ROOT / "src"
LOCAL_KEY_FILE = ROOT / ".streamlit" / "local_key.json"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_saved_gemini_config() -> tuple[str, str]:
    """Load Gemini API key from env var or gitignored local file (.streamlit/local_key.json)."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "gemini-2.5-flash"
    if LOCAL_KEY_FILE.exists():
        try:
            data = json.loads(LOCAL_KEY_FILE.read_text(encoding="utf-8"))
            return str(data.get("api_key", "")).strip(), str(data.get("model", "gemini-2.5-flash"))
        except Exception:
            return "", "gemini-2.5-flash"
    return "", "gemini-2.5-flash"


def save_gemini_config(api_key: str, model: str) -> None:
    """Persist API key locally in a gitignored file (never committed to Git)."""
    LOCAL_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_KEY_FILE.write_text(
        json.dumps({"api_key": api_key.strip(), "model": model}, indent=2),
        encoding="utf-8",
    )


def clear_gemini_config() -> None:
    """Remove persisted local API key file."""
    if LOCAL_KEY_FILE.exists():
        LOCAL_KEY_FILE.unlink()
    st.session_state["gemini_api_key"] = ""
    st.session_state["key_notice"] = "Saved API key deleted from this device."

st.set_page_config(
    page_title="MedGap Auditor · Indian Medicine Price-Gap Platform",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design System & Custom CSS (Light & Dark Mode Safe)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Global layout refinement */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    /* Hero header */
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.65rem 2rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0 0 0.95rem 0;
        line-height: 1.5;
        max-width: 920px;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #f1f5f9;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }

    /* Safety disclaimer banner */
    .disclaimer-banner {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(217, 119, 6, 0.35);
        border-left: 5px solid #d97706;
        padding: 0.75rem 1.1rem;
        border-radius: 10px;
        margin-bottom: 1.15rem;
        font-size: 0.90rem;
        line-height: 1.45;
    }

    /* Status badges */
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.2rem 0 0.85rem 0;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        line-height: 1.25;
    }
    .badge-exact { background-color: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .badge-fuzzy { background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .badge-market { background-color: #e0e7ff; color: #3730a3; border: 1px solid #a5b4fc; }
    .badge-none { background-color: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
    .badge-alert { background-color: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
    .badge-teal { background-color: #ccfbf1; color: #115e59; border: 1px solid #5eead4; }

    /* Medicine header summary card */
    .med-header {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        background: linear-gradient(180deg, rgba(15, 118, 110, 0.06) 0%, rgba(15, 23, 42, 0.02) 100%);
        border: 1px solid rgba(148, 163, 184, 0.3);
        margin-bottom: 0.9rem;
    }
    .med-name {
        font-size: 1.38rem;
        font-weight: 750;
        margin: 0 0 0.2rem 0;
        letter-spacing: -0.01em;
    }
    .med-meta {
        font-size: 0.88rem;
        opacity: 0.82;
        margin: 0;
    }
    .comp-code {
        display: inline-block;
        padding: 0.16rem 0.5rem;
        border-radius: 6px;
        background: rgba(15, 118, 110, 0.12);
        color: #0f766e;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }

    /* Pipeline stage cards (Tab 3) */
    .step-card {
        padding: 1rem 1.1rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.3);
        background: rgba(148, 163, 184, 0.05);
        height: 100%;
    }
    .step-num {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0f766e;
        background: rgba(15, 118, 110, 0.12);
        padding: 0.18rem 0.52rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .step-title {
        font-size: 0.98rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
    }
    .step-desc {
        font-size: 0.84rem;
        opacity: 0.86;
        line-height: 1.45;
        margin: 0;
    }

    /* Sidebar brand block */
    .sidebar-brand {
        padding: 0.75rem 0.9rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(15, 118, 110, 0.12), rgba(30, 64, 175, 0.08));
        border: 1px solid rgba(15, 118, 110, 0.25);
        margin-bottom: 0.8rem;
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 800;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        opacity: 0.78;
        margin: 0.15rem 0 0 0;
    }

    /* Styled tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.28);
        padding-bottom: 0.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.05rem;
        font-weight: 600;
        font-size: 0.92rem;
    }

    /* Metric styling */
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        font-weight: 600;
        opacity: 0.82;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.48rem;
        font-weight: 750;
        font-variant-numeric: tabular-nums;
    }

    /* Section subheadings */
    .section-kicker {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #0f766e;
        margin-bottom: 0.15rem;
    }

    /* Footer */
    .app-footer {
        margin-top: 2rem;
        padding-top: 0.9rem;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
        font-size: 0.8rem;
        opacity: 0.7;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Loaders & Helpers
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


@st.cache_resource(show_spinner="Loading XGBoost driver model...")
def load_xgb_bundle() -> dict | None:
    path = OUTPUT_DIR / "xgb_driver_model.joblib"
    if not path.exists():
        return None
    from agent_tools import load_model_bundle
    return load_model_bundle(path)


def fmt_rs(val: float | None, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"₹{val:,.{decimals}f}"


def style_plotly(fig, height: int = 380, show_legend: bool = False):
    fig.update_layout(
        template="plotly_white",
        height=height,
        showlegend=show_legend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=48, b=24),
        title_font=dict(size=15, family="Inter, system-ui, sans-serif"),
        font=dict(size=12, family="Inter, system-ui, sans-serif"),
        hoverlabel=dict(bgcolor="#0f172a", font_size=12, font_color="#f8fafc"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)", zeroline=False)
    return fig


def _set_search(term: str) -> None:
    st.session_state["lookup_query"] = term


def _set_agent_query(text: str) -> None:
    st.session_state["agent_query"] = text


def _render_live_web_lookup(
    medicine_name: str,
    api_key: str,
    model_name: str,
    key_prefix: str,
    button_label: str = "🌐 Check Live Price Online (AI Web Agent)",
) -> None:
    """Render direct pharmacy search links + optional Gemini Google-Search-grounded live lookup."""
    q_enc = urllib.parse.quote_plus(medicine_name.strip())
    st.markdown(
        f"**Quick Pharmacy Search:** "
        f"[Tata 1mg](https://www.1mg.com/search/all?name={q_enc}) · "
        f"[PharmEasy](https://pharmeasy.in/search/all?name={q_enc}) · "
        f"[Apollo Pharmacy](https://www.apollopharmacy.in/search-medicines/{q_enc}) · "
        f"[Netmeds](https://www.netmeds.com/catalogsearch/result/{q_enc}/all)"
    )

    state_key = f"live_web_{key_prefix}_{medicine_name.strip().lower()}"
    if st.button(button_label, key=f"btn_{key_prefix}_{q_enc[:24]}"):
        if not api_key:
            st.info(
                "Enter your **Google Gemini API Key** in the sidebar under **Live AI Settings** "
                "to fetch grounded live prices automatically — or use the pharmacy links above."
            )
        else:
            from agent import fetch_live_price_web
            with st.spinner(f"Searching live Indian MRPs for '{medicine_name}'..."):
                st.session_state[state_key] = fetch_live_price_web(
                    medicine_name=medicine_name,
                    api_key=api_key,
                    model_name=model_name,
                )

    live_res = st.session_state.get(state_key)
    if live_res:
        if live_res.get("found"):
            with st.container(border=True):
                st.markdown(
                    '<span class="badge badge-fuzzy">🌐 Live Web Price · Verify MRP on Strip</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(live_res["markdown"])
                sources = live_res.get("sources") or []
                if sources:
                    st.caption(
                        "**Grounded Sources:** "
                        + " · ".join(f"[{s['title']}]({s['uri']})" for s in sources)
                    )
        else:
            st.warning(f"Live web lookup could not retrieve a price: {live_res.get('error')}")


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    # Initialize session state keys cleanly before widgets render
    saved_key, saved_model = load_saved_gemini_config()
    st.session_state.setdefault("gemini_api_key", saved_key)
    st.session_state.setdefault("gemini_model", saved_model if saved_model in ("gemini-2.5-flash", "gemini-2.0-flash") else "gemini-2.5-flash")
    st.session_state.setdefault("lookup_query", "Augmentin 625")
    st.session_state.setdefault(
        "agent_query",
        "Augmentin 625 Duo 10 tabs, Pan 40 15 tabs, Dolo 650 15 tabs, Telma 40 30 tabs",
    )

    scored_path = OUTPUT_DIR / "scored_medicines.csv"
    if not scored_path.exists():
        st.error(
            "Processed pipeline outputs not found in `outputs/`. "
            "Please run `src/00_parse_pmbi_pdf.py`, `src/01_clean_and_parse.py`, "
            "`src/02_match_and_score.py`, `src/03_driver_model.py`, and `src/evaluate.py` first."
        )
        st.stop()

    df = load_scored_data()
    model_metrics = load_json("model_metrics.json")
    eval_summary = load_json("evaluation_summary.json")

    ja_matched_total = int(df["match_type"].isin(["exact", "fuzzy"]).sum())
    ja_pct = (ja_matched_total / len(df) * 100.0) if len(df) else 0.0

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">💊 Brand-to-Generic Price Gap Auditor</div>
            <p class="hero-subtitle">
                Pack-size-agnostic unit-dose price benchmarking for Indian medicines across
                <strong>{len(df):,}</strong> branded SKUs and the official
                <strong>PMBI Jan Aushadhi MRP list (Dec 2026)</strong> — powered by hybrid fuzzy matching,
                XGBoost + SHAP explainability, and a grounded AI Prescription Auditor.
            </p>
            <div class="hero-pills">
                <span class="hero-pill">📦 2025 Kaggle Branded Snapshot</span>
                <span class="hero-pill">🏛️ Official Dec 2026 PMBI List</span>
                <span class="hero-pill">🧬 {df['comp_key'].nunique():,} Canonical Compositions</span>
                <span class="hero-pill">✅ {ja_pct:.1f}% JA Coverage</span>
                <span class="hero-pill">🤖 Tool-Calling AI Agent</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Mandatory Safety Disclaimer Banner
    st.markdown(
        '<div class="disclaimer-banner">'
        "⚠️ <strong>Safety Disclaimer:</strong> Informational price comparison only "
        "(based on 2025 branded market snapshot and official Dec 2026 PMBI Jan Aushadhi MRP list). "
        "<strong>Always consult a doctor or pharmacist before switching medicines.</strong>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">💊 MedGap Auditor</p>
                <p class="sidebar-brand-sub">Indian Medicine Price Intelligence</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-kicker">Dataset Snapshot</div>', unsafe_allow_html=True)
        st.metric("Branded SKUs Audited", f"{len(df):,}")
        st.metric("Canonical Compositions", f"{df['comp_key'].nunique():,}")
        st.metric("Jan Aushadhi Matched", f"{ja_matched_total:,}", f"{ja_pct:.1f}% of catalog")

        st.divider()
        st.markdown('<div class="section-kicker">Quick Lookup</div>', unsafe_allow_html=True)
        quick_terms = ["Augmentin 625", "Pan 40", "Dolo 650", "Azithral 500", "Telma 40"]
        for term in quick_terms:
            st.button(
                f"🔍 {term}",
                key=f"sb_quick_{term}",
                use_container_width=True,
                on_click=_set_search,
                args=(term,),
            )

        st.divider()
        with st.expander("⚙️ Live AI Settings (Saved Locally)", expanded=False):
            shared_api_key = st.text_input(
                "Google Gemini API Key",
                type="password",
                key="gemini_api_key",
                placeholder="AIza... (optional)",
                help="Stored only in gitignored .streamlit/local_key.json on this machine. Never commit API keys to Git.",
            ).strip()
            shared_model = st.selectbox(
                "Gemini Model",
                options=["gemini-2.5-flash", "gemini-2.0-flash"],
                key="gemini_model",
                disabled=not bool(shared_api_key),
            )
            kb1, kb2 = st.columns(2)
            if kb1.button("💾 Save Key", use_container_width=True, disabled=not bool(shared_api_key)):
                save_gemini_config(shared_api_key, shared_model)
                st.session_state["key_notice"] = "Saved locally on this device (gitignored)."
            if kb2.button("🗑️ Forget", use_container_width=True):
                clear_gemini_config()
                st.rerun()
            notice = st.session_state.pop("key_notice", None)
            if notice:
                st.success(notice)
            st.caption("Save only on a trusted personal device. Key is stored locally (not in Git).")

        if shared_api_key:
            persisted = LOCAL_KEY_FILE.exists() or bool(os.environ.get("GEMINI_API_KEY", "").strip())
            status_suffix = " (saved)" if persisted else " (session only)"
            st.caption(f"🟢 Live AI & Web Lookup: **Enabled**{status_suffix}")
        else:
            st.caption("🔵 Mode: **Offline** (add key above for live web prices)")

        st.divider()
        st.caption(
            "**Data Sources**\n"
            "- Branded: 2025 Kaggle India Medicines CSV\n"
            "- Generics: Official PMBI MRP PDF (Dec 2026)\n"
            "- Validation: Jan Aushadhi Brand Savings List (362 rows)"
        )

    # Navigation Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Medicine Lookup",
        "📊 Market Insights",
        "🧪 Methodology & Evaluation",
        "🤖 AI Auditor Agent",
    ])

    # ===================================================================
    # TAB 1: Medicine Lookup
    # ===================================================================
    with tab1:
        st.markdown('<div class="section-kicker">Single-Product Audit</div>', unsafe_allow_html=True)
        st.subheader("Search a Branded Medicine")

        query = st.text_input(
            "Brand name (partial match supported)",
            key="lookup_query",
            placeholder="e.g., Augmentin 625, Dolo 650, Pan 40, Azithral 500, Telma 40...",
            label_visibility="collapsed",
        ).strip()

        # Inline quick chips
        chip_cols = st.columns(5)
        for col, term in zip(chip_cols, ["Augmentin 625", "Pan 40", "Dolo 650", "Azithral 500", "Telma 40"]):
            col.button(
                term,
                key=f"t1_chip_{term}",
                use_container_width=True,
                on_click=_set_search,
                args=(term,),
            )

        if len(query) < 2:
            st.info("Type at least 2 characters (or click a quick example above) to search branded medicines.")
        else:
            matches = df[df["name_lower"].str.contains(query.lower(), regex=False, na=False)].head(100)
            if matches.empty:
                st.warning(
                    f"**'{query}'** was not found in the local 2025 branded catalog. "
                    "Use the live web lookup below to check its current Indian MRP."
                )
                with st.container(border=True):
                    _render_live_web_lookup(
                        medicine_name=query,
                        api_key=shared_api_key,
                        model_name=shared_model,
                        key_prefix="t1_missing",
                        button_label="🌐 Fetch Real-Time Price via AI Web Agent",
                    )
            else:
                options = matches.index.tolist()

                def format_option(idx: int) -> str:
                    r = df.loc[idx]
                    return f"{r['name']}  ·  {r['manufacturer_name']}  ·  {r['pack_size_label']}  ·  {fmt_rs(r['price'])}"

                selected_idx = st.selectbox(
                    f"Select a matching product ({len(matches)} shown)",
                    options=options,
                    format_func=format_option,
                )
                row = df.loc[selected_idx]

                # Match confidence & source badges
                mtype = str(row["match_type"])
                conf = float(row["match_confidence"]) if pd.notna(row["match_confidence"]) else 0.0
                badges = []
                if mtype == "exact":
                    badges.append('<span class="badge badge-exact">✓ Exact Jan Aushadhi Match (1.00)</span>')
                elif mtype == "fuzzy":
                    badges.append(f'<span class="badge badge-fuzzy">≈ Fuzzy Jan Aushadhi Match ({conf:.2f}) — Verify</span>')
                else:
                    badges.append('<span class="badge badge-none">No Jan Aushadhi Listing (Open-Market Only)</span>')

                badges.append(f'<span class="badge badge-alert">Cheapest: {html.escape(str(row["cheapest_source"]))}</span>')
                if mtype in ("exact", "fuzzy") and row["cheapest_source"] == "Open Market Generic":
                    badges.append('<span class="badge badge-market">🏷 Open Market Beats Jan Aushadhi</span>')

                # Medicine summary card
                st.markdown(
                    f"""
                    <div class="med-header">
                        <div class="med-name">{html.escape(str(row['name']))}</div>
                        <p class="med-meta">
                            <strong>{html.escape(str(row['manufacturer_name']))}</strong> &nbsp;·&nbsp;
                            {html.escape(str(row['pack_size_label']))} &nbsp;·&nbsp;
                            {html.escape(str(row['dosage_form']).title())} &nbsp;·&nbsp;
                            {html.escape(str(row['therapeutic_category']))}
                        </p>
                        <div class="comp-code">{html.escape(str(row['comp_key']))}</div>
                    </div>
                    <div class="badge-row">{''.join(badges)}</div>
                    """,
                    unsafe_allow_html=True,
                )

                # Medical safety warnings (fuzzy caution, pack-unit outlier, injectable/inhaler)
                pack_units = float(row["pack_units"])
                brand_ppu = float(row["price_per_unit"])
                mkt_ppu = float(row["cheapest_market_price_per_unit"])
                ja_ppu = float(row["ja_price_per_unit"]) if pd.notna(row["ja_price_per_unit"]) else None
                ratio = float(row["price_premium_ratio"])
                save_pack = float(row["abs_saving_per_pack"])

                row_warnings = []
                if mtype == "fuzzy":
                    b_parts = [p for p in str(row["comp_key"]).split("|") if p.strip()]
                    j_parts = [p for p in str(row.get("ja_comp_key", "")).split("|") if p.strip()]
                    if (
                        conf < 0.92
                        or (j_parts and len(b_parts) != len(j_parts))
                        or any(":" not in p for p in b_parts + j_parts)
                    ):
                        row_warnings.append(
                            f"**High-Caution Fuzzy Match ({conf:.2f}):** Active salt or strength may differ "
                            f"from Jan Aushadhi listing (`{row.get('ja_comp_key', '—')}`). "
                            "Do **not** treat as equivalent without pharmacist verification."
                        )
                if ratio > 50:
                    row_warnings.append(
                        f"**Extreme Price Ratio ({ratio:,.0f}×):** Likely a pack-unit discrepancy "
                        "(e.g., vial vs. mL or L vs. mL). Always verify exact pack sizes before comparing."
                    )
                if str(row["dosage_form"]) == "injection":
                    row_warnings.append(
                        "**Injectable Medicine:** Never substitute without prescribing physician approval."
                    )
                elif str(row["dosage_form"]) == "inhaler":
                    row_warnings.append(
                        "**Inhaler Device:** Confirm identical dose/puff delivery mechanism with your doctor or pharmacist."
                    )
                for w_msg in row_warnings:
                    st.warning(f"⚠️ {w_msg}")

                # 3-Way Benchmark KPI cards
                st.markdown('<div class="section-kicker">3-Way Unit-Dose Benchmark</div>', unsafe_allow_html=True)
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Branded MRP (pack)", fmt_rs(row["price"]), f"{fmt_rs(brand_ppu)} / unit", delta_color="off")
                k2.metric(
                    "Cheapest Open-Market",
                    fmt_rs(mkt_ppu * pack_units),
                    f"{fmt_rs(mkt_ppu)} / unit",
                    delta_color="off",
                )
                k3.metric(
                    "Jan Aushadhi MRP",
                    fmt_rs(ja_ppu * pack_units) if ja_ppu is not None else "Not Listed",
                    f"{fmt_rs(ja_ppu)} / unit" if ja_ppu is not None else "—",
                    delta_color="off",
                )
                k4.metric(
                    "Max Potential Saving",
                    fmt_rs(max(save_pack, 0.0)),
                    f"{ratio:.2f}× markup vs lowest",
                )

                # Visual + Table side-by-side
                v_col, t_col = st.columns([1.05, 1.45])
                with v_col:
                    with st.container(border=True):
                        chart_df = pd.DataFrame({
                            "Option": ["Selected Brand", "Open Market"] + (["Jan Aushadhi"] if ja_ppu is not None else []),
                            "Price per Unit (₹)": [brand_ppu, mkt_ppu] + ([ja_ppu] if ja_ppu is not None else []),
                        })
                        fig_cmp = px.bar(
                            chart_df,
                            x="Option",
                            y="Price per Unit (₹)",
                            color="Option",
                            text_auto=".2f",
                            title="Unit-Dose Price Comparison (₹ / unit)",
                            color_discrete_map={
                                "Selected Brand": "#ef4444",
                                "Open Market": "#2563eb",
                                "Jan Aushadhi": "#0d9488",
                            },
                        )
                        fig_cmp.update_traces(textposition="outside", cliponaxis=False)
                        style_plotly(fig_cmp, height=320, show_legend=False)
                        st.plotly_chart(fig_cmp, use_container_width=True)

                with t_col:
                    with st.container(border=True):
                        st.markdown(f"**Equivalent Cost Breakdown ({pack_units:g} units)**")
                        comp_rows = [
                            {
                                "Option": f"Brand · {row['name']}",
                                "Source / Code": str(row["manufacturer_name"]),
                                "Pack": str(row["pack_size_label"]),
                                "Price / Unit": round(brand_ppu, 2),
                                "Equiv. Pack": round(brand_ppu * pack_units, 2),
                                "Saving / Pack": 0.0,
                            },
                            {
                                "Option": f"Open Mkt · {row['cheapest_market_brand']}",
                                "Source / Code": str(row["cheapest_market_manufacturer"]),
                                "Pack": f"{row['cheapest_market_pack_units']:g} u ({fmt_rs(row['cheapest_market_pack_price'])})",
                                "Price / Unit": round(mkt_ppu, 2),
                                "Equiv. Pack": round(mkt_ppu * pack_units, 2),
                                "Saving / Pack": round((brand_ppu - mkt_ppu) * pack_units, 2),
                            },
                        ]
                        if ja_ppu is not None:
                            comp_rows.append({
                                "Option": f"PMBJP · {row['generic_name']}",
                                "Source / Code": f"Code {row['drug_code']}",
                                "Pack": f"{row['ja_pack_units']:g} u ({fmt_rs(row['ja_mrp'])})",
                                "Price / Unit": round(ja_ppu, 2),
                                "Equiv. Pack": round(ja_ppu * pack_units, 2),
                                "Saving / Pack": round((brand_ppu - ja_ppu) * pack_units, 2),
                            })

                        st.dataframe(
                            pd.DataFrame(comp_rows),
                            use_container_width=True,
                            hide_index=True,
                            column_config={
                                "Price / Unit": st.column_config.NumberColumn(format="₹%.2f"),
                                "Equiv. Pack": st.column_config.NumberColumn(format="₹%.2f"),
                                "Saving / Pack": st.column_config.NumberColumn(format="₹%.2f"),
                            },
                        )
                        st.caption(
                            f"**{int(row['competing_brand_count']):,}** competing SKUs share this exact "
                            f"`(comp_key, dosage_form)` · "
                            f"{'Fixed-Dose Combination (FDC)' if row['is_fdc'] else 'Single active ingredient'} "
                            f"({int(row['num_ingredients'])} salt(s))"
                        )

                # Top 10 cheapest open-market equivalents
                alts = (
                    df[(df["comp_key"] == row["comp_key"]) & (df["dosage_form"] == row["dosage_form"])]
                    .sort_values("price_per_unit", ascending=True)
                    .head(10)[["name", "manufacturer_name", "pack_size_label", "price", "price_per_unit"]]
                    .rename(columns={
                        "name": "Brand Name",
                        "manufacturer_name": "Manufacturer",
                        "pack_size_label": "Pack Size",
                        "price": "Pack MRP",
                        "price_per_unit": "Price / Unit",
                    })
                )
                with st.expander(f"📋 View top {len(alts)} cheapest open-market equivalents for `{row['comp_key']}`"):
                    st.dataframe(
                        alts,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Pack MRP": st.column_config.NumberColumn(format="₹%.2f"),
                            "Price / Unit": st.column_config.NumberColumn(format="₹%.3f"),
                        },
                    )

                with st.expander("🌐 Suspect outdated 2025 MRP? Check Live Price Online"):
                    _render_live_web_lookup(
                        medicine_name=f"{row['name']} {row['pack_size_label']}",
                        api_key=shared_api_key,
                        model_name=shared_model,
                        key_prefix="t1_verify",
                        button_label="🌐 Verify Current MRP Online (AI Web Agent)",
                    )

    # ===================================================================
    # TAB 2: Market Insights
    # ===================================================================
    with tab2:
        st.markdown('<div class="section-kicker">Macro Price-Gap Analysis</div>', unsafe_allow_html=True)
        st.subheader("Indian Medicine Market Insights")

        ja_sub = df[df["match_type"].isin(["exact", "fuzzy"])]
        om_beats_cnt = int((ja_sub["cheapest_source"] == "Open Market Generic").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Median Price-Premium Ratio", f"{df['price_premium_ratio'].median():.2f}×")
        m2.metric("90th Percentile Ratio", f"{df['price_premium_ratio'].quantile(0.90):.2f}×")
        m3.metric("Jan Aushadhi Matched SKUs", f"{len(ja_sub):,}", f"{len(ja_sub)/len(df)*100:.1f}% of catalog", delta_color="off")
        m4.metric(
            "Open Market Beats Jan Aushadhi",
            f"{om_beats_cnt:,}",
            f"{(om_beats_cnt/len(ja_sub)*100):.1f}% of JA-matched" if len(ja_sub) else "—",
            delta_color="off",
        )

        st.write("")
        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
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
                    color_continuous_scale="Teal",
                    text_auto=".2f",
                    title="Therapeutic Categories by Avg Price-Premium Ratio",
                    labels={"avg_ratio": "Avg Price-Premium Ratio (×)", "therapeutic_category": ""},
                    hover_data=["median_ratio", "count"],
                )
                fig_cat.update_layout(coloraxis_showscale=False)
                style_plotly(fig_cat, height=440)
                st.plotly_chart(fig_cat, use_container_width=True)

        with col_b:
            with st.container(border=True):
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
                fig_mfg.update_layout(coloraxis_showscale=False)
                style_plotly(fig_mfg, height=440)
                st.plotly_chart(fig_mfg, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            with st.container(border=True):
                clipped = df["price_premium_ratio"].clip(upper=20)
                fig_hist = px.histogram(
                    x=clipped,
                    nbins=40,
                    title="Distribution of Price-Premium Ratio (capped at 20×)",
                    labels={"x": "Price-Premium Ratio (×)", "y": "Number of Medicines"},
                    color_discrete_sequence=["#0f766e"],
                )
                style_plotly(fig_hist, height=340)
                st.plotly_chart(fig_hist, use_container_width=True)

        with col_d:
            with st.container(border=True):
                if len(ja_sub):
                    src_counts = ja_sub["cheapest_source"].value_counts().reset_index()
                    src_counts.columns = ["Cheapest Source", "Count"]
                    fig_pie = px.pie(
                        src_counts,
                        names="Cheapest Source",
                        values="Count",
                        hole=0.52,
                        title="Cheapest Source Among Jan Aushadhi–Matched SKUs",
                        color_discrete_map={
                            "Open Market Generic": "#2563eb",
                            "Jan Aushadhi": "#0d9488",
                        },
                    )
                    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                    style_plotly(fig_pie, height=340, show_legend=False)
                    st.plotly_chart(fig_pie, use_container_width=True)

        st.divider()
        st.markdown('<div class="section-kicker">Explainable Machine Learning</div>', unsafe_allow_html=True)
        st.subheader("XGBoost Driver Model: Predicting log(Price-Premium Ratio)")
        st.caption(
            "Trained strictly on **non-price features** — manufacturer frequency & identity, competing brand count, "
            "dosage form, ingredient count / FDC flag, and therapeutic category."
        )

        if model_metrics:
            lr_m = model_metrics.get("linear_regression", {})
            xgb_m = model_metrics.get("xgboost", {})
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Baseline Ridge RMSE", f"{lr_m.get('rmse', 0):.4f}")
            mc2.metric("Baseline Ridge R²", f"{lr_m.get('r2', 0):.4f}")
            mc3.metric(
                "XGBoost RMSE",
                f"{xgb_m.get('rmse', 0):.4f}",
                f"{xgb_m.get('rmse', 0) - lr_m.get('rmse', 0):+.4f} vs baseline",
                delta_color="inverse",
            )
            mc4.metric(
                "XGBoost R²",
                f"{xgb_m.get('r2', 0):.4f}",
                f"{xgb_m.get('r2', 0) - lr_m.get('r2', 0):+.4f} vs baseline",
            )

        st.write("")
        shap_sum = OUTPUT_DIR / "shap_summary.png"
        shap_bar = OUTPUT_DIR / "shap_bar.png"
        sc1, sc2 = st.columns(2)
        with sc1:
            if shap_sum.exists():
                with st.container(border=True):
                    st.image(str(shap_sum), caption="SHAP Summary Plot · Global Feature Impact", use_container_width=True)
        with sc2:
            if shap_bar.exists():
                with st.container(border=True):
                    st.image(str(shap_bar), caption="SHAP Bar Chart · Mean |SHAP Value|", use_container_width=True)

    # ===================================================================
    # TAB 3: Methodology & Evaluation
    # ===================================================================
    with tab3:
        st.markdown('<div class="section-kicker">Architecture & Validation</div>', unsafe_allow_html=True)
        st.subheader("End-to-End Pipeline Architecture")

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                """
                <div class="step-card">
                    <span class="step-num">Step 0 · PDF Parse</span>
                    <div class="step-title">Official PMBI Extraction</div>
                    <p class="step-desc">Parses all 2,453 items from the Dec 2026 PMBI MRP PDF using coordinate-clustered <code>pdfplumber</code> anchors (0 gaps).</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                """
                <div class="step-card">
                    <span class="step-num">Step 1 · Normalize</span>
                    <div class="step-title">Cleaning &amp; Canonical Keys</div>
                    <p class="step-desc">Extracts unit counts &amp; dosage forms, unifies salt spellings, strips IP/BP/HCl modifiers, and sorts FDCs into <code>comp_key</code>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                """
                <div class="step-card">
                    <span class="step-num">Step 2 · Match</span>
                    <div class="step-title">Hybrid 3-Way Scoring</div>
                    <p class="step-desc">Exact <code>(comp_key, dosage_form)</code> match followed by <code>rapidfuzz</code> (≥88) with a strength-signature safety guard.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s4:
            st.markdown(
                """
                <div class="step-card">
                    <span class="step-num">Step 3 · Explain</span>
                    <div class="step-title">XGBoost + SHAP + Agent</div>
                    <p class="step-desc">Predicts <code>log(price_premium_ratio)</code> from non-price features only, surfaced via SHAP plots and a tool-calling AI agent.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if eval_summary:
            st.write("")
            st.markdown('<div class="section-kicker">Scale</div>', unsafe_allow_html=True)
            st.subheader("Dataset Counts")
            dc = eval_summary.get("dataset_counts", {})
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Cleaned Branded SKUs", f"{dc.get('cleaned_branded_rows', 0):,}")
            d2.metric("Unique Branded comp_keys", f"{dc.get('unique_branded_comp_keys', 0):,}")
            d3.metric("Jan Aushadhi SKUs", f"{dc.get('cleaned_jan_aushadhi_rows', 0):,}")
            d4.metric("Ground-Truth Audit Rows", f"{dc.get('ground_truth_brand_savings_rows', 0):,}")

            st.write("")
            st.markdown('<div class="section-kicker">Matching Study</div>', unsafe_allow_html=True)
            st.subheader("Ablation Study: Exact Only vs. Exact + Fuzzy")
            ab = eval_summary.get("ablation_study", {})
            ex = ab.get("exact_only", {})
            bo = ab.get("exact_plus_fuzzy", {})
            gain = ab.get("coverage_gain", {})

            ab_df = pd.DataFrame([
                {
                    "Strategy": "Stage 1 · Exact Match Only",
                    "Matched Branded Rows": f"{ex.get('matched_rows', 0):,}",
                    "Row Coverage (%)": ex.get("row_coverage_pct", 0),
                    "Unique Pairs": f"{ex.get('matched_unique_pairs', 0):,}",
                    "Match Confidence": "1.0000",
                    "Open Mkt Beats JA": f"{ex.get('open_market_beats_ja_rows', 0):,}",
                },
                {
                    "Strategy": f"Stage 1 + 2 · Exact + Fuzzy (≥ {bo.get('fuzzy_threshold', 88)})",
                    "Matched Branded Rows": f"{bo.get('matched_rows', 0):,}",
                    "Row Coverage (%)": bo.get("row_coverage_pct", 0),
                    "Unique Pairs": f"{bo.get('matched_unique_pairs', 0):,}",
                    "Match Confidence": f"Fuzzy avg {bo.get('avg_fuzzy_confidence', 0):.4f}",
                    "Open Mkt Beats JA": f"{bo.get('open_market_beats_ja_rows', 0):,}",
                },
            ])
            st.dataframe(ab_df, use_container_width=True, hide_index=True)
            st.info(
                f"**Coverage Gain from Fuzzy Fallback:** **+{gain.get('additional_rows', 0):,}** branded rows "
                f"(+{gain.get('row_coverage_pct_points', 0)} pp, +{gain.get('relative_row_gain_pct', 0)}% relative) "
                f"across **+{gain.get('additional_unique_pairs', 0):,}** additional unique `(comp_key, dosage_form)` pairs."
            )

            sample_fuzzy = ab.get("sample_fuzzy_matches", [])
            if sample_fuzzy:
                with st.expander("🔍 Inspect Top Fuzzy Matches (Qualitative Quality Audit)"):
                    st.dataframe(pd.DataFrame(sample_fuzzy), use_container_width=True, hide_index=True)

            st.write("")
            st.markdown('<div class="section-kicker">Benchmark Accuracy</div>', unsafe_allow_html=True)
            st.subheader("Ground-Truth Validation (`jan-aushadhi-brand-savings-list.csv`)")
            gt = eval_summary.get("ground_truth_validation", {})
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("GT Salt Match (Exact)", f"{gt.get('salt_match_rate_exact_pct', 0)}%")
            g2.metric("GT Salt Match (Exact + Fuzzy)", f"{gt.get('salt_match_rate_total_pct', 0)}%")
            g3.metric("GT comp_key in Branded DB", f"{gt.get('gt_comp_present_in_branded_pct', 0)}%")
            g4.metric("JA Price/Unit MAE vs GT", fmt_rs(gt.get("ja_price_per_unit_mae_rs")))

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Precision", f"{gt.get('precision', 0):.4f}")
            p2.metric("Recall", f"{gt.get('recall', 0):.4f}")
            p3.metric("F1 Score", f"{gt.get('f1_score', 0):.4f}")
            p4.metric("Median % Error (JA PPU)", f"{gt.get('ja_price_per_unit_median_pct_error', 0)}%")

    # ===================================================================
    # TAB 4: Agentic AI Prescription & Price-Anomaly Auditor
    # ===================================================================
    with tab4:
        st.markdown('<div class="section-kicker">Grounded Tool-Calling Assistant</div>', unsafe_allow_html=True)
        st.subheader("🤖 AI Prescription & Price-Anomaly Auditor Agent")
        st.caption(
            "Every ₹ figure, composition, prediction, and SHAP driver comes directly from deterministic Python tools "
            "(`lookup_medicine_price`, `find_alternatives`, `explain_price_anomaly`, `audit_prescription_text`)."
        )

        # Use the shared Gemini API key & model configured in the sidebar
        api_key_input = shared_api_key
        gemini_model = shared_model

        if api_key_input:
            st.markdown(
                f'<div class="badge-row"><span class="badge badge-exact">● Engine: Gemini Tool-Calling ({html.escape(gemini_model)}) + Live Web Fallback</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="badge-row"><span class="badge badge-teal">● Engine: Offline Deterministic Mode (Add key in sidebar for Gemini + Live Web Lookup)</span></div>',
                unsafe_allow_html=True,
            )

        # Prompt chips
        ex_c1, ex_c2, ex_c3 = st.columns(3)
        ex_c1.button(
            "📋 Multi-Drug Prescription Audit",
            use_container_width=True,
            on_click=_set_agent_query,
            args=("Augmentin 625 Duo 10 tabs, Pan 40 15 tabs, Dolo 650 15 tabs, Telma 40 30 tabs",),
        )
        ex_c2.button(
            "🔎 Why Is Augmentin Expensive? (SHAP)",
            use_container_width=True,
            on_click=_set_agent_query,
            args=("Why is Augmentin 625 Duo so expensive compared to generics? Explain with SHAP.",),
        )
        ex_c3.button(
            "💊 Single-Drug Audit (Azithral 500)",
            use_container_width=True,
            on_click=_set_agent_query,
            args=("Audit Azithral 500 and show the cheapest alternatives.",),
        )

        agent_query = st.text_area(
            "Paste a prescription list or ask a price-gap question:",
            key="agent_query",
            height=96,
        )

        run_clicked = st.button("🚀 Run AI Auditor Agent", type="primary")

        if run_clicked and agent_query.strip():
            from agent import run_gemini_agent, run_offline_agent

            model_bundle = load_xgb_bundle()
            with st.spinner("Running grounded tools and generating audit report..."):
                try:
                    if api_key_input:
                        report_md, trace, audit_data = run_gemini_agent(
                            agent_query.strip(),
                            api_key=api_key_input,
                            df=df,
                            model_bundle=model_bundle,
                            model_name=gemini_model,
                        )
                        mode_used = f"Gemini ({gemini_model})"
                    else:
                        report_md, trace, audit_data = run_offline_agent(
                            agent_query.strip(),
                            df=df,
                            model_bundle=model_bundle,
                        )
                        mode_used = "Offline Deterministic"
                except Exception as exc:
                    st.warning(f"Gemini call failed ({exc}). Falling back to Offline Deterministic Agent.")
                    report_md, trace, audit_data = run_offline_agent(
                        agent_query.strip(),
                        df=df,
                        model_bundle=model_bundle,
                    )
                    mode_used = "Offline Fallback"

            st.session_state["agent_last_result"] = {
                "report_md": report_md,
                "trace": trace,
                "audit_data": audit_data,
                "mode_used": mode_used,
            }

        last_res = st.session_state.get("agent_last_result")
        if last_res:
            st.divider()
            st.caption(
                f"Completed via **{last_res['mode_used']}** &nbsp;·&nbsp; "
                f"**{len(last_res['trace'])} tool call(s)** executed"
            )

            audit_data = last_res.get("audit_data")
            if audit_data:
                ak1, ak2, ak3, ak4 = st.columns(4)
                ak1.metric("Branded Total", fmt_rs(audit_data["total_brand_cost_rs"]))
                ak2.metric("Cheapest Open-Market", fmt_rs(audit_data["total_cheapest_open_market_rs"]))
                ak3.metric("Best 3-Way Total", fmt_rs(audit_data["total_best_3way_rs"]))
                ak4.metric(
                    "Total Saving",
                    fmt_rs(audit_data["total_potential_saving_rs"]),
                    f"{audit_data['total_saving_pct']}% · {fmt_rs(audit_data['annualized_saving_if_chronic_rs'])}/yr",
                )

            with st.container(border=True):
                st.markdown(last_res["report_md"])

            # Offer live web lookup for any unmatched items in a prescription audit
            if audit_data:
                missing_items = [
                    it["requested"]
                    for it in audit_data.get("line_items", [])
                    if not it.get("found")
                ]
                if missing_items:
                    with st.expander(f"🌐 {len(missing_items)} medicine(s) not in local dataset — Check Live Prices"):
                        for miss_name in missing_items:
                            st.markdown(f"**{miss_name}**")
                            _render_live_web_lookup(
                                medicine_name=miss_name,
                                api_key=api_key_input,
                                model_name=gemini_model,
                                key_prefix="t4_missing",
                                button_label=f"🌐 Check Live Price: {miss_name[:28]}",
                            )

            btn_c1, btn_c2 = st.columns([1.2, 3])
            with btn_c1:
                st.download_button(
                    label="⬇️ Download Report (.md)",
                    data=last_res["report_md"],
                    file_name="prescription_price_audit_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            with st.expander(f"🛠️ Live Agent Tool-Call Trace ({len(last_res['trace'])} calls)"):
                for step in last_res["trace"]:
                    st.markdown(f"**Step {step['step']} — `{step['tool']}`**")
                    st.code(json.dumps(step["args"], indent=2), language="json")
                    st.json(step["result"])

    # Clean footer
    st.markdown(
        '<div class="app-footer">'
        "Brand-to-Generic Price Gap Auditor · 2025 Kaggle Branded Dataset &amp; Official Dec 2026 PMBI Jan Aushadhi List · "
        "Informational use only — consult a qualified doctor or pharmacist."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
