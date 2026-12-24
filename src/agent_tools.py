"""
agent_tools.py
--------------
Deterministic, grounded Python tools for the Agentic AI Prescription &
Price-Anomaly Auditor.

Every price, composition, alternative, prediction, and SHAP value is computed
directly from outputs/scored_medicines.csv and outputs/xgb_driver_model.joblib
so the LLM agent never hallucinates figures.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"


def load_model_bundle(path: Optional[Path] = None) -> dict:
    """Load the saved XGBoost driver model bundle."""
    bundle_path = path or (OUTPUT_DIR / "xgb_driver_model.joblib")
    return joblib.load(bundle_path)


def _safe_float(val: Any, decimals: int = 2) -> Optional[float]:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    try:
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return None
        return round(v, decimals)
    except (TypeError, ValueError):
        return None


def _row_to_dict(r: pd.Series) -> Dict[str, Any]:
    """Convert a scored_medicines DataFrame row into a clean JSON-serializable dict."""
    ja_ppu = _safe_float(r.get("ja_price_per_unit"), 3)
    pack_units = _safe_float(r.get("pack_units"), 2) or 1.0
    brand_ppu = _safe_float(r.get("price_per_unit"), 3) or 0.0
    mkt_ppu = _safe_float(r.get("cheapest_market_price_per_unit"), 3) or 0.0
    lowest_ppu = _safe_float(r.get("lowest_equiv_price_per_unit"), 3) or mkt_ppu
    match_type = str(r.get("match_type", "unmatched"))
    conf = _safe_float(r.get("match_confidence"), 4) or 0.0

    safety_flags: List[str] = []
    comp_key_str = str(r.get("comp_key", ""))
    ja_ck_str = str(r.get("ja_comp_key", "")) if pd.notna(r.get("ja_comp_key")) else ""
    ratio_val = _safe_float(r.get("price_premium_ratio"), 2) or 1.0

    if match_type == "fuzzy":
        b_parts = [p for p in comp_key_str.split("|") if p.strip()]
        j_parts = [p for p in ja_ck_str.split("|") if p.strip()] if ja_ck_str else []
        b_missing_str = any(":" not in p for p in b_parts)
        j_missing_str = any(":" not in p for p in j_parts) if j_parts else False
        if (j_parts and len(b_parts) != len(j_parts)) or b_missing_str or j_missing_str or conf < 0.92:
            safety_flags.append(
                f"HIGH-CAUTION fuzzy match (confidence {conf:.2f}) — salt/strength may differ; "
                f"MANDATORY pharmacist verification before considering."
            )
        else:
            safety_flags.append(f"Fuzzy match (confidence {conf:.2f}) — verify exact salt & strength with pharmacist.")
    elif match_type == "unmatched":
        safety_flags.append("No official Jan Aushadhi listing matched — open-market benchmark only.")
    if match_type in ("exact", "fuzzy") and str(r.get("cheapest_source")) == "Open Market Generic":
        safety_flags.append("Open-market generic is cheaper than Jan Aushadhi on unit-dose basis.")
    if ratio_val > 50:
        safety_flags.append(
            f"Extreme price ratio ({ratio_val:.0f}x) — likely pack-unit difference (e.g., vial vs mL, L vs mL). "
            f"Verify pack sizes before comparing."
        )
    if str(r.get("dosage_form")) == "injection":
        safety_flags.append("Injectable medicine — never substitute without prescribing physician approval.")
    elif str(r.get("dosage_form")) == "inhaler":
        safety_flags.append("Inhaler device — confirm dose/puff delivery equivalence with doctor/pharmacist.")

    return {
        "name": str(r.get("name", "")),
        "manufacturer": str(r.get("manufacturer_name", "Unknown")),
        "pack_size_label": str(r.get("pack_size_label", "")),
        "pack_units": pack_units,
        "brand_pack_mrp_rs": _safe_float(r.get("price"), 2),
        "brand_price_per_unit_rs": brand_ppu,
        "comp_key": str(r.get("comp_key", "")),
        "dosage_form": str(r.get("dosage_form", "")),
        "therapeutic_category": str(r.get("therapeutic_category", "")),
        "num_ingredients": int(r.get("num_ingredients", 1) or 1),
        "is_fdc": bool(r.get("is_fdc", 0)),
        "competing_brand_count": int(r.get("competing_brand_count", 1) or 1),
        "match_type": match_type,
        "match_confidence": conf,
        "cheapest_source": str(r.get("cheapest_source", "Open Market Generic")),
        "cheapest_market_brand": str(r.get("cheapest_market_brand", "")),
        "cheapest_market_manufacturer": str(r.get("cheapest_market_manufacturer", "")),
        "cheapest_market_price_per_unit_rs": mkt_ppu,
        "cheapest_market_equiv_pack_rs": round(mkt_ppu * pack_units, 2),
        "jan_aushadhi_drug_code": str(r.get("drug_code")) if pd.notna(r.get("drug_code")) else None,
        "jan_aushadhi_generic_name": str(r.get("generic_name")) if pd.notna(r.get("generic_name")) else None,
        "jan_aushadhi_price_per_unit_rs": ja_ppu,
        "jan_aushadhi_equiv_pack_rs": round(ja_ppu * pack_units, 2) if ja_ppu is not None else None,
        "lowest_equiv_price_per_unit_rs": lowest_ppu,
        "price_premium_ratio": _safe_float(r.get("price_premium_ratio"), 2),
        "saving_per_unit_rs": _safe_float(r.get("abs_saving_per_unit"), 2),
        "saving_per_pack_rs": _safe_float(r.get("abs_saving_per_pack"), 2),
        "safety_flags": safety_flags,
    }


def _find_best_row(df: pd.DataFrame, medicine_name: str) -> Tuple[Optional[pd.Series], str]:
    """Locate the best matching row for a medicine name (exact -> substring -> fuzzy)."""
    q = str(medicine_name).strip().lower()
    if not q:
        return None, "empty"

    if "name_lower" in df.columns:
        names_lower = df["name_lower"]
    else:
        names_lower = df["name"].astype(str).str.lower()

    # 1. Exact match
    exact = df[names_lower == q]
    if not exact.empty:
        return exact.sort_values("competing_brand_count", ascending=False).iloc[0], "exact_name"

    # 2. Substring match (prefer shortest name containing all query tokens)
    sub = df[names_lower.str.contains(q, regex=False, na=False)]
    if not sub.empty:
        sub_copy = sub.head(200).copy()
        sub_copy["_len"] = sub_copy["name"].str.len()
        return sub_copy.sort_values(["_len", "competing_brand_count"], ascending=[True, False]).iloc[0], "partial_name"

    # 3. Token-level AND match (e.g. "Augmentin 625" matching "Augmentin 625 Duo Tablet")
    tokens = [t for t in re.split(r"[\s\-]+", q) if len(t) >= 2]
    if tokens:
        mask = pd.Series(True, index=df.index)
        for t in tokens[:4]:
            mask &= names_lower.str.contains(t, regex=False, na=False)
        tok_hits = df[mask]
        if not tok_hits.empty:
            tok_copy = tok_hits.head(200).copy()
            tok_copy["_len"] = tok_copy["name"].str.len()
            return tok_copy.sort_values(["_len", "competing_brand_count"], ascending=[True, False]).iloc[0], "token_match"

    # 4. Fuzzy fallback on first-letter bucket for speed
    first_char = q[0]
    bucket = df[names_lower.str.startswith(first_char, na=False)]
    if len(bucket) > 0:
        choices = bucket["name"].astype(str).tolist()
        best = process.extractOne(medicine_name, choices, scorer=fuzz.WRatio, score_cutoff=78)
        if best is not None:
            matched_name = best[0]
            hit = bucket[bucket["name"] == matched_name].iloc[0]
            return hit, f"fuzzy_name ({round(best[1]/100.0, 2)})"

    return None, "not_found"


def lookup_medicine_price(df: pd.DataFrame, medicine_name: str) -> Dict[str, Any]:
    """Tool 1: Look up a branded medicine and return its grounded 3-way price benchmark."""
    row, match_how = _find_best_row(df, medicine_name)
    if row is None:
        return {
            "found": False,
            "query": medicine_name,
            "message": f"No medicine matching '{medicine_name}' was found in the catalog.",
        }
    out = _row_to_dict(row)
    out["found"] = True
    out["query"] = medicine_name
    out["name_match_method"] = match_how
    return out


def find_alternatives(
    df: pd.DataFrame,
    comp_key: str,
    dosage_form: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Tool 2: Return the cheapest open-market equivalents and Jan Aushadhi listing."""
    sub = df[(df["comp_key"] == comp_key) & (df["dosage_form"] == dosage_form)]
    if sub.empty:
        return {
            "found": False,
            "comp_key": comp_key,
            "dosage_form": dosage_form,
            "alternatives": [],
        }

    top_rows = sub.sort_values("price_per_unit", ascending=True).head(max(1, min(top_k, 10)))
    alts = [
        {
            "name": str(r.name),
            "manufacturer": str(r.manufacturer_name),
            "pack_size_label": str(r.pack_size_label),
            "pack_mrp_rs": _safe_float(r.price, 2),
            "price_per_unit_rs": _safe_float(r.price_per_unit, 3),
        }
        for r in top_rows.itertuples(index=False)
    ]

    first = sub.iloc[0]
    ja_info = None
    if pd.notna(first.get("ja_price_per_unit")):
        ja_info = {
            "drug_code": str(first.get("drug_code", "")),
            "generic_name": str(first.get("generic_name", "")),
            "ja_mrp_rs": _safe_float(first.get("ja_mrp"), 2),
            "ja_pack_units": _safe_float(first.get("pack_units_y") if "pack_units_y" in first else first.get("ja_pack_units"), 2),
            "ja_price_per_unit_rs": _safe_float(first.get("ja_price_per_unit"), 3),
            "match_type": str(first.get("match_type", "")),
            "match_confidence": _safe_float(first.get("match_confidence"), 4),
        }

    return {
        "found": True,
        "comp_key": comp_key,
        "dosage_form": dosage_form,
        "total_competing_brands": int(len(sub)),
        "jan_aushadhi": ja_info,
        "cheapest_open_market_alternatives": alts,
    }


def _build_single_feature_row(row: pd.Series, df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Construct the exact non-price feature row expected by xgb_driver_model.joblib."""
    mfg = str(row.get("manufacturer_name", "Unknown"))
    top_mfgs = set(meta.get("top_manufacturers", []))
    mfg_freq = float((df["manufacturer_name"] == mfg).sum())
    return pd.DataFrame([{
        "manufacturer_freq": mfg_freq,
        "manufacturer_top": mfg if mfg in top_mfgs else "Other",
        "competing_brand_count": float(row.get("competing_brand_count", 1) or 1),
        "num_ingredients": float(row.get("num_ingredients", 1) or 1),
        "is_fdc": int(row.get("is_fdc", 0) or 0),
        "dosage_form": str(row.get("dosage_form", "other")),
        "therapeutic_category": str(row.get("therapeutic_category", "Other / General")),
    }])


def explain_price_anomaly(
    df: pd.DataFrame,
    model_bundle: dict,
    medicine_name: str,
) -> Dict[str, Any]:
    """
    Tool 3: Predict expected price_premium_ratio using ONLY non-price features
    (XGBoost) and compute local SHAP drivers explaining why the drug is priced
    higher or lower than expected market peers.
    """
    row, match_how = _find_best_row(df, medicine_name)
    if row is None:
        return {
            "found": False,
            "query": medicine_name,
            "message": f"No medicine matching '{medicine_name}' was found in the catalog.",
        }

    preprocessor = model_bundle["preprocessor"]
    model = model_bundle["model"]
    feature_names = model_bundle["feature_names"]
    meta = model_bundle["meta"]

    X_row = _build_single_feature_row(row, df, meta)
    X_enc = preprocessor.transform(X_row)
    X_enc_df = pd.DataFrame(X_enc, columns=feature_names)

    pred_log_ratio = float(model.predict(X_enc)[0])
    expected_ratio = float(np.exp(pred_log_ratio))
    actual_ratio = float(row.get("price_premium_ratio", 1.0) or 1.0)
    ratio_gap_pct = (actual_ratio - expected_ratio) / expected_ratio * 100.0 if expected_ratio > 0 else 0.0

    # Local SHAP explanation
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_enc_df)[0]

    contribs = [
        {"feature": feature_names[i], "shap_value": round(float(shap_vals[i]), 4)}
        for i in range(len(feature_names))
    ]
    contribs_sorted = sorted(contribs, key=lambda x: abs(x["shap_value"]), reverse=True)
    top_push_up = [c for c in contribs_sorted if c["shap_value"] > 0][:4]
    top_push_down = [c for c in contribs_sorted if c["shap_value"] < 0][:4]

    if ratio_gap_pct >= 50:
        verdict = "HIGH ANOMALY (significantly more expensive than predicted for its non-price profile)"
    elif ratio_gap_pct >= 15:
        verdict = "ABOVE EXPECTED (moderately pricier than similar drugs)"
    elif ratio_gap_pct <= -30:
        verdict = "BELOW EXPECTED (relatively competitively priced vs peers)"
    else:
        verdict = "IN LINE WITH EXPECTED (close to model prediction)"

    return {
        "found": True,
        "query": medicine_name,
        "matched_name": str(row.get("name")),
        "name_match_method": match_how,
        "comp_key": str(row.get("comp_key")),
        "dosage_form": str(row.get("dosage_form")),
        "therapeutic_category": str(row.get("therapeutic_category")),
        "actual_price_premium_ratio": round(actual_ratio, 2),
        "predicted_expected_ratio": round(expected_ratio, 2),
        "deviation_from_expected_pct": round(ratio_gap_pct, 1),
        "verdict": verdict,
        "top_drivers_increasing_markup": top_push_up,
        "top_drivers_lowering_markup": top_push_down,
        "non_price_features_used": X_row.to_dict(orient="records")[0],
    }


def parse_prescription_items(raw_text: str) -> List[Dict[str, Any]]:
    """
    Parse free-text prescription lines into [{name, qty_units}].
    Handles commas, newlines, semicolons, bullets, and optional counts like '10 tabs' or 'x15'.
    """
    # Strip conversational wrapper phrases if present
    cleaned = re.sub(
        r"^(audit|check|compare|analyze|analyse|find generics for|price check)\s+(this|my|the)?\s*(prescription|medicines|list)?\s*[:\-]?\s*",
        "",
        raw_text.strip(),
        flags=re.IGNORECASE,
    )
    chunks = [c.strip(" -•*\t.") for c in re.split(r"[\n,;]+", cleaned) if c.strip(" -•*\t.")]
    items: List[Dict[str, Any]] = []

    for ch in chunks:
        qty: Optional[float] = None
        # Pattern: "x 10", "10 tabs", "15 tablets", "10 capsules"
        m_qty = re.search(r"(?:\bx\s*|\b)(\d+(?:\.\d+)?)\s*(?:tabs?|tablets?|caps?|capsules?|units?|pcs?|nos?)\b", ch, re.I)
        if m_qty:
            qty = float(m_qty.group(1))
            name_part = (ch[: m_qty.start()] + " " + ch[m_qty.end() :]).strip(" -–:,.")
        else:
            m_x = re.search(r"\bx\s*(\d+(?:\.\d+)?)\s*$", ch, re.I)
            if m_x:
                qty = float(m_x.group(1))
                name_part = ch[: m_x.start()].strip(" -–:,.")
            else:
                name_part = ch.strip()

        if len(name_part) >= 2:
            items.append({"raw_item": ch, "name": name_part, "requested_units": qty})

    return items


def audit_prescription_text(df: pd.DataFrame, raw_text: str) -> Dict[str, Any]:
    """
    Tool 4: Audit a full multi-medicine prescription list.
    Computes total Brand MRP, Cheapest Open-Market Equivalent, Best 3-Way Cost
    (including Jan Aushadhi), total savings, and per-item safety flags.
    """
    parsed_items = parse_prescription_items(raw_text)
    results = []

    total_brand = 0.0
    total_mkt = 0.0
    total_best = 0.0
    matched_count = 0

    for item in parsed_items:
        res = lookup_medicine_price(df, item["name"])
        if not res["found"]:
            results.append({
                "requested": item["raw_item"],
                "found": False,
                "status": "Not Found in Catalog",
            })
            continue

        matched_count += 1
        units = float(item["requested_units"] or res["pack_units"] or 1.0)
        brand_cost = round(res["brand_price_per_unit_rs"] * units, 2)
        mkt_cost = round(res["cheapest_market_price_per_unit_rs"] * units, 2)
        best_cost = round(res["lowest_equiv_price_per_unit_rs"] * units, 2)
        ja_cost = (
            round(res["jan_aushadhi_price_per_unit_rs"] * units, 2)
            if res["jan_aushadhi_price_per_unit_rs"] is not None
            else None
        )

        total_brand += brand_cost
        total_mkt += mkt_cost
        total_best += best_cost

        results.append({
            "requested": item["raw_item"],
            "found": True,
            "matched_name": res["name"],
            "comp_key": res["comp_key"],
            "dosage_form": res["dosage_form"],
            "units_costed": units,
            "brand_cost_rs": brand_cost,
            "cheapest_market_brand": res["cheapest_market_brand"],
            "cheapest_market_cost_rs": mkt_cost,
            "jan_aushadhi_cost_rs": ja_cost,
            "best_3way_cost_rs": best_cost,
            "cheapest_source": res["cheapest_source"],
            "saving_rs": round(brand_cost - best_cost, 2),
            "price_premium_ratio": res["price_premium_ratio"],
            "match_type": res["match_type"],
            "match_confidence": res["match_confidence"],
            "safety_flags": res["safety_flags"],
        })

    return {
        "items_parsed": len(parsed_items),
        "items_matched": matched_count,
        "total_brand_cost_rs": round(total_brand, 2),
        "total_cheapest_open_market_rs": round(total_mkt, 2),
        "total_best_3way_rs": round(total_best, 2),
        "total_potential_saving_rs": round(max(total_brand - total_best, 0.0), 2),
        "total_saving_pct": round((total_brand - total_best) / total_brand * 100.0, 1) if total_brand > 0 else 0.0,
        "annualized_saving_if_chronic_rs": round(max(total_brand - total_best, 0.0) * 12, 2),
        "line_items": results,
    }
