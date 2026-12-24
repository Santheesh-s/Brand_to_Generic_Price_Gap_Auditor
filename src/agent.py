"""
agent.py
--------
Dual-mode Agentic AI orchestrator for the Brand-to-Generic Price Gap Auditor:
  1. Gemini Function-Calling Agent (uses google-genai SDK when GEMINI_API_KEY is set)
  2. Offline Deterministic Agent Fallback (runs the exact same grounded tools with
     zero API dependency so the Streamlit demo never fails during a viva!)
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agent_tools import (
    audit_prescription_text,
    explain_price_anomaly,
    find_alternatives,
    lookup_medicine_price,
)

SAFETY_SYSTEM_PROMPT = """You are the **Brand-to-Generic Price Gap Auditor AI Agent** for Indian medicines.

STRICT SAFETY & GROUNDING RULES:
1. NEVER invent, estimate, or recall any medicine price, composition, dosage, or Jan Aushadhi MRP from memory. ALWAYS call the provided Python tools first.
2. Every single ₹ number and `comp_key` you cite must come verbatim from tool outputs.
3. Explicitly flag any match where `match_type == "fuzzy"` (confidence < 1.0) or where `dosage_form == "injection"` as requiring pharmacist/physician verification.
4. Highlight when an open-market generic beats Jan Aushadhi on a unit-dose basis.
5. When explaining WHY a medicine is expensive, call `explain_price_anomaly` and cite the XGBoost actual vs. expected ratio and top SHAP drivers (computed strictly from non-price features).
6. End every response with a short **"Questions to Ask Your Doctor / Pharmacist"** checklist and the mandatory disclaimer:
   *"Informational price comparison only. Always consult a doctor or pharmacist before switching medicines."*
7. Keep responses crisp, structured, and easy for a patient to read using Markdown tables and bullet points.
"""


def _detect_intent(user_query: str) -> str:
    """Simple intent detector for the offline deterministic fallback agent."""
    q = user_query.strip().lower()
    if "," in q or "\n" in q or ";" in q or any(w in q for w in ("prescription", "audit", "list", "tabs", "strips")):
        return "prescription_audit"
    if any(w in q for w in ("why", "explain", "shap", "anomaly", "overpriced", "expensive", "driver")):
        return "price_anomaly"
    return "single_lookup"


def _extract_drug_from_question(user_query: str) -> str:
    """Strip common question framing words to isolate the brand name."""
    s = user_query.strip().rstrip("?.!")
    patterns = [
        r"^(why is|why does|explain why|explain|analyze|analyse|audit|check|compare|lookup|find alternatives for)\s+",
        r"\s+(so expensive|expensive|overpriced|priced high|price anomaly|compared to generics|generics|alternatives|price gap|price|shap).*$",
    ]
    for pat in patterns:
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
    return s or user_query.strip()


def run_offline_agent(
    user_query: str,
    df: pd.DataFrame,
    model_bundle: Optional[dict],
) -> Tuple[str, List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Deterministic multi-step agent fallback executing the exact same grounded tools.
    Returns (markdown_report, tool_trace, structured_audit).
    """
    trace: List[Dict[str, Any]] = []
    intent = _detect_intent(user_query)

    if intent == "prescription_audit":
        audit = audit_prescription_text(df, user_query)
        trace.append({
            "step": 1,
            "tool": "audit_prescription_text",
            "args": {"raw_text": user_query},
            "result": audit,
        })

        # Run SHAP anomaly check on up to 2 highest-ratio matched items
        found_items = [x for x in audit["line_items"] if x.get("found")]
        anomaly_notes = []
        if model_bundle and found_items:
            top_items = sorted(found_items, key=lambda x: x.get("price_premium_ratio") or 0, reverse=True)[:2]
            for idx, it in enumerate(top_items, start=2):
                anom = explain_price_anomaly(df, model_bundle, it["matched_name"])
                trace.append({
                    "step": idx,
                    "tool": "explain_price_anomaly",
                    "args": {"medicine_name": it["matched_name"]},
                    "result": anom,
                })
                if anom.get("found"):
                    anomaly_notes.append(anom)

        lines = [
            "### Prescription Price-Gap Audit Report",
            f"- **Items matched:** {audit['items_matched']} / {audit['items_parsed']}",
            f"- **Total Branded MRP:** ₹{audit['total_brand_cost_rs']:,.2f}",
            f"- **Cheapest Open-Market Equivalent:** ₹{audit['total_cheapest_open_market_rs']:,.2f}",
            f"- **Best 3-Way Total (incl. Jan Aushadhi):** ₹{audit['total_best_3way_rs']:,.2f}",
            f"- **Total Potential Saving:** **₹{audit['total_potential_saving_rs']:,.2f} ({audit['total_saving_pct']}%)** "
            f"(~₹{audit['annualized_saving_if_chronic_rs']:,.2f}/year if chronic monthly use)",
            "",
            "| Medicine | Composition | Units | Brand (₹) | Open-Mkt (₹) | Jan Aushadhi (₹) | Saving (₹) | Match |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for it in audit["line_items"]:
            if not it.get("found"):
                lines.append(f"| {it['requested']} | *Not found* | — | — | — | — | — | Unmatched |")
                continue
            ja_str = f"₹{it['jan_aushadhi_cost_rs']:.2f}" if it["jan_aushadhi_cost_rs"] is not None else "—"
            badge = f"{it['match_type']} ({it['match_confidence']:.2f})"
            lines.append(
                f"| {it['matched_name']} | `{it['comp_key']}` | {it['units_costed']:g} | "
                f"₹{it['brand_cost_rs']:.2f} | ₹{it['cheapest_market_cost_rs']:.2f} | "
                f"{ja_str} | **₹{it['saving_rs']:.2f}** | {badge} |"
            )

        if anomaly_notes:
            lines.append("\n### Highest Price-Premium Anomaly Explanations (XGBoost + SHAP)")
            for anom in anomaly_notes:
                up = ", ".join(f"`{d['feature']}` (+{d['shap_value']})" for d in anom["top_drivers_increasing_markup"][:3]) or "none"
                down = ", ".join(f"`{d['feature']}` ({d['shap_value']})" for d in anom["top_drivers_lowering_markup"][:2]) or "none"
                lines.append(
                    f"- **{anom['matched_name']}**: Actual **{anom['actual_price_premium_ratio']}×** vs. "
                    f"predicted **{anom['predicted_expected_ratio']}×** ({anom['deviation_from_expected_pct']:+.1f}%) — "
                    f"*{anom['verdict']}*. Drivers pushing markup up: {up}; lowering: {down}."
                )

        # Safety notes
        flagged = [it for it in found_items if it.get("safety_flags")]
        if flagged:
            lines.append("\n### Safety & Verification Flags")
            for it in flagged:
                lines.append(f"- **{it['matched_name']}**: " + " · ".join(it["safety_flags"]))

        lines.extend([
            "\n### Questions to Ask Your Doctor / Pharmacist",
            "- Can I substitute these branded medicines with bioequivalent generics containing the exact same salt, strength, and release profile?",
            "- For any **fuzzy** or **injectable** items flagged above, can you confirm exact formulation equivalence before dispensing?",
            "- Are the cheapest open-market generics or PMBJP Jan Aushadhi versions stocked at a licensed pharmacy near me?",
            "",
            "*Informational price comparison only. Always consult a doctor or pharmacist before switching medicines.*",
        ])
        return "\n".join(lines), trace, audit

    # Single-drug lookup or SHAP anomaly investigation
    drug_query = _extract_drug_from_question(user_query)
    lookup = lookup_medicine_price(df, drug_query)
    trace.append({
        "step": 1,
        "tool": "lookup_medicine_price",
        "args": {"medicine_name": drug_query},
        "result": lookup,
    })

    if not lookup.get("found"):
        return (
            f"I could not find **{drug_query}** in the catalog. Try a shorter brand name (e.g., `Augmentin 625`, `Pan 40`, `Dolo 650`).\n\n"
            "*Informational price comparison only. Always consult a doctor or pharmacist before switching medicines.*",
            trace,
            None,
        )

    alts = find_alternatives(df, lookup["comp_key"], lookup["dosage_form"], top_k=5)
    trace.append({
        "step": 2,
        "tool": "find_alternatives",
        "args": {"comp_key": lookup["comp_key"], "dosage_form": lookup["dosage_form"], "top_k": 5},
        "result": alts,
    })

    anom = None
    if model_bundle is not None:
        anom = explain_price_anomaly(df, model_bundle, lookup["name"])
        trace.append({
            "step": 3,
            "tool": "explain_price_anomaly",
            "args": {"medicine_name": lookup["name"]},
            "result": anom,
        })

    ja_line = (
        f"₹{lookup['jan_aushadhi_price_per_unit_rs']:.3f}/unit (₹{lookup['jan_aushadhi_equiv_pack_rs']:.2f} equiv pack, code `{lookup['jan_aushadhi_drug_code']}`)"
        if lookup["jan_aushadhi_price_per_unit_rs"] is not None
        else "Not listed in PMBI Jan Aushadhi"
    )
    lines = [
        f"### Audit: {lookup['name']}",
        f"- **Normalized Composition:** `{lookup['comp_key']}` ({lookup['dosage_form']}, {lookup['therapeutic_category']})",
        f"- **Brand MRP:** ₹{lookup['brand_pack_mrp_rs']:.2f} ({lookup['pack_size_label']} → ₹{lookup['brand_price_per_unit_rs']:.3f}/unit)",
        f"- **Cheapest Open-Market Equivalent:** {lookup['cheapest_market_brand']} — ₹{lookup['cheapest_market_price_per_unit_rs']:.3f}/unit (₹{lookup['cheapest_market_equiv_pack_rs']:.2f} equiv pack)",
        f"- **Jan Aushadhi MRP:** {ja_line}",
        f"- **Cheapest Source:** **{lookup['cheapest_source']}** | **Price-Premium Ratio:** **{lookup['price_premium_ratio']}×** | **Saving per pack:** **₹{lookup['saving_per_pack_rs']:.2f}**",
    ]
    if lookup.get("safety_flags"):
        lines.append("\n**Verification Flags:** " + " · ".join(lookup["safety_flags"]))

    if anom and anom.get("found"):
        up = "\n".join(f"  - `{d['feature']}`: `+{d['shap_value']}` (pushes markup higher)" for d in anom["top_drivers_increasing_markup"])
        down = "\n".join(f"  - `{d['feature']}`: `{d['shap_value']}` (pushes markup lower)" for d in anom["top_drivers_lowering_markup"])
        lines.extend([
            "\n### Why Is It Priced This Way? (XGBoost + SHAP Anomaly Check)",
            f"- **Actual vs. Expected Ratio:** **{anom['actual_price_premium_ratio']}×** vs. predicted **{anom['predicted_expected_ratio']}×** ({anom['deviation_from_expected_pct']:+.1f}%)",
            f"- **Verdict:** {anom['verdict']}",
            "- **Top Drivers Increasing Markup:**\n" + (up if up else "  - None"),
            "- **Top Drivers Lowering Markup:**\n" + (down if down else "  - None"),
        ])

    if alts.get("cheapest_open_market_alternatives"):
        lines.append("\n### Cheapest Open-Market Alternatives")
        lines.append("| Brand | Manufacturer | Pack | Pack MRP (₹) | Price/Unit (₹) |")
        lines.append("|---|---|---|---:|---:|")
        for a in alts["cheapest_open_market_alternatives"]:
            lines.append(
                f"| {a['name']} | {a['manufacturer']} | {a['pack_size_label']} | ₹{a['pack_mrp_rs']:.2f} | ₹{a['price_per_unit_rs']:.3f} |"
            )

    lines.extend([
        "\n### Questions to Ask Your Doctor / Pharmacist",
        f"- Is a generic containing `{lookup['comp_key']}` ({lookup['dosage_form']}) appropriate to replace **{lookup['name']}**?",
        "- Does the cheaper alternative match the exact release profile (e.g., plain vs. SR/ER/DR) prescribed?",
        "",
        "*Informational price comparison only. Always consult a doctor or pharmacist before switching medicines.*",
    ])
    return "\n".join(lines), trace, None


def run_gemini_agent(
    user_query: str,
    api_key: str,
    df: pd.DataFrame,
    model_bundle: Optional[dict],
    model_name: str = "gemini-2.5-flash",
    max_turns: int = 8,
) -> Tuple[str, List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    True multi-turn tool-calling agent powered by Google Gemini (`google-genai`).
    Exposes all 4 deterministic Python tools so every figure is grounded.
    """
    from google import genai
    from google.genai import types

    trace: List[Dict[str, Any]] = []
    structured_audit_holder: Dict[str, Any] = {"audit": None}

    def _tool_lookup_medicine_price(medicine_name: str) -> str:
        """Look up a branded Indian medicine and return its normalized composition, 3-way price benchmark (Brand vs Cheapest Open-Market vs Jan Aushadhi), match confidence, and safety flags."""
        res = lookup_medicine_price(df, medicine_name)
        trace.append({"step": len(trace) + 1, "tool": "lookup_medicine_price", "args": {"medicine_name": medicine_name}, "result": res})
        return json.dumps(res)

    def _tool_find_alternatives(comp_key: str, dosage_form: str, top_k: int = 5) -> str:
        """Find the cheapest open-market generic equivalents and PMBI Jan Aushadhi listing for an exact (comp_key, dosage_form)."""
        res = find_alternatives(df, comp_key, dosage_form, top_k=top_k)
        trace.append({"step": len(trace) + 1, "tool": "find_alternatives", "args": {"comp_key": comp_key, "dosage_form": dosage_form, "top_k": top_k}, "result": res})
        return json.dumps(res)

    def _tool_explain_price_anomaly(medicine_name: str) -> str:
        """Predict the expected price_premium_ratio using the XGBoost model (non-price features only) and compute local SHAP values explaining why a medicine is overpriced or competitively priced."""
        if model_bundle is None:
            res = {"found": False, "message": "XGBoost driver model bundle is not loaded."}
        else:
            res = explain_price_anomaly(df, model_bundle, medicine_name)
        trace.append({"step": len(trace) + 1, "tool": "explain_price_anomaly", "args": {"medicine_name": medicine_name}, "result": res})
        return json.dumps(res)

    def _tool_audit_prescription_text(raw_text: str) -> str:
        """Audit a multi-medicine prescription text, computing total Branded MRP, Cheapest Open-Market Equivalent, Best 3-Way Total (including Jan Aushadhi), potential savings, and per-item safety flags."""
        res = audit_prescription_text(df, raw_text)
        structured_audit_holder["audit"] = res
        trace.append({"step": len(trace) + 1, "tool": "audit_prescription_text", "args": {"raw_text": raw_text}, "result": res})
        return json.dumps(res)

    # Give Gemini clean public names matching our tool registry
    _tool_lookup_medicine_price.__name__ = "lookup_medicine_price"
    _tool_find_alternatives.__name__ = "find_alternatives"
    _tool_explain_price_anomaly.__name__ = "explain_price_anomaly"
    _tool_audit_prescription_text.__name__ = "audit_prescription_text"

    tools = [
        _tool_lookup_medicine_price,
        _tool_find_alternatives,
        _tool_explain_price_anomaly,
        _tool_audit_prescription_text,
    ]

    client = genai.Client(api_key=api_key)
    chat = client.chats.create(
        model=model_name,
        config=types.GenerateContentConfig(
            system_instruction=SAFETY_SYSTEM_PROMPT,
            tools=tools,
            temperature=0.1,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=max_turns
            ),
        ),
    )

    response = chat.send_message(user_query)
    text = response.text or "No response generated. Please inspect the tool trace below."
    return text, trace, structured_audit_holder["audit"]


def fetch_live_price_web(
    medicine_name: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """
    Use Google Gemini with live Google Search grounding to look up the current
    Indian MRP, pack size, and generic salt composition of a medicine that is
    missing or potentially outdated in the local 2025/2026 dataset.

    Returns a dict with:
        found, medicine_name, markdown, sources ([{title, uri}]), error
    """
    from google import genai
    from google.genai import types

    if not api_key or not api_key.strip():
        return {
            "found": False,
            "medicine_name": medicine_name,
            "markdown": "",
            "sources": [],
            "error": "No GEMINI_API_KEY provided. Enter a Gemini API key in Settings to enable live web lookup.",
        }

    prompt = (
        f"Find the current Indian MRP (in ₹), pack size, manufacturer, active salt composition "
        f"(with strengths), dosage form, and whether a cheaper Indian generic or Jan Aushadhi "
        f"equivalent exists for the medicine: '{medicine_name}'.\n\n"
        f"Respond concisely in Markdown with:\n"
        f"- **Medicine & Active Salt**\n"
        f"- **Current Indian MRP & Pack Size** (cite the pharmacy listing and date if visible)\n"
        f"- **Unit Price (₹/unit)** calculated from MRP / pack size\n"
        f"- **Generic / Jan Aushadhi Options** (if listed)\n"
        f"- **Confidence Note:** clearly state if the exact strength/pack could not be confirmed.\n"
        f"If you cannot find a reliable Indian price, explicitly say so — NEVER invent a price.\n"
        f"End with: *Live web lookup for informational price comparison only. Always verify MRP on the strip and consult a doctor or pharmacist before switching medicines.*"
    )

    try:
        client = genai.Client(api_key=api_key.strip())
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.1,
            ),
        )

        # Extract grounded web citations cleanly
        sources: List[Dict[str, str]] = []
        seen_uris = set()
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            gm = getattr(candidates[0], "grounding_metadata", None)
            chunks = getattr(gm, "grounding_chunks", None) or []
            for ch in chunks:
                web = getattr(ch, "web", None)
                if web and getattr(web, "uri", None):
                    uri = str(web.uri)
                    if uri not in seen_uris:
                        seen_uris.add(uri)
                        sources.append({
                            "title": str(getattr(web, "title", None) or uri),
                            "uri": uri,
                        })

        md = response.text or "No live price information was returned."
        return {
            "found": True,
            "medicine_name": medicine_name,
            "markdown": md,
            "sources": sources[:6],
            "error": None,
        }
    except Exception as exc:
        return {
            "found": False,
            "medicine_name": medicine_name,
            "markdown": "",
            "sources": [],
            "error": str(exc),
        }
