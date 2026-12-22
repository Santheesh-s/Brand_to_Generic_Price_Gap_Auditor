"""
evaluate.py
-----------
1. Validate matching accuracy against ground truth:
   data/jan-aushadhi-brand-savings-list.csv (362 rows).
2. Run an ablation study comparing:
   - Exact Matching Only
   - Exact + Fuzzy Matching (token_sort_ratio >= 88)

Outputs:
    - outputs/evaluation_summary.json
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_clean_module():
    """Import helpers from src/01_clean_and_parse.py cleanly."""
    spec = importlib.util.spec_from_file_location("clean_mod", ROOT / "src" / "01_clean_and_parse.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    print("=" * 70)
    print("STEP 4: Ground-Truth Evaluation & Matching Ablation Study")
    print("=" * 70)

    clean_mod = _load_clean_module()

    scored = pd.read_csv(OUTPUT_DIR / "scored_medicines.csv", low_memory=False)
    ja = pd.read_csv(OUTPUT_DIR / "cleaned_jan_aushadhi.csv", low_memory=False)
    gt_raw = clean_mod.read_csv_robust(DATA_DIR / "jan-aushadhi-brand-savings-list.csv")

    # ------------------------------------------------------------------
    # 1. Ablation Study: Exact Only vs Exact + Fuzzy (>= 88)
    # ------------------------------------------------------------------
    total_rows = len(scored)
    unique_pairs_total = int(scored[["comp_key", "dosage_form"]].drop_duplicates().shape[0])

    exact_mask = scored["match_type"] == "exact"
    fuzzy_mask = scored["match_type"] == "fuzzy"
    both_mask = exact_mask | fuzzy_mask

    exact_rows = int(exact_mask.sum())
    fuzzy_rows = int(fuzzy_mask.sum())
    both_rows = int(both_mask.sum())

    exact_pairs = int(scored.loc[exact_mask, ["comp_key", "dosage_form"]].drop_duplicates().shape[0])
    fuzzy_pairs = int(scored.loc[fuzzy_mask, ["comp_key", "dosage_form"]].drop_duplicates().shape[0])
    both_pairs = exact_pairs + fuzzy_pairs

    fuzzy_conf = scored.loc[fuzzy_mask, "match_confidence"]
    avg_fuzzy_conf = float(fuzzy_conf.mean()) if len(fuzzy_conf) else 0.0
    med_fuzzy_conf = float(fuzzy_conf.median()) if len(fuzzy_conf) else 0.0

    # Sample top fuzzy matches (by brand count) for transparency / qualitative audit
    sample_fuzzy_df = (
        scored.loc[fuzzy_mask]
        .groupby(["comp_key", "ja_comp_key", "dosage_form", "match_confidence"], as_index=False)
        .agg(brand_rows=("id", "count"))
        .sort_values("brand_rows", ascending=False)
        .head(10)
    )
    sample_fuzzy = sample_fuzzy_df.to_dict(orient="records")

    om_beats_ja_exact = int((exact_mask & (scored["cheapest_source"] == "Open Market Generic")).sum())
    om_beats_ja_both = int((both_mask & (scored["cheapest_source"] == "Open Market Generic")).sum())

    ablation = {
        "total_branded_rows": total_rows,
        "total_unique_comp_form_pairs": unique_pairs_total,
        "exact_only": {
            "matched_rows": exact_rows,
            "row_coverage_pct": round(exact_rows / total_rows * 100, 2),
            "matched_unique_pairs": exact_pairs,
            "pair_coverage_pct": round(exact_pairs / unique_pairs_total * 100, 2),
            "avg_confidence": 1.0,
            "open_market_beats_ja_rows": om_beats_ja_exact,
        },
        "exact_plus_fuzzy": {
            "fuzzy_threshold": 88,
            "matched_rows": both_rows,
            "row_coverage_pct": round(both_rows / total_rows * 100, 2),
            "matched_unique_pairs": both_pairs,
            "pair_coverage_pct": round(both_pairs / unique_pairs_total * 100, 2),
            "fuzzy_only_rows": fuzzy_rows,
            "fuzzy_only_pairs": fuzzy_pairs,
            "avg_fuzzy_confidence": round(avg_fuzzy_conf, 4),
            "median_fuzzy_confidence": round(med_fuzzy_conf, 4),
            "open_market_beats_ja_rows": om_beats_ja_both,
        },
        "coverage_gain": {
            "additional_rows": fuzzy_rows,
            "row_coverage_pct_points": round((both_rows - exact_rows) / total_rows * 100, 2),
            "relative_row_gain_pct": round((fuzzy_rows / exact_rows * 100) if exact_rows else 0.0, 2),
            "additional_unique_pairs": fuzzy_pairs,
        },
        "sample_fuzzy_matches": sample_fuzzy,
    }

    # ------------------------------------------------------------------
    # 2. Ground Truth Validation: jan-aushadhi-brand-savings-list.csv
    # ------------------------------------------------------------------
    brand_col = clean_mod.find_col(gt_raw, ["Brand Name"], contains="brand")
    salt_col = clean_mod.find_col(gt_raw, ["Active Salt"], contains="salt")
    pack_col = clean_mod.find_col(gt_raw, ["Pack Size"], contains="pack")
    bmrp_col = clean_mod.find_col(gt_raw, ["Brand MRP (₹)", "Brand MRP ()"], contains="brand mrp")
    ja_col = clean_mod.find_col(gt_raw, ["Jan Aushadhi Price (₹)", "Jan Aushadhi Price ()"], contains="jan aushadhi")

    gt = pd.DataFrame({
        "brand_name": gt_raw[brand_col].fillna("").astype(str).str.strip(),
        "active_salt": gt_raw[salt_col].fillna("").astype(str).str.strip(),
        "pack_size": gt_raw[pack_col].fillna("").astype(str).str.strip(),
        "gt_brand_mrp": pd.to_numeric(gt_raw[bmrp_col], errors="coerce"),
        "gt_ja_price": pd.to_numeric(gt_raw[ja_col], errors="coerce"),
    })
    gt["pack_units"] = gt["pack_size"].map(clean_mod.parse_pack_units)
    gt["dosage_form"] = [clean_mod.extract_dosage_form(p, b) for p, b in zip(gt["pack_size"], gt["brand_name"])]
    comp_res = [clean_mod.build_comp_key_from_parts([s]) for s in gt["active_salt"]]
    gt["comp_key"] = [r[0] for r in comp_res]
    gt["gt_ja_ppu"] = gt["gt_ja_price"] / gt["pack_units"]
    gt["gt_brand_ppu"] = gt["gt_brand_mrp"] / gt["pack_units"]

    # Map GT comp_keys against cleaned Jan Aushadhi generic list
    ja_lookup = {}
    ja_by_form = {}
    for row in ja.itertuples(index=False):
        ja_lookup.setdefault((row.comp_key, row.dosage_form), row.ja_price_per_unit)
        ja_by_form.setdefault(row.dosage_form, []).append(row.comp_key)

    gt_exact_hits = 0
    gt_fuzzy_hits = 0
    gt_unmatched = 0
    gt_tp = 0
    gt_fp = 0
    gt_fn = 0
    gt_price_abs_errors = []
    gt_price_pct_errors = []
    ja_keys_all = list(set(ja["comp_key"].tolist()))

    for row in gt.itertuples(index=False):
        key = (row.comp_key, row.dosage_form)
        matched_ppu = None
        matched_ck = None
        if key in ja_lookup:
            gt_exact_hits += 1
            matched_ppu = ja_lookup[key]
            matched_ck = row.comp_key
        else:
            choices = ja_by_form.get(row.dosage_form, []) or ja_keys_all
            res = process.extractOne(row.comp_key, choices, scorer=fuzz.token_sort_ratio, score_cutoff=88)
            if res is not None:
                m_ck = res[0]
                matched_ck = m_ck
                if (m_ck, row.dosage_form) in ja_lookup:
                    matched_ppu = ja_lookup[(m_ck, row.dosage_form)]
                else:
                    sub = ja[ja["comp_key"] == m_ck]
                    if len(sub):
                        matched_ppu = float(sub["ja_price_per_unit"].iloc[0])
                gt_fuzzy_hits += 1
            else:
                gt_unmatched += 1

        if matched_ck is not None:
            # Verify whether the matched JA salt signature truly matches the GT salt
            gt_salts = {p.split(":", 1)[0] for p in str(row.comp_key).split("|") if p}
            m_salts = {p.split(":", 1)[0] for p in str(matched_ck).split("|") if p}
            if matched_ck == row.comp_key or gt_salts == m_salts or fuzz.token_sort_ratio(row.comp_key, matched_ck) >= 92:
                gt_tp += 1
            else:
                gt_fp += 1
            if matched_ppu is not None and pd.notna(row.gt_ja_ppu) and row.gt_ja_ppu > 0:
                abs_err = abs(matched_ppu - row.gt_ja_ppu)
                pct_err = abs_err / row.gt_ja_ppu * 100.0
                gt_price_abs_errors.append(abs_err)
                gt_price_pct_errors.append(pct_err)
        else:
            gt_fn += 1

    gt_total = len(gt)
    gt_matched = gt_exact_hits + gt_fuzzy_hits
    precision = gt_tp / (gt_tp + gt_fp) if (gt_tp + gt_fp) else 0.0
    recall = gt_tp / (gt_tp + gt_fn) if (gt_tp + gt_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # Also check how many GT brands appear in our branded dataset (partial case-insensitive)
    scored_names_lower = set(scored["name"].str.lower().str.strip())
    gt_brand_exact_in_db = sum(1 for b in gt["brand_name"] if b.lower() in scored_names_lower)

    # Check composition-level match rate between GT and branded scored_medicines
    branded_comp_keys = set(scored["comp_key"].unique())
    gt_comp_in_branded = sum(1 for ck in gt["comp_key"] if ck in branded_comp_keys)

    ground_truth_eval = {
        "total_gt_rows": gt_total,
        "salt_match_to_ja_exact": gt_exact_hits,
        "salt_match_to_ja_fuzzy": gt_fuzzy_hits,
        "salt_match_to_ja_total": gt_matched,
        "salt_match_rate_exact_pct": round(gt_exact_hits / gt_total * 100, 2) if gt_total else 0.0,
        "salt_match_rate_total_pct": round(gt_matched / gt_total * 100, 2) if gt_total else 0.0,
        "salt_unmatched": gt_unmatched,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": gt_tp,
        "false_positives": gt_fp,
        "false_negatives": gt_fn,
        "gt_comp_present_in_branded_db": gt_comp_in_branded,
        "gt_comp_present_in_branded_pct": round(gt_comp_in_branded / gt_total * 100, 2) if gt_total else 0.0,
        "gt_exact_brand_name_in_branded_db": gt_brand_exact_in_db,
        "ja_price_per_unit_mae_rs": round(float(np.mean(gt_price_abs_errors)), 3) if gt_price_abs_errors else None,
        "ja_price_per_unit_median_pct_error": round(float(np.median(gt_price_pct_errors)), 2) if gt_price_pct_errors else None,
    }

    summary = {
        "dataset_counts": {
            "cleaned_branded_rows": total_rows,
            "unique_branded_comp_keys": int(scored["comp_key"].nunique()),
            "cleaned_jan_aushadhi_rows": int(len(ja)),
            "unique_jan_aushadhi_comp_keys": int(ja["comp_key"].nunique()),
            "ground_truth_brand_savings_rows": gt_total,
        },
        "ablation_study": ablation,
        "ground_truth_validation": ground_truth_eval,
    }

    out_path = OUTPUT_DIR / "evaluation_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Ablation Study: Exact vs Exact + Fuzzy (>= 88) ---")
    print(f"Exact Only         : {exact_rows:,} rows ({ablation['exact_only']['row_coverage_pct']}%) | {exact_pairs:,} unique pairs")
    print(f"Exact + Fuzzy      : {both_rows:,} rows ({ablation['exact_plus_fuzzy']['row_coverage_pct']}%) | {both_pairs:,} unique pairs")
    print(f"Coverage Gain      : +{fuzzy_rows:,} rows (+{ablation['coverage_gain']['row_coverage_pct_points']} pp, +{ablation['coverage_gain']['relative_row_gain_pct']}% relative)")
    print(f"Fuzzy Confidence   : mean={avg_fuzzy_conf:.4f}, median={med_fuzzy_conf:.4f}")
    print(f"Open Market > JA   : {om_beats_ja_both:,} JA-matched rows where open-market generic is cheaper")

    print("\n--- Ground-Truth Validation (jan-aushadhi-brand-savings-list.csv) ---")
    print(f"GT rows tested                : {gt_total}")
    print(f"Matched to JA (Exact)         : {gt_exact_hits} ({ground_truth_eval['salt_match_rate_exact_pct']}%)")
    print(f"Matched to JA (Exact + Fuzzy) : {gt_matched} ({ground_truth_eval['salt_match_rate_total_pct']}%)")
    print(f"GT comp_keys in branded DB    : {gt_comp_in_branded} ({ground_truth_eval['gt_comp_present_in_branded_pct']}%)")
    print(f"Precision / Recall / F1       : {precision:.4f} / {recall:.4f} / {f1:.4f} (TP={gt_tp}, FP={gt_fp}, FN={gt_fn})")
    print(f"JA price/unit MAE vs GT       : Rs {ground_truth_eval['ja_price_per_unit_mae_rs']}")
    print(f"JA price/unit median % error  : {ground_truth_eval['ja_price_per_unit_median_pct_error']}%")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
