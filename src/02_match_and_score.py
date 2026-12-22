"""
02_match_and_score.py
---------------------
Two-stage hybrid matcher (Exact comp_key + dosage_form -> rapidfuzz fallback)
and 3-way price benchmark (Brand vs Cheapest Open-Market Equivalent vs Jan Aushadhi MRP).

Outputs:
    - outputs/scored_medicines.csv
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
FUZZY_THRESHOLD = 88  # Minimum token_sort_ratio score (0-100)


def extract_strength_signature(comp_key: str) -> Tuple[str, ...]:
    """Extract sorted strength tokens from a comp_key so fuzzy matching won't equate 250mg with 500mg."""
    strengths = []
    for part in str(comp_key).split("|"):
        if ":" in part:
            _, st = part.split(":", 1)
            strengths.append(st.strip())
    return tuple(sorted(strengths))


def build_ja_lookup(ja_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse Jan Aushadhi to one canonical cheapest record per (comp_key, dosage_form).
    """
    ja_sorted = ja_df.sort_values("ja_price_per_unit", ascending=True)
    ja_uniq = ja_sorted.drop_duplicates(subset=["comp_key", "dosage_form"], keep="first").copy()
    return ja_uniq


def run_two_stage_matcher(
    branded_df: pd.DataFrame,
    ja_uniq: pd.DataFrame,
    fuzzy_threshold: int = FUZZY_THRESHOLD,
) -> pd.DataFrame:
    """
    Match unique (comp_key, dosage_form) keys from branded_df to Jan Aushadhi.
    Operating on unique pairs is orders of magnitude faster and gives identical results.
    """
    unique_pairs = branded_df[["comp_key", "dosage_form"]].drop_duplicates().copy()

    # Stage 1: Exact match on (comp_key, dosage_form)
    exact_merged = unique_pairs.merge(
        ja_uniq[[
            "comp_key", "dosage_form", "drug_code", "generic_name",
            "ja_mrp", "pack_units", "ja_price_per_unit", "category"
        ]].rename(columns={
            "comp_key": "ja_comp_key",
            "pack_units": "ja_pack_units",
            "category": "ja_category",
        }),
        left_on=["comp_key", "dosage_form"],
        right_on=["ja_comp_key", "dosage_form"],
        how="left",
    )

    is_exact = exact_merged["drug_code"].notna()
    exact_merged["match_type"] = np.where(is_exact, "exact", "unmatched")
    exact_merged["match_confidence"] = np.where(is_exact, 1.0, 0.0)

    exact_count = int(is_exact.sum())
    print(f"[Matcher] Stage 1 (Exact): {exact_count:,} / {len(unique_pairs):,} unique (comp_key, dosage_form) pairs matched")

    # Stage 2: Fuzzy match on comp_key within the same dosage_form using rapidfuzz token_sort_ratio
    ja_by_form: Dict[str, List[str]] = {}
    ja_record_map: Dict[Tuple[str, str], dict] = {}
    for row in ja_uniq.itertuples(index=False):
        ja_by_form.setdefault(row.dosage_form, []).append(row.comp_key)
        ja_record_map[(row.comp_key, row.dosage_form)] = {
            "ja_comp_key": row.comp_key,
            "drug_code": row.drug_code,
            "generic_name": row.generic_name,
            "ja_mrp": row.ja_mrp,
            "ja_pack_units": row.pack_units,
            "ja_price_per_unit": row.ja_price_per_unit,
            "ja_category": row.category,
        }

    fuzzy_hits = 0
    unmatched_idx = exact_merged.index[~is_exact].tolist()

    for idx in unmatched_idx:
        ck = exact_merged.at[idx, "comp_key"]
        dfm = exact_merged.at[idx, "dosage_form"]
        choices = ja_by_form.get(dfm)
        if not choices:
            continue

        candidates = process.extract(
            ck,
            choices,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=fuzzy_threshold,
            limit=5,
        )
        if not candidates:
            continue

        ck_sig = extract_strength_signature(ck)
        chosen = None
        for matched_ck, score, _ in candidates:
            # Clinical safety guard: require identical sorted strength signature
            # so fuzzy matching catches spelling/order variants without equating 250mg vs 500mg
            if ck_sig and extract_strength_signature(matched_ck) != ck_sig:
                continue
            chosen = (matched_ck, score)
            break

        if chosen is not None:
            matched_ck, score = chosen
            rec = ja_record_map[(matched_ck, dfm)]
            for k, v in rec.items():
                exact_merged.at[idx, k] = v
            exact_merged.at[idx, "match_type"] = "fuzzy"
            exact_merged.at[idx, "match_confidence"] = round(float(score) / 100.0, 4)
            fuzzy_hits += 1

    print(
        f"[Matcher] Stage 2 (Fuzzy >= {fuzzy_threshold}): +{fuzzy_hits:,} unique pairs matched "
        f"(total matched pairs: {exact_count + fuzzy_hits:,})"
    )

    return exact_merged


def assign_therapeutic_category(df: pd.DataFrame) -> pd.Series:
    """
    Use Jan Aushadhi category when matched; otherwise assign via keyword rules
    on active_salts_clean and name.
    """
    cat = df["ja_category"].copy()
    missing = cat.isna() | (cat == "")

    text = (df["active_salts_clean"].fillna("") + " " + df["name"].fillna("")).str.lower()

    rules = [
        (r"metformin|glimepiride|gliclazide|sitagliptin|vildagliptin|dapagliflozin|empagliflozin|teneligliptin|insulin|pioglitazone|voglibose", "Diabetes Care"),
        (r"telmisartan|amlodipine|losartan|ramipril|atenolol|metoprolol|bisoprolol|cilnidipine|olmesartan|valsartan|propranolol|nebivolol|furosemide|torsemide|spironolactone|clopidogrel|aspirin", "Blood Pressure & Heart"),
        (r"atorvastatin|rosuvastatin|simvastatin|fenofibrate|ezetimibe", "Cholesterol & Heart"),
        (r"amoxicillin|azithromycin|cefixime|cefuroxime|cefpodoxime|ciprofloxacin|ofloxacin|levofloxacin|moxifloxacin|doxycycline|clindamycin|metronidazole|clarithromycin|ceftriaxone|meropenem|piperacillin|clavulanic", "Antibiotics"),
        (r"pantoprazole|rabeprazole|omeprazole|esomeprazole|lansoprazole|domperidone|ondansetron|famotidine|ranitidine|sucralfate|lactulose|levosulpiride|itopride", "Gastrointestinal & Acidity"),
        (r"paracetamol|ibuprofen|diclofenac|aceclofenac|nimesulide|tramadol|naproxen|etoricoxib|serratiopeptidase|mefenamic|ketorolac", "Pain Relief & Fever"),
        (r"montelukast|levocetirizine|cetirizine|fexofenadine|loratadine|bilastine|salbutamol|levosalbutamol|budesonide|fluticasone|ambroxol|bromhexine|dextromethorphan|chlorpheniramine|phenylephrine|theophylline|acebrophylline|hydroxyzine", "Allergy & Respiratory"),
        (r"levothyroxine|thyroxine|carbimazole", "Thyroid Care"),
        (r"vitamin|cholecalciferol|methylcobalamin|folic acid|calcium|ferrous|zinc|biotin|niacinamide|riboflavin|thiamine|pyridoxine|multivitamin", "Vitamins & Minerals"),
        (r"pregabalin|gabapentin|amitriptyline|escitalopram|sertraline|fluoxetine|clonazepam|alprazolam|levetiracetam|valproate|phenytoin|carbamazepine|donepezil|memantine|betahistine|flunarizine", "Neurology & Nerve Care"),
        (r"clotrimazole|ketoconazole|itraconazole|terbinafine|mupirocin|betamethasone|clobetasol|mometasone|hydrocortisone|adapalene|tretinoin|permethrin|fusidic|luliconazole", "Skin Care"),
        (r"tamsulosin|silodosin|finasteride|dutasteride|sildenafil|tadalafil|nitrofurantoin|alfuzosin", "Urology & Prostate"),
        (r"timolol|latanoprost|carboxymethylcellulose|brimonidine|dorzolamide|tobramycin", "Eye & Ear Care"),
    ]

    result = cat.astype("object").fillna("").astype(str)
    for pattern, label in rules:
        mask = missing & text.str.contains(pattern, regex=True, na=False)
        result = result.where(~mask, label)
        missing = missing & ~mask

    result = result.where(result != "", "Other / General")
    return result


def main() -> None:
    print("=" * 70)
    print("STEP 2: Two-Stage Hybrid Matching & 3-Way Price Benchmarking")
    print("=" * 70)

    branded = pd.read_csv(OUTPUT_DIR / "cleaned_branded.csv", low_memory=False)
    ja = pd.read_csv(OUTPUT_DIR / "cleaned_jan_aushadhi.csv", low_memory=False)

    print(f"Loaded {len(branded):,} branded rows and {len(ja):,} Jan Aushadhi rows.")

    # Build deduplicated JA lookup table
    ja_uniq = build_ja_lookup(ja)

    # Run two-stage matcher on unique (comp_key, dosage_form) pairs
    match_map = run_two_stage_matcher(branded, ja_uniq, fuzzy_threshold=FUZZY_THRESHOLD)

    # Merge match results back to all branded rows
    scored = branded.merge(match_map, on=["comp_key", "dosage_form"], how="left")

    # Group by (comp_key, dosage_form) for open-market benchmarks
    grp_stats = (
        scored.groupby(["comp_key", "dosage_form"], as_index=False)
        .agg(
            cheapest_market_price_per_unit=("price_per_unit", "min"),
            highest_market_price_per_unit=("price_per_unit", "max"),
            median_market_price_per_unit=("price_per_unit", "median"),
            competing_brand_count=("id", "count"),
        )
    )
    grp_stats["pct_cost_variation"] = (
        (grp_stats["highest_market_price_per_unit"] - grp_stats["cheapest_market_price_per_unit"])
        / grp_stats["cheapest_market_price_per_unit"]
        * 100.0
    ).round(2)

    # Identify the cheapest open-market brand name per (comp_key, dosage_form)
    idx_cheapest = scored.groupby(["comp_key", "dosage_form"])["price_per_unit"].idxmin()
    cheapest_brands = scored.loc[idx_cheapest, ["comp_key", "dosage_form", "name", "manufacturer_name", "price", "pack_units"]].rename(
        columns={
            "name": "cheapest_market_brand",
            "manufacturer_name": "cheapest_market_manufacturer",
            "price": "cheapest_market_pack_price",
            "pack_units": "cheapest_market_pack_units",
        }
    )

    scored = scored.merge(grp_stats, on=["comp_key", "dosage_form"], how="left")
    scored = scored.merge(cheapest_brands, on=["comp_key", "dosage_form"], how="left")

    # 3-way benchmark: Brand vs Cheapest Open-Market Equivalent vs Jan Aushadhi MRP
    has_ja = scored["ja_price_per_unit"].notna() & (scored["ja_price_per_unit"] > 0)
    scored["lowest_equiv_price_per_unit"] = np.where(
        has_ja,
        np.minimum(scored["cheapest_market_price_per_unit"], scored["ja_price_per_unit"]),
        scored["cheapest_market_price_per_unit"],
    )

    scored["cheapest_source"] = np.where(
        has_ja & (scored["ja_price_per_unit"] <= scored["cheapest_market_price_per_unit"]),
        "Jan Aushadhi",
        "Open Market Generic",
    )

    scored["price_premium_ratio"] = scored["price_per_unit"] / scored["lowest_equiv_price_per_unit"]
    scored["abs_saving_per_unit"] = scored["price_per_unit"] - scored["lowest_equiv_price_per_unit"]
    scored["abs_saving_per_pack"] = scored["abs_saving_per_unit"] * scored["pack_units"]
    scored["ja_beats_market"] = np.where(
        has_ja,
        scored["ja_price_per_unit"] <= scored["cheapest_market_price_per_unit"],
        np.nan,
    )

    # Assign therapeutic category
    scored["therapeutic_category"] = assign_therapeutic_category(scored)

    # Rename brand price_per_unit clearly while preserving alias
    scored["brand_price_per_unit"] = scored["price_per_unit"]

    out_path = OUTPUT_DIR / "scored_medicines.csv"
    scored.to_csv(out_path, index=False, encoding="utf-8")

    # Print coverage & summary stats
    total = len(scored)
    exact_rows = int((scored["match_type"] == "exact").sum())
    fuzzy_rows = int((scored["match_type"] == "fuzzy").sum())
    ja_matched_rows = exact_rows + fuzzy_rows
    om_beats_ja = int(((scored["match_type"].isin(["exact", "fuzzy"])) & (scored["cheapest_source"] == "Open Market Generic")).sum())

    print("\n--- Matching Coverage Summary (Row Level) ---")
    print(f"Total branded rows scored   : {total:,}")
    print(f"Exact Jan Aushadhi matches  : {exact_rows:,} ({exact_rows/total*100:.2f}%)")
    print(f"Fuzzy Jan Aushadhi matches  : {fuzzy_rows:,} ({fuzzy_rows/total*100:.2f}%)")
    print(f"Total JA-matched rows       : {ja_matched_rows:,} ({ja_matched_rows/total*100:.2f}%)")
    if ja_matched_rows > 0:
        print(f"Open Market beats JA cases  : {om_beats_ja:,} ({om_beats_ja/ja_matched_rows*100:.2f}% of JA-matched)")

    print("\n--- Price Premium Ratio Summary ---")
    print(scored["price_premium_ratio"].describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]).to_string())

    print("\n--- Top 10 Matched Compositions by Brand Count ---")
    top_matched = (
        scored[scored["match_type"].isin(["exact", "fuzzy"])]
        .groupby(["comp_key", "dosage_form", "match_type"], as_index=False)
        .agg(
            brands=("id", "count"),
            median_ratio=("price_premium_ratio", "median"),
            ja_ppu=("ja_price_per_unit", "first"),
            cheapest_mkt_ppu=("cheapest_market_price_per_unit", "first"),
        )
        .sort_values("brands", ascending=False)
        .head(10)
    )
    print(top_matched.to_string(index=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
