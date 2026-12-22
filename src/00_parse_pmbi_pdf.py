"""
00_parse_pmbi_pdf.py
--------------------
Parse the official PMBI Jan Aushadhi Product & MRP PDF (2,453 items, 195 pages)
using pdfplumber word coordinates into a clean CSV.

Columns in PDF:
    Sr. No. | Drug Code | Generic Name | Unit Size | MRP (in Rs.)

Output:
    - outputs/jan_aushadhi_2026.csv
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_pmbi_pdf() -> Path:
    """Locate the PMBI PDF inside ./data/."""
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF file found in {DATA_DIR}")
    # Prefer Product List.pdf if present
    for p in pdfs:
        if "product" in p.name.lower() or "pmbi" in p.name.lower() or "jan" in p.name.lower():
            return p
    return pdfs[0]


def classify_column(x0: float) -> str:
    """
    Fixed horizontal column boundaries verified from PMBI PDF layout:
      Sr. No.      : x0 < 120
      Drug Code    : 120 <= x0 < 225
      Generic Name : 225 <= x0 < 350
      Unit Size    : 350 <= x0 < 475
      MRP (in Rs.) : x0 >= 475
    """
    if x0 < 120:
        return "sr_no"
    elif x0 < 225:
        return "drug_code"
    elif x0 < 350:
        return "generic_name"
    elif x0 < 475:
        return "unit_size"
    else:
        return "mrp"


def parse_page_words(page) -> List[dict]:
    """Extract structured row dicts from a single PDF page using anchor-based y-assignment."""
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    if not words:
        return []

    # Filter out header words ("Sr. No. Drug Code Generic Name Unit Size MRP (in Rs.)")
    # and footer notes ("*Conditions apply")
    header_y = None
    filtered_words = []
    for w in words:
        txt = w["text"].strip()
        if not txt:
            continue
        if txt in ("*Conditions", "apply") and w["top"] > page.height - 150:
            continue
        if txt == "Sr." and w["x0"] < 120 and w["top"] < 60:
            header_y = w["bottom"]
            continue
        filtered_words.append(w)

    if header_y is not None:
        filtered_words = [w for w in filtered_words if w["top"] > header_y + 2]

    # Anchors are numeric Sr. No. entries in the first column
    anchors = []
    col_buckets: Dict[str, List[dict]] = {
        "drug_code": [],
        "generic_name": [],
        "unit_size": [],
        "mrp": [],
    }

    for w in filtered_words:
        col = classify_column(w["x0"])
        if col == "sr_no":
            if re.fullmatch(r"\d+", w["text"].strip()):
                anchors.append({
                    "sr_no": int(w["text"].strip()),
                    "y_mid": (w["top"] + w["bottom"]) / 2.0,
                    "drug_code": [],
                    "generic_name": [],
                    "unit_size": [],
                    "mrp": [],
                })
        else:
            col_buckets[col].append(w)

    if not anchors:
        return []

    anchors.sort(key=lambda a: a["y_mid"])
    anchor_ys = np.array([a["y_mid"] for a in anchors])

    # Assign every word in the other 4 columns to its nearest row anchor vertically
    for col, wlist in col_buckets.items():
        for w in wlist:
            y_mid = (w["top"] + w["bottom"]) / 2.0
            idx = int(np.argmin(np.abs(anchor_ys - y_mid)))
            anchors[idx][col].append(w)

    rows = []
    for a in anchors:
        def join_words(wl: List[dict]) -> str:
            # Sort top-to-bottom (bucketed to 3pt lines), then left-to-right
            wl_sorted = sorted(wl, key=lambda x: (round(x["top"] / 3.0), x["x0"]))
            txt = " ".join(x["text"] for x in wl_sorted)
            # Clean broken line-wrap artifacts / whitespace
            txt = re.sub(r"\s+", " ", txt).strip()
            return txt

        sr_no = a["sr_no"]
        drug_code = join_words(a["drug_code"])
        generic_name = join_words(a["generic_name"])
        unit_size = join_words(a["unit_size"])
        mrp_raw = join_words(a["mrp"]).replace(",", "").replace("₹", "").strip()

        m_mrp = re.search(r"(\d+(?:\.\d+)?)", mrp_raw)
        mrp = float(m_mrp.group(1)) if m_mrp else np.nan

        rows.append({
            "sr_no": sr_no,
            "drug_code": drug_code,
            "generic_name": generic_name,
            "unit_size": unit_size,
            "mrp": mrp,
        })

    return rows


def main() -> None:
    pdf_path = find_pmbi_pdf()
    print("=" * 70)
    print(f"STEP 0: Parsing Official PMBI PDF -> {pdf_path.name}")
    print("=" * 70)

    all_rows: List[dict] = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"Total pages: {total_pages}")
        for i, page in enumerate(pdf.pages):
            page_rows = parse_page_words(page)
            all_rows.extend(page_rows)
            if (i + 1) % 50 == 0 or (i + 1) == total_pages:
                print(f"  Processed {i+1}/{total_pages} pages (extracted {len(all_rows):,} rows so far)")

    df = pd.DataFrame(all_rows)
    df = df.sort_values("sr_no").drop_duplicates(subset=["sr_no"], keep="first").reset_index(drop=True)

    # Check sequence continuity
    expected_max = int(df["sr_no"].max()) if len(df) else 0
    missing_sr = sorted(set(range(1, expected_max + 1)) - set(df["sr_no"].tolist()))

    # Flag zero / missing MRPs (keep raw in CSV with note, cleaning step filters mrp <= 0)
    missing_mrp = int(df["mrp"].isna().sum())
    zero_mrp = int((df["mrp"] == 0).sum())
    pos_mrp = int((df["mrp"] > 0).sum())

    # Heuristic category tag for non-drug / surgical / nutraceutical rows
    def tag_item_type(code_str: str) -> str:
        c_num = pd.to_numeric(code_str, errors="coerce")
        if pd.notna(c_num) and c_num >= 5000:
            return "surgical/consumable"
        return "medicine/nutraceutical"

    df["item_type"] = df["drug_code"].map(tag_item_type)

    out_path = OUTPUT_DIR / "jan_aushadhi_2026.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")

    print("\n--- Extraction Summary ---")
    print(f"Total rows extracted     : {len(df):,} (max Sr. No. = {expected_max})")
    print(f"Missing Sr. No. gaps     : {len(missing_sr)}" + (f" -> {missing_sr[:15]}" if missing_sr else ""))
    print(f"Positive MRP (> 0)       : {pos_mrp:,}")
    print(f"Zero MRP (= 0)           : {zero_mrp:,}")
    print(f"Missing/NaN MRP          : {missing_mrp:,}")
    print(f"Medicine/nutraceutical   : {int((df['item_type']=='medicine/nutraceutical').sum()):,}")
    print(f"Surgical/consumable      : {int((df['item_type']=='surgical/consumable').sum()):,}")
    print("\nSample extracted rows:")
    print(df.head(8).to_string(index=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
