"""
01_clean_and_parse.py
---------------------
Clean and normalize:
  1. 2025 Kaggle Indian branded medicines dataset (~348K rows)
     (`data/India Medicines and Drug Info Dataset.csv`), falling back to
     `data/indian_medicine_data.csv` if absent.
  2. Official PMBI Jan Aushadhi 2026 product list (`outputs/jan_aushadhi_2026.csv`,
     parsed from `data/Product List.pdf` by `src/00_parse_pmbi_pdf.py`).

Outputs:
    - outputs/cleaned_branded.csv
    - outputs/cleaned_jan_aushadhi.csv
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers: CSV loading & column matching
# ---------------------------------------------------------------------------
def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read a CSV trying common encodings for Indian currency symbols."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path} with standard encodings.")


def find_col(df: pd.DataFrame, candidates: list[str], contains: Optional[str] = None) -> str:
    """Dynamically locate a column name, tolerating currency/encoding quirks."""
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    if contains:
        pat = contains.lower()
        for c in df.columns:
            if pat in c.lower():
                return c
    raise KeyError(f"Could not find column matching {candidates} / contains={contains!r} in {list(df.columns)}")


# ---------------------------------------------------------------------------
# Pack size & dosage form parsing
# ---------------------------------------------------------------------------
DOSAGE_PATTERNS: list[Tuple[str, str]] = [
    (r"\b(inhaler|rotacaps?|respules?|mdi|metred\s*doses?|puffs?|nebuli[sz]er|inhalation)\b", "inhaler"),
    (r"\b(eye|ear|nasal|ophthalmic|otic)\s*drops?\b|\bdrops?\b", "drops"),
    (r"\b(injection|inj|vial|ampoule|amp\.?|infusion|iv|im|syringe|pen|cartridge|wfi)\b", "injection"),
    (r"\b(dry\s*syrup|syrup|elixir|linctus|tonic)\b", "syrup"),
    (r"\b(oral\s*suspension|suspension|emulsion)\b", "suspension"),
    (r"\b(oral\s*solution|solution|gargle|mouthwash|mouth\s*paint|lotion|wash|shampoo|spray)\b", "liquid/solution"),
    (r"\b(cream|gel|ointment|paste|balm|rub|emulgel|foam)\b", "cream/gel"),
    (r"\b(capsules?|caps?|softgel)\b", "capsule"),
    (r"\b(tablets?|tabelts?|tabs?|lozenge|chewable|dispersible|strips?)\b", "tablet"),
    (r"\b(powder|sachets?|granules?)\b", "powder/sachet"),
    (r"\b(patch|suppositor(?:y|ies)|pessar(?:y|ies)|soap|kit|combipack)\b", "other"),
]


def extract_dosage_form(pack_text: str, fallback_text: str = "") -> str:
    """Extract normalized dosage form from pack label, with optional name fallback."""
    # For PMBI PDF, Generic Name is far more specific than "10's" or "60 ml"
    for text in (str(fallback_text), str(pack_text)):
        t = text.lower()
        for pattern, label in DOSAGE_PATTERNS:
            if re.search(pattern, t):
                return label
    return "other"


def extract_dosage_form_branded(pack_text: str, fallback_text: str = "") -> str:
    """For branded 1mg rows, pack_size_label is usually most specific."""
    for text in (str(pack_text), str(fallback_text)):
        t = text.lower()
        for pattern, label in DOSAGE_PATTERNS:
            if re.search(pattern, t):
                return label
    return "other"


def parse_pack_units(pack_text: str) -> float:
    """
    Extract numeric pack_units from strings like:
        'strip of 10 tablets'       -> 10.0
        'bottle of 100 ml Syrup'    -> 100.0
        'vial of 2 ml Injection'    -> 2.0
        "10's"                      -> 10.0
        "100's in Bottle"           -> 100.0
        '15 g'                      -> 15.0
        '200 MDI'                   -> 200.0
        'Vial & Wfi'                -> 1.0
        '1 Inhaler (120 MDI Puffs)' -> 120.0
    """
    if pd.isna(pack_text):
        return np.nan
    s = str(pack_text).lower().strip()
    if not s:
        return np.nan

    # Inhaler doses/puffs
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:mdi\s*)?(?:puffs?|metred\s*doses?|doses?|actuations?|md)\b", s)
    if m:
        val = float(m.group(1))
        if val > 0:
            return val

    # PMBI shorthand like "10's", "14's", "100's in Bottle", "1’s Sachet"
    m = re.search(r"(\d+(?:\.\d+)?)\s*['’]s\b", s)
    if m:
        val = float(m.group(1))
        if val > 0:
            return val

    # Branded format: "strip of 10 tablets", "bottle of 100 ml Syrup"
    m = re.search(r"\bof\s+(\d+(?:\.\d+)?)\b", s)
    if m:
        val = float(m.group(1))
        if val > 0:
            return val

    # Generic leading/embedded number: "10 Tablets", "100ml Bottle", "15 g"
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if m:
        val = float(m.group(1))
        if val > 0:
            return val

    # Single-unit vials/kits with no explicit digit
    if re.search(r"\b(vial|ampoule|bottle|tube|kit|sachet|strip|pack|syringe)\b", s):
        return 1.0

    return np.nan


# ---------------------------------------------------------------------------
# Active salt & strength standardization
# ---------------------------------------------------------------------------
SALT_SPELLING_MAP: dict[str, str] = {
    "amoxycillin": "amoxicillin",
    "amoxicilin": "amoxicillin",
    "paracetmol": "paracetamol",
    "acetaminophen": "paracetamol",
    "paracetamol/acetaminophen": "paracetamol",
    "frusemide": "furosemide",
    "lignocaine": "lidocaine",
    "thyroxine": "levothyroxine",
    "thyroxin": "levothyroxine",
    "levo-thyroxine": "levothyroxine",
    "cholecalciferol": "cholecalciferol",
    "colecalciferol": "cholecalciferol",
    "vitamin d3": "cholecalciferol",
    "vitamin d-3": "cholecalciferol",
    "vit d3": "cholecalciferol",
    "d3": "cholecalciferol",
    "mecobalamin": "methylcobalamin",
    "methylcobalamine": "methylcobalamin",
    "pantaprazole": "pantoprazole",
    "omeprezole": "omeprazole",
    "rabeprezole": "rabeprazole",
    "esomeprezole": "esomeprazole",
    "azithromycine": "azithromycin",
    "cefixim": "cefixime",
    "atorvastatine": "atorvastatin",
    "rosuvastatine": "rosuvastatin",
    "sulbactum": "sulbactam",
    "tazobactum": "tazobactam",
    "clauvanic acid": "clavulanic acid",
    "clavulanate": "clavulanic acid",
    "valporate": "valproate",
    "betamethazone": "betamethasone",
    "beclomethasone": "beclometasone",
    "telmisartin": "telmisartan",
    "levocetrizine": "levocetirizine",
    "cetrizine": "cetirizine",
    "fexofenadin": "fexofenadine",
    "albuterol": "salbutamol",
    "phenylepherine": "phenylephrine",
    "diclofenec": "diclofenac",
    "ibuprofene": "ibuprofen",
    "metformine": "metformin",
    "glimepride": "glimepiride",
    "glimeperide": "glimepiride",
    "glimipride": "glimepiride",
    "amlodepine": "amlodipine",
    "amlodipin": "amlodipine",
    "cilnidipin": "cilnidipine",
    "asprin": "aspirin",
    "acetylsalicylic acid": "aspirin",
    "moxifloxacine": "moxifloxacin",
    "ofloxacine": "ofloxacin",
    "ofloxaxin": "ofloxacin",
    "ciprofloxacine": "ciprofloxacin",
    "levofloxacine": "levofloxacin",
    "azelastin": "azelastine",
    "nimesulid": "nimesulide",
    "torasemide": "torsemide",
    "ciclosporin": "cyclosporin",
    "cyclosporine": "cyclosporin",
    "mesalazine": "mesalamine",
    "paroxetin": "paroxetine",
    "duloxetin": "duloxetine",
    "nortryptyline": "nortriptyline",
    "benedipine": "benidipine",
    "chlorthalidon": "chlorthalidone",
    "flupentixole": "flupentixol",
    "vildaglipitin": "vildagliptin",
    "ciclovir": "aciclovir",
    "acyclovir": "aciclovir",
    "vitamin c": "ascorbic acid",
    "vitamin b12": "methylcobalamin",
    "vitamin b6": "pyridoxine",
    "vitamin-c": "ascorbic acid",
    "iron": "ferrous",
    "etophyllin": "etofylline",
    "etophylline": "etofylline",
    "oxetacaine": "oxetacaine",
    "dithylamine": "diclofenac",
    "diethylamine": "diclofenac",
    "diclofenac diethylamine": "diclofenac",
}

PROTECTED_SALT_WORDS = {
    "calcium carbonate",
    "sodium bicarbonate",
    "sodium chloride",
    "potassium citrate",
    "magnesium hydroxide",
    "aluminium hydroxide",
    "aluminum hydroxide",
    "ferrous ascorbate",
    "ferrous sulphate",
    "ferrous sulfate",
    "folic acid",
    "salicylic acid",
    "ascorbic acid",
    "clavulanic acid",
    "mefenamic acid",
    "tranexamic acid",
    "ursodeoxycholic acid",
    "fusidic acid",
    "nicotinic acid",
    "azelaic acid",
    "valproic acid",
    "lactic acid",
    "alpha lipoic acid",
}

MODIFIER_WORDS = {
    "ip", "bp", "usp", "ep", "jp", "nf", "i.p", "b.p",
    "hydrochloride", "dihydrochloride", "hydrchloride", "hcl",
    "sodium", "potassium", "disodium", "monosodium",
    "besylate", "besilate", "maleate", "tartrate", "tartarate", "succinate",
    "fumarate", "mesylate", "mesilate", "citrate", "phosphate",
    "sulphate", "sulfate", "nitrate", "acetate", "lactate",
    "gluconate", "trihydrate", "dihydrate", "monohydrate", "anhydrous",
    "hemihydrate", "hydrobromide", "hbr", "tosylate", "xinafoate",
    "propionate", "valerate", "butyrate", "furoate", "dipropionate",
    "acetonide", "tromethamine", "trometamol", "camsylate", "oxalate", "oxelate",
    "stearate", "palmitate", "pamoate", "estolate", "axetil", "proxetil",
    "medoxomil", "cilexetil", "marboxil", "esylate", "napsylate", "erbumine",
    "etabonate", "ethanolate", "diethylamine", "dithylamine",
    "sr", "er", "xr", "cr", "mr", "pr", "dr", "tr", "xl", "la", "odt", "dt", "md", "ir",
    "extended", "sustained", "controlled", "modified", "delayed", "prolonged", "release",
    "relase", "gastro", "resistant", "enteric", "coated", "film", "orally", "disintegrating",
    "mouth", "dissolving", "dispersible", "chewable", "effervescent", "micronized", "micronised",
    "soft", "gelatin", "hard", "plain", "paediatric", "pediatric", "sugar", "free",
    "oral", "topical", "aqueous", "sterile", "ophthalmic", "opthalmic", "nasal", "eye", "ear",
    "vaginal", "dental", "skin", "dusting", "foaming", "respirator", "powder", "for",
    "inhalation", "injection", "intravenous", "infusion", "solution", "suspension",
    "syrup", "elixir", "drops", "drop", "cream", "gel", "ointment", "lotion", "shampoo",
    "spray", "gargle", "mouthwash", "tablet", "tablets", "tabelts", "tab", "capsule",
    "capsules", "cap", "caps", "rotacap", "rotacaps", "respule", "respules", "inhaler",
    "sachet", "granules", "elemental", "equivalent", "eq", "to", "w/v", "w/w", "v/v",
    "per", "each", "contains", "and", "with", "in", "as", "preservative", "base",
    "flavour", "flavoured", "mono", "carton", "pack", "bottle", "vial", "tube", "ampoule",
}

STRENGTH_TOKEN_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:mg|mcg|ug|µg|g|gm|gms|ml|iu|%|units?|meq|mmol)"
    r"(?:\s*/\s*\d*(?:\.\d+)?\s*(?:mg|mcg|ug|µg|g|gm|gms|ml|iu|%|actuation|puff|dose))?)",
    re.IGNORECASE,
)


def normalize_unit_spacing(strength: str) -> str:
    """Normalize strength strings like '500 mg' -> '500mg', '1.16% w/w' -> '1.16%'."""
    if not strength:
        return ""
    s = str(strength).lower().strip()
    s = re.sub(r"\b(sr|er|xr|cr|mr|pr|dr|tr|xl|la|dt|md|odt|ir)\b", "", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(mg|mcg|ug|µg|g|gm|gms|ml|iu|%|units?|meq|mmol)\b", r"\1\2", s)
    s = re.sub(r"(\d+(?:\.\d+)?)gms?\b", r"\1g", s)
    s = re.sub(r"(\d+(?:\.\d+)?)(?:ug|µg)\b", r"\1mcg", s)
    s = re.sub(r"(\d+(?:\.\d+)?)units?\b", r"\1iu", s)
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"(\d+(?:\.\d+)?%)\s*(?:w/w|w/v|v/v)\b", r"\1", s)
    s = re.sub(r"\s*per\s*(\d*(?:\.\d+)?)(ml|mg|g)\b", r"/\1\2", s)
    s = re.sub(r"[(),;]+", " ", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(\d+)\.0+([a-z%]+)", r"\1\2", s)
    return s.strip()


def normalize_salt_name(salt: str) -> str:
    """Standardize salt name spelling and strip pharmacopoeia/salt/formulation modifiers."""
    if not salt:
        return ""
    s = str(salt).lower().strip()
    # Strip w/w, w/v, v/v, and hyphenated release/coating phrases before punctuation cleanup
    s = re.sub(r"\b(?:w/w|w/v|v/v)\b", " ", s)
    s = re.sub(r"\b(gastro|prolonged|sustained|extended|controlled|modified|delayed)[\s\-]*rel(?:ease|ase)\b", " ", s)
    s = re.sub(r"\bgastro[\s\-]*resistan(?:t|ce)\b", " ", s)
    s = re.sub(r"\benteric[\s\-]*coated\b", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    if s in SALT_SPELLING_MAP:
        s = SALT_SPELLING_MAP[s]

    if s in PROTECTED_SALT_WORDS:
        return SALT_SPELLING_MAP.get(s, s)

    tokens = s.split()
    cleaned_tokens = [t for t in tokens if t not in MODIFIER_WORDS and not t.isdigit()]
    if not cleaned_tokens:
        cleaned_tokens = [t for t in tokens if not t.isdigit()]
    res = " ".join(cleaned_tokens).strip()

    if res in SALT_SPELLING_MAP:
        res = SALT_SPELLING_MAP[res]
    else:
        res = " ".join(SALT_SPELLING_MAP.get(tok, tok) for tok in res.split())

    res = re.sub(r"\bclavulanate\b", "clavulanic acid", res)
    res = re.sub(r"\s+", " ", res).strip()
    if res in ("vit", "vitamin d"):
        res = "cholecalciferol"
    return res


def parse_ingredient_pair(raw: str) -> Optional[Tuple[str, str]]:
    """Parse a single ingredient string like 'Amoxycillin (500mg)' or 'Aceclofenac Tablets IP 100 mg'."""
    if not raw or not str(raw).strip():
        return None
    text = str(raw).strip()

    # Format 1: Branded style "Name (Strength)"
    m_paren = re.search(r"^(.*?)\(([^)]+)\)", text)
    if m_paren:
        raw_salt = m_paren.group(1).strip()
        raw_strength = m_paren.group(2).strip()
        # Only treat parenthetical as strength if it actually contains a digit
        if re.search(r"\d", raw_strength):
            salt = normalize_salt_name(raw_salt)
            strength = normalize_unit_spacing(raw_strength)
            if salt:
                return (salt, strength)

    # Format 2: PMBI style "Metformin Hydrochloride Tablets IP 500 mg" or "Diclofenac Gel IP 1.16%w/w"
    m_str = STRENGTH_TOKEN_RE.search(text)
    if m_str:
        raw_strength = m_str.group(1)
        raw_salt = (text[: m_str.start()] + " " + text[m_str.end() :]).strip()
        salt = normalize_salt_name(raw_salt)
        strength = normalize_unit_spacing(raw_strength)
        if salt:
            return (salt, strength)

    salt = normalize_salt_name(text)
    if salt:
        return (salt, "")
    return None


def split_pmbi_generic_name(name: str) -> list[str]:
    """
    Split official PMBI Generic Name into ingredient chunks.
    Handles formats like:
      - 'Aceclofenac 100mg and Paracetamol 325mg Tablets'
      - 'Chlorzoxazone 500mg, Diclofenac 50mg and Paracetamol 325mg Tablets'
      - 'Amlodipine + Enalapril Tablet (5/5 Mg)'
      - 'Atorvastatin (10mg) + Aspirin (75mg) + Ramipril (5mg) Capsule'
      - 'Diclofenac Gel IP 1.16%w/w (Diclofenac Diethylamine)'
    """
    if not name or not str(name).strip():
        return []
    s = str(name).strip()
    # Clean "per 5ml" -> "/5ml" only if attached to strength context? Better keep space-free for split.
    s = re.sub(r"\bGastro-\s*resistant\b", "Gastro-resistant", s, flags=re.I)
    s = re.sub(r"\bProlonged-\s*release\b", "Prolonged-release", s, flags=re.I)

    # Special pattern: "Amlodipine + Enalapril Tablet (5/5 Mg)"
    m_slash = re.search(r"^(.*?)\(\s*(\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)+)\s*(mg|mcg|g|iu|%)\s*\)\s*$", s, re.I)
    if m_slash:
        names_part = re.sub(r"\b(tablets?|capsules?|cream|gel|ointment|drops?|syrup|suspension)\b", "", m_slash.group(1), flags=re.I)
        salt_tokens = [t.strip() for t in re.split(r"\+|&|\band\b|,", names_part, flags=re.I) if t.strip()]
        nums = [n.strip() for n in m_slash.group(2).split("/") if n.strip()]
        unit = m_slash.group(3).lower()
        if len(salt_tokens) == len(nums):
            return [f"{salt_tokens[i]} ({nums[i]}{unit})" for i in range(len(nums))]

    # Clean known parenthetical aliases that don't contain digits, e.g., "(Diclofenac Diethylamine)"
    s = re.sub(r"\([A-Za-z\s\-]+\)", " ", s)
    # Remove trailing "IP", "BP", "USP" noise
    s = re.sub(r"\s+", " ", s).strip()

    # Split on '+', '&', ',', ' and '
    chunks = [c.strip() for c in re.split(r"\s*(?:\+|&|,|\band\b)\s*", s, flags=re.I) if c.strip()]
    return chunks


def build_comp_key_from_parts(parts: list[str], fallback_strength_str: str = "") -> Tuple[str, str, int]:
    """Build canonical sorted comp_key from ingredient strings."""
    expanded: list[str] = []
    for p in parts:
        if pd.isna(p) or not str(p).strip():
            continue
        for chunk in str(p).split("+"):
            chunk = chunk.strip()
            if chunk:
                expanded.append(chunk)

    pairs: list[Tuple[str, str]] = []
    for chunk in expanded:
        parsed = parse_ingredient_pair(chunk)
        if parsed and parsed[0]:
            pairs.append(parsed)

    if fallback_strength_str and pd.notna(fallback_strength_str) and pairs:
        s_chunks = [normalize_unit_spacing(x) for x in str(fallback_strength_str).split("+") if x.strip()]
        if len(s_chunks) == len(pairs):
            pairs = [(salt, st if st else s_chunks[i]) for i, (salt, st) in enumerate(pairs)]
        elif len(pairs) == 1 and not pairs[0][1] and s_chunks:
            pairs = [(pairs[0][0], s_chunks[0])]

    if not pairs:
        return ("", "", 0)

    unique_pairs = sorted(set(pairs), key=lambda x: (x[0], x[1]))
    comp_key = "|".join(f"{s}:{st}" if st else s for s, st in unique_pairs)
    salts_clean = "|".join(s for s, _ in unique_pairs)
    return (comp_key, salts_clean, len(unique_pairs))


# ---------------------------------------------------------------------------
# Parser for 2025 Kaggle 1mg Dataset ("India Medicines and Drug Info Dataset.csv")
# ---------------------------------------------------------------------------
PACK_LABEL_RE = re.compile(
    r"((?:strip|bottle|vial|packet|tube|ampoule|box|jar|can|sachet|cartridge|kit|"
    r"prefilled\s+syringe|syringe|container|combo\s+pack|inhaler|dropper|pouch|"
    r"roll|pack|blister|dispenser|unit|tin|pump\s+bottle|pump|spray)\s+of\s+"
    r"\d+(?:\.\d+)?\s*(?:ml|gm|gms|g|mg|mcg|l|kg)?\s*"
    r"(?:tablet\s+(?:sr|er|xr|cr|mr|pr|dt|md|dr|od|pr)|capsule\s+(?:sr|er|xr|cr|mr|pr|dr)|"
    r"dry\s+syrup|oral\s+suspension|oral\s+solution|eye/ear\s+drops?|eye\s+drops?|ear\s+drops?|"
    r"nasal\s+drops?|nasal\s+spray|powder\s+for\s+injection|tablets?|capsules?|syrup|"
    r"suspension|solution|injection|drops?|cream|gel|ointment|lotion|powder|soap|wash|"
    r"shampoo|spray|respules?|rotacaps?|inhalers?|mdi|sachets?|patches?|suppositor(?:y|ies)|"
    r"pessar(?:y|ies)|softgels?|lozenges?|infusion|granules?|elixir|liquid|paste|foam|"
    r"emulsion|serum|oil|bar|gum|units?|vials?|ampoules?|strips?|bottles?|tubes?|packs?)?)",
    re.IGNORECASE,
)

MFG_SUFFIX_SPLIT_RE = re.compile(
    r"^(.*?(?:Pvt\.?\s*Ltd\.?|Ltd\.?|LLP|Inc\.?|Laboratories|Laboratory|Labs\.?|Pharmaceuticals|"
    r"Pharmaceutical|Healthcare|Health\s*Care|Remedies|Formulations?|Lifesciences|Life\s*Sciences|"
    r"Lifecare|Biotech|Biosciences|Bio-Sciences|Pharma|Industries|Meditech|Medicines|Therapeutics|"
    r"Chemicals|Solutions|Enterprises|Associates|International|India|Corp\.?|Corporation|Co\.?))"
    r"\s*([A-Z][A-Za-z0-9\-/].*)$"
)

TRAILING_UI_RE = re.compile(r"\s*(?:ADD|not available|Add to cart|Out of stock|SOLD OUT)\s*$", re.IGNORECASE)


def parse_kaggle_2025_row(prod_text: str, med_name: str, price_col_val: str) -> Tuple[float, str, str, str]:
    """
    Extract (price, pack_size_label, manufacturer_name, composition_raw) from the
    1mg card string in `Product Name`.
    """
    s = str(prod_text) if pd.notna(prod_text) else ""
    price = np.nan
    pack_label = ""
    mfg = "Unknown"
    comp = ""

    # 1. Exact decimal price from "MRP₹168.75"
    m_mrp = re.search(r"MRP\s*[₹Rs\.]*\s*(\d+(?:,\d+)*(?:\.\d+)?)", s, re.IGNORECASE)
    if m_mrp:
        price = float(m_mrp.group(1).replace(",", ""))
        rest = s[m_mrp.end():]
    else:
        p_raw = str(price_col_val).replace("₹", "").replace(",", "").strip()
        m_p = re.search(r"(\d+(?:\.\d+)?)", p_raw)
        price = float(m_p.group(1)) if m_p else np.nan
        rest = s

    # 2. Strip "Prescription Required" prefix
    rest = re.sub(r"^\s*Prescription\s+Required\s*", "", rest, flags=re.IGNORECASE)

    # 3. Extract pack_size_label
    m_pack = PACK_LABEL_RE.match(rest.strip())
    if m_pack:
        pack_label = m_pack.group(1).strip()
        mfg_and_comp = rest.strip()[m_pack.end():].strip()
    else:
        mfg_and_comp = rest.strip()

    # 4. Strip trailing UI noise ("ADD", "not available")
    mfg_and_comp = TRAILING_UI_RE.sub("", mfg_and_comp).strip()

    # 5. Split manufacturer vs composition (composition contains "(strength)")
    m_paren = re.search(r"\(", mfg_and_comp)
    if m_paren:
        prefix = mfg_and_comp[: m_paren.start()]
        # Strategy A: Match the RIGHTMOST corporate/pharma suffix inside prefix
        suffix_hits = list(re.finditer(
            r"(?:Pvt\.?\s*Ltd\.?|Private\s+Limited|Limited|Ltd\.?|LLP|Inc\.?|"
            r"Laboratories|Laboratory|Labs\.?|Pharmaceuticals|Pharmaceutical|"
            r"Healthcare|Health\s*Care|Remedies|Formulations?|Lifesciences|Life\s*Sciences|"
            r"Lifecare|Biotech|Biosciences|Bio-Sciences|Pharma|Industries|Meditech|"
            r"Therapeutics|Chemicals|Solutions|Enterprises|Associates|International|"
            r"Corp\.?|Corporation|Products)(?=[A-Z\s\.\,])",
            prefix,
        ))
        if suffix_hits:
            split_pos = suffix_hits[-1].end()
            mfg = mfg_and_comp[:split_pos].strip(" .-")
            comp = mfg_and_comp[split_pos:].strip()
        else:
            # Strategy B: Last lowercase->Uppercase glued transition before first '('
            transitions = [m.start(1) for m in re.finditer(r"[a-z\.]([A-Z][a-z])", prefix)]
            if transitions:
                split_pos = transitions[-1]
                mfg = mfg_and_comp[:split_pos].strip(" .-")
                comp = mfg_and_comp[split_pos:].strip()
            else:
                comp = mfg_and_comp
    else:
        mfg = mfg_and_comp if mfg_and_comp else "Unknown"

    if not mfg:
        mfg = "Unknown"
    return (price, pack_label, mfg, comp)


# ---------------------------------------------------------------------------
# Main cleaning routines
# ---------------------------------------------------------------------------
def clean_branded() -> pd.DataFrame:
    kaggle_2025 = DATA_DIR / "India Medicines and Drug Info Dataset.csv"
    legacy_path = DATA_DIR / "indian_medicine_data.csv"

    if kaggle_2025.exists():
        path = kaggle_2025
        print(f"[Branded] Using NEW 2025 Kaggle dataset: {path.name}")
        df = read_csv_robust(path)
        initial_rows = len(df)
        print(f"[Branded] Loaded {initial_rows:,} rows | Columns: {list(df.columns)}")

        prod_col = find_col(df, ["Product Name"], contains="product")
        name_col = find_col(df, ["Medicine Name", "name"], contains="medicine name")
        price_col = find_col(df, ["Price"], contains="price")
        rx_col = find_col(df, ["Is Prescription Required?"], contains="prescription")

        parsed = [
            parse_kaggle_2025_row(p, n, pr)
            for p, n, pr in zip(df[prod_col], df[name_col], df[price_col])
        ]

        work = pd.DataFrame({
            "id": np.arange(1, initial_rows + 1),
            "name": df[name_col].fillna("").astype(str).str.strip(),
            "price": [x[0] for x in parsed],
            "manufacturer_name": [x[2] for x in parsed],
            "type": "allopathy",
            "pack_size_label": [x[1] for x in parsed],
            "composition_raw": [x[3] for x in parsed],
            "is_rx": df[rx_col].astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).astype(int),
        })
    else:
        path = legacy_path
        print(f"[Branded] Using legacy dataset: {path.name}")
        df = read_csv_robust(path)
        initial_rows = len(df)
        print(f"[Branded] Loaded {initial_rows:,} rows | Columns: {list(df.columns)}")

        price_col = find_col(df, ["price(₹)", "price()", "price"], contains="price")
        comp1_col = find_col(df, ["short_composition1"], contains="composition1")
        comp2_col = find_col(df, ["short_composition2"], contains="composition2")
        disc_col = find_col(df, ["Is_discontinued"], contains="discontinued")
        name_col = find_col(df, ["name"], contains="name")
        mfg_col = find_col(df, ["manufacturer_name"], contains="manufacturer")
        pack_col = find_col(df, ["pack_size_label"], contains="pack")
        type_col = find_col(df, ["type"])
        id_col = find_col(df, ["id"])

        work = pd.DataFrame({
            "id": df[id_col],
            "name": df[name_col].astype(str).str.strip(),
            "price": pd.to_numeric(df[price_col], errors="coerce"),
            "is_discontinued": df[disc_col].astype(str).str.strip().str.lower().isin(["true", "1", "yes"]),
            "manufacturer_name": df[mfg_col].fillna("Unknown").astype(str).str.strip(),
            "type": df[type_col].fillna("allopathy").astype(str).str.strip(),
            "pack_size_label": df[pack_col].fillna("").astype(str).str.strip(),
            "composition_raw": (
                df[comp1_col].fillna("").astype(str).str.strip()
                + " + "
                + df[comp2_col].fillna("").astype(str).str.strip()
            ).str.strip(" +"),
            "is_rx": 1,
        })
        work = work[~work["is_discontinued"]].drop(columns=["is_discontinued"]).copy()

    after_active = len(work)

    # Drop missing / zero / negative prices
    work = work[work["price"].notna() & (work["price"] > 0)].copy()
    after_price = len(work)

    # Drop missing composition
    work = work[work["composition_raw"].astype(str).str.strip() != ""].copy()
    after_comp = len(work)

    # Drop duplicates on name, manufacturer, pack, composition, price
    work = work.drop_duplicates(
        subset=["name", "manufacturer_name", "pack_size_label", "composition_raw", "price"]
    ).copy()
    after_dedup = len(work)

    # Parse pack units and dosage form
    work["pack_units"] = work["pack_size_label"].map(parse_pack_units)
    work["dosage_form"] = [
        extract_dosage_form_branded(p, n) for p, n in zip(work["pack_size_label"], work["name"])
    ]
    work = work[work["pack_units"].notna() & (work["pack_units"] > 0)].copy()
    work["price_per_unit"] = work["price"] / work["pack_units"]

    # Build canonical comp_key
    comp_results = [build_comp_key_from_parts([c]) for c in work["composition_raw"]]
    work["comp_key"] = [r[0] for r in comp_results]
    work["active_salts_clean"] = [r[1] for r in comp_results]
    work["num_ingredients"] = [r[2] for r in comp_results]
    work["is_fdc"] = (work["num_ingredients"] > 1).astype(int)

    work = work[work["comp_key"] != ""].copy()
    work = work[np.isfinite(work["price_per_unit"]) & (work["price_per_unit"] > 0)].copy()

    out_path = OUTPUT_DIR / "cleaned_branded.csv"
    work.to_csv(out_path, index=False, encoding="utf-8")

    print(
        f"[Branded] Funnel: {initial_rows:,} raw -> {after_active:,} active -> "
        f"{after_price:,} valid price -> {after_comp:,} has comp -> "
        f"{after_dedup:,} dedup -> {len(work):,} final kept"
    )
    print(f"[Branded] Unique comp_key: {work['comp_key'].nunique():,} | FDC rows: {work['is_fdc'].sum():,} ({work['is_fdc'].mean()*100:.1f}%)")
    print("[Branded] Dosage form breakdown:")
    print(work["dosage_form"].value_counts().to_string())
    print(f"[Branded] Saved -> {out_path}\n")
    return work


def clean_jan_aushadhi() -> pd.DataFrame:
    pmbi_2026_path = OUTPUT_DIR / "jan_aushadhi_2026.csv"
    legacy_ja_path = DATA_DIR / "jan-aushadhi-generic-medicines-list.csv"

    if pmbi_2026_path.exists():
        print(f"[Jan Aushadhi] Using NEW official PMBI 2026 CSV: {pmbi_2026_path.name}")
        df = read_csv_robust(pmbi_2026_path)
        initial_rows = len(df)

        # Exclude surgical/consumables (drug_code >= 5000) and zero/missing MRPs
        work = df[
            (df["item_type"] == "medicine/nutraceutical")
            & df["mrp"].notna()
            & (df["mrp"] > 0)
        ].copy()
        work = work.rename(columns={
            "mrp": "ja_mrp",
            "unit_size": "pack_size_raw",
        })
        work["category"] = ""  # Assigned via keyword rules in step 2

        work["pack_units"] = work["pack_size_raw"].map(parse_pack_units)
        work["dosage_form"] = [
            extract_dosage_form(p, g) for p, g in zip(work["pack_size_raw"], work["generic_name"])
        ]
        work = work[work["pack_units"].notna() & (work["pack_units"] > 0)].copy()
        work["ja_price_per_unit"] = work["ja_mrp"] / work["pack_units"]

        comp_results = [
            build_comp_key_from_parts(split_pmbi_generic_name(g))
            for g in work["generic_name"]
        ]
        work["comp_key"] = [r[0] for r in comp_results]
        work["active_salts_clean"] = [r[1] for r in comp_results]
        work["num_ingredients"] = [r[2] for r in comp_results]
        work["is_fdc"] = (work["num_ingredients"] > 1).astype(int)
        work["active_salt_raw"] = work["generic_name"]
    else:
        print(f"[Jan Aushadhi] Using legacy CSV: {legacy_ja_path.name}")
        df = read_csv_robust(legacy_ja_path)
        initial_rows = len(df)

        code_col = find_col(df, ["Drug Code"], contains="code")
        gen_col = find_col(df, ["Generic Name"], contains="generic")
        salt_col = find_col(df, ["Active Salt"], contains="salt")
        str_col = find_col(df, ["Strength"], contains="strength")
        pack_col = find_col(df, ["Pack Size"], contains="pack")
        mrp_col = find_col(df, ["Jan Aushadhi MRP (₹)", "Jan Aushadhi MRP ()"], contains="mrp")
        cat_col = find_col(df, ["Category"], contains="category")

        work = pd.DataFrame({
            "drug_code": df[code_col].astype(str).str.strip(),
            "generic_name": df[gen_col].fillna("").astype(str).str.strip(),
            "active_salt_raw": df[salt_col].fillna("").astype(str).str.strip(),
            "strength_raw": df[str_col].fillna("").astype(str).str.strip(),
            "pack_size_raw": df[pack_col].fillna("").astype(str).str.strip(),
            "ja_mrp": pd.to_numeric(df[mrp_col], errors="coerce"),
            "category": df[cat_col].fillna("Other").astype(str).str.strip(),
        })
        work = work[work["ja_mrp"].notna() & (work["ja_mrp"] > 0)].copy()
        work["pack_units"] = work["pack_size_raw"].map(parse_pack_units)
        work["dosage_form"] = [
            extract_dosage_form(p, g) for p, g in zip(work["pack_size_raw"], work["generic_name"])
        ]
        work = work[work["pack_units"].notna() & (work["pack_units"] > 0)].copy()
        work["ja_price_per_unit"] = work["ja_mrp"] / work["pack_units"]

        comp_results = [
            build_comp_key_from_parts([salt], fallback_strength_str=st)
            for salt, st in zip(work["active_salt_raw"], work["strength_raw"])
        ]
        work["comp_key"] = [r[0] for r in comp_results]
        work["active_salts_clean"] = [r[1] for r in comp_results]
        work["num_ingredients"] = [r[2] for r in comp_results]
        work["is_fdc"] = (work["num_ingredients"] > 1).astype(int)

    work = work[work["comp_key"] != ""].copy()
    work = work[np.isfinite(work["ja_price_per_unit"]) & (work["ja_price_per_unit"] > 0)].copy()
    work = work.drop_duplicates(subset=["comp_key", "dosage_form", "ja_price_per_unit"]).copy()

    out_path = OUTPUT_DIR / "cleaned_jan_aushadhi.csv"
    work.to_csv(out_path, index=False, encoding="utf-8")

    print(f"[Jan Aushadhi] Kept {len(work):,} / {initial_rows:,} rows | Unique comp_key: {work['comp_key'].nunique():,}")
    print("[Jan Aushadhi] Dosage form breakdown:")
    print(work["dosage_form"].value_counts().to_string())
    print(f"[Jan Aushadhi] Saved -> {out_path}\n")
    return work


if __name__ == "__main__":
    print("=" * 70)
    print("STEP 1: Cleaning and Parsing Indian Medicine Datasets (2025/2026)")
    print("=" * 70)
    clean_branded()
    clean_jan_aushadhi()
    print("Done.")
