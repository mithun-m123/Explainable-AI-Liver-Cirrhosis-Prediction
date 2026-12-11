"""
Lab Report OCR Module
─────────────────────
Extracts numeric lab values from an uploaded report image.

Strategy (in order):
1. pytesseract + Tesseract binary  (best accuracy, needs Tesseract installed)
2. Pure regex on OpenCV pre-processed image text via pytesseract if available
3. Graceful fallback: returns empty dict so the frontend shows manual entry

The endpoint always returns a dict of recognised fields; missing fields are simply
absent so the frontend can show placeholders.
"""

import re
import logging
import importlib.util
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── Optional tesseract ────────────────────────────────────────────────────────
PYTESSERACT_AVAILABLE = importlib.util.find_spec("pytesseract") is not None
TESSERACT_OK = False

if PYTESSERACT_AVAILABLE:
    import pytesseract
    # Common Windows install paths — set explicitly so PATH doesn't matter
    _WIN_PATHS = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    import os as _os
    for _p in _WIN_PATHS:
        if _os.path.isfile(_p):
            pytesseract.pytesseract.tesseract_cmd = _p
            break
    try:
        pytesseract.get_tesseract_version()
        TESSERACT_OK = True
        logger.info("Tesseract OCR available ✓ (%s)", pytesseract.pytesseract.tesseract_cmd)
    except Exception as _e:
        logger.warning("pytesseract installed but Tesseract binary not found – OCR disabled. (%s)", _e)


# ── Field patterns ────────────────────────────────────────────────────────────
# Each entry:  (field_key, [list of label regexes], unit_hint, scale_factor)
# scale_factor converts the raw number to the unit used in SymptomData

FIELD_PATTERNS = [
    # bilirubin  mg/dL — matches "Bilirubin: 3.5" AND "Total Bilirubin: 3.5"
    ("bilirubin",
     [r"total\s*bilirubin",           # "Total Bilirubin" (most lab reports)
      r"bilirubin\s*(?:total|t\.?bili)?",
      r"t\.\s*bilirubin",
      r"tbil\b"],
     "mg/dl", 1.0),

    # albumin  g/dL
    ("albumin",
     [r"serum\s*albumin",
      r"albumin\b(?!\s*/\s*globulin)(?!\s*globulin)",
      r"alb\b(?!\s*/\s*glob)"],
     "g/dl", 1.0),

    # cholesterol  mg/dL
    ("cholesterol",
     [r"total\s*cholesterol",
      r"cholesterol\s*(?:total|t\.?chol)?",
      r"chol\b"],
     "mg/dl", 1.0),

    # AST  U/L — matches "AST (SGOT): 95" and "SGOT: 95"
    ("ast",
     [r"ast\s*\(?\s*sgot\s*\)?",       # "AST (SGOT)" with optional spaces inside parens
      r"ast\b",
      r"aspartate\s*(?:amino)?trans?",
      r"sgot\b"],
     "u/l", 1.0),

    # Alkaline Phosphatase  U/L — matches "Alkaline Phosphatase (ALP): 185"
    ("alk_phos",
     [r"alkaline\s*phosphatase",       # full name first — most reliable
      r"alk(?:aline)?\s*phos(?:phatase)?",
      r"\balp\b",
      r"a\.p\b"],
     "u/l", 1.0),

    # Copper  µg/dL — matches "Copper: 180" and "Copper (ug/dL): 180"
    ("copper",
     [r"copper\b",
      r"\bcu\b(?!\+)"],                # avoid matching "Cu+" chemistry notation
     "ug/dl", 1.0),

    # Triglycerides  mg/dL — matches "Triglycerides: 190"
    ("triglycerides",
     [r"triglycerides\b",              # full word first
      r"triglyceride\b",
      r"serum\s*triglyceride",
      r"trig(?:s)?\b",
      r"vldl\s*chol"],
     "mg/dl", 1.0),

    # Platelets  ×10³/µL — handles "110,000 /µL" → 110, "110000" → discarded by bounds
    # Lab reports typically show "110,000" (with comma) which _parse_number reads as 110.0
    # or "110 × 10³/µL" which reads as 110.0 directly.
    # Numbers like "110000" (no comma) exceed the (20, 600) bound and are discarded.
    ("platelets",
     [r"platelet\s*(?:count)?",        # "Platelet Count" — most common label
      r"platelets?\b",
      r"\bplt\b",
      r"thrombocyte"],
     "k/ul", 1.0),

    # Prothrombin Time  seconds — matches "Prothrombin Time (PT): 17.5"
    ("prothrombin",
     [r"prothrombin\s*time",           # full label first
      r"pt\s*\(?sec",                  # "PT (sec)"
      r"prothrombin\b",
      r"\bpt\b(?!\s*inr)(?!\s*/)",     # plain "PT" but not "PT/INR"
      r"p\.t\b"],
     "sec", 1.0),

    # ALT — informational only, not in SymptomData
    ("alt",
     [r"alt\s*\(?sgpt\)?",             # "ALT (SGPT)"
      r"alt\b",
      r"alanine\s*(?:amino)?trans?",
      r"\bsgpt\b"],
     "u/l", 1.0),
]

# ── Age and sex extraction from report header ─────────────────────────────────

def _extract_age_sex(text: str) -> dict:
    """
    Try to extract patient age and sex from the report header.
    Common formats: "55 Years / Male", "48 Years / Female", "Age: 62"
    Returns dict with 'age' (int) and/or 'sex' (0=Female, 1=Male) if found.
    """
    result = {}
    text_l = text.lower()

    # Age: "55 years" or "age: 55" or "age/sex: 55/m" or "Age / Gender : 60 Years / Male"
    age_patterns = [
        r"age\s*/\s*gender\s*[:/]+\s*(\d{2,3})",  # "Age / Gender : 60 Years"
        r"age\s*/\s*sex\s*[:/]\s*(\d{2,3})",       # "Age/Sex: 55"
        r"age\s*[:/]\s*(\d{2,3})",                 # "Age: 55"
        r"(\d{2})\s*(?:year|yr)s?\s*/",            # "55 Years /"
        r"(\d{2})\s*(?:year|yr)s?\b",              # "55 Years"
    ]
    for pat in age_patterns:
        m = re.search(pat, text_l)
        if m:
            age_val = int(m.group(1))
            if 1 <= age_val <= 100:
                result["age"] = age_val
                break

    # Sex: "Male" or "Female" or "M" or "F" near the age
    if re.search(r"\b(?:male|m)\b", text_l):
        result["sex"] = 1
    elif re.search(r"\b(?:female|f)\b", text_l):
        result["sex"] = 0

    return result


# ── Image pre-processing ──────────────────────────────────────────────────────

def _preprocess(image: np.ndarray) -> np.ndarray:
    """Convert to high-contrast greyscale for better OCR of table-format reports."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Upscale aggressively — Tesseract works best at 300 DPI equivalent
    if w < 1600:
        scale = 1600 / w
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_CUBIC)

    # Denoise + threshold
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def _extract_text(image: np.ndarray) -> str:
    """
    Run OCR and return full text string.
    Uses pytesseract.image_to_data to get word bounding boxes, then
    reconstructs text row-by-row based on Y-coordinates so that labels
    and values always appear on the same line regardless of Tesseract PSM.
    Falls back to plain image_to_string if data method fails.
    """
    if not TESSERACT_OK:
        return ""

    processed = _preprocess(image)
    pil_img   = Image.fromarray(processed)

    # ── Method 1: Bounding-box row reconstruction ─────────────────────
    # Groups words by their Y row, so "Albumin    2.3    g/dL" is one line
    # even if Tesseract's column analysis would split them.
    try:
        import pandas as _pd
        data = pytesseract.image_to_data(pil_img, config="--psm 11 --oem 3",
                                         output_type=pytesseract.Output.DICT)
        words = []
        for i in range(len(data['text'])):
            txt = data['text'][i].strip()
            if not txt or int(data['conf'][i]) < 20:
                continue
            words.append({
                'text': txt,
                'left': int(data['left'][i]),
                'top':  int(data['top'][i]),
            })

        if words:
            # Sort by top (row), then left (column)
            words.sort(key=lambda w: (w['top'] // 15, w['left']))
            # Group into rows by Y proximity (±15 px)
            rows, cur_row, cur_y = [], [], None
            for w in words:
                if cur_y is None or abs(w['top'] - cur_y) <= 15:
                    cur_row.append(w['text'])
                    cur_y = w['top'] if cur_y is None else cur_y
                else:
                    if cur_row:
                        rows.append(' '.join(cur_row))
                    cur_row = [w['text']]
                    cur_y   = w['top']
            if cur_row:
                rows.append(' '.join(cur_row))
            reconstructed = '\n'.join(rows)
            if len(reconstructed.strip()) > 20:
                logger.debug("BBox reconstruction produced %d rows", len(rows))
                return reconstructed
    except Exception as e:
        logger.debug("BBox OCR method failed: %s", e)

    # ── Method 2: Try multiple PSMs, pick best ────────────────────────
    best_text = ""
    keywords  = ["bilirubin", "albumin", "ast", "sgot", "alkaline",
                 "phosphatase", "platelet", "prothrombin", "triglyceride",
                 "cholesterol"]
    for psm in [4, 6, 11]:
        try:
            cfg  = f"--psm {psm} --oem 3"
            text = pytesseract.image_to_string(pil_img, config=cfg)
            score = sum(1 for k in keywords if k in text.lower())
            if score > sum(1 for k in keywords if k in best_text.lower()):
                best_text = text
        except Exception:
            pass

    return best_text


# ── Value extraction ──────────────────────────────────────────────────────────

def _parse_number(token: str) -> Optional[float]:
    """
    Extract the FIRST plausible numeric value from a token string.
    Strips reference-range noise like " - 1.2" after the value.
    """
    # Remove reference range suffix: " - number" or " – number"
    token = re.sub(r'\s*[-–]\s*\d[\d.,]*.*$', '', token)
    m = re.search(r"(\d{1,6}(?:[.,]\d{1,3})?)", token)
    if m:
        return float(m.group(1).replace(",", "."))
    return None


def _search_field(text: str, label_patterns: list) -> Optional[float]:
    """
    Find a lab value in OCR text using four strategies in order:

    Strategy 1 — Same-line: label and value on the same line.
    Strategy 2 — Next-line: label alone, value on very next non-empty line.
    Strategy 3 — Positional (split-column): label appears in one block,
                 values appear in another block below (Tesseract PSM split).
                 Find label row index N in the label section, return value
                 at same relative offset in the value section.
    Strategy 4 — 300-char window (last resort).
    """
    text_l = text.lower()
    lines  = text_l.splitlines()

    for pat in label_patterns:
        # ── Strategy 1 & 2: same-line or next-line ───────────────────
        for idx, line in enumerate(lines):
            m = re.search(pat, line)
            if m:
                # Strategy 1: value on same line
                after = line[m.end():]
                val   = _parse_number(after)
                if val is not None:
                    return val

                # Strategy 2: value on next non-empty line
                # Only when label appears to be alone on the line
                if len(after.strip()) < 5:
                    for next_line in lines[idx + 1: idx + 4]:
                        stripped = next_line.strip()
                        if stripped:
                            if re.match(r'^\s*\d', stripped):
                                val = _parse_number(stripped)
                                if val is not None:
                                    return val
                            break  # stop after first non-empty line

        # ── Strategy 3: positional split-column ──────────────────────
        # Tesseract sometimes outputs: all labels in one block, all values in another.
        # Find the label's row index among label rows, then find the value
        # at the same offset in the value rows.
        #
        # Key rules:
        # 1. Skip pure-header lines (e.g. "Result", "Units", "Reference Range")
        #    from BOTH lists — they offset every subsequent index.
        # 2. Skip reference-range-only lines (e.g. "4.5 - 5.5") from value_lines.
        # 3. Only count a line as a label candidate if it matches at least one
        #    known field pattern — this discards hospital/patient metadata lines
        #    (e.g. "City Care Hospital", "Age / Gender : 60 Years / Male") that
        #    would otherwise shift all label indices.
        _HEADER_WORDS = {
            "result", "results", "unit", "units", "reference", "normal",
            "range", "value", "values", "findings", "flag", "test",
            "investigation", "parameter", "remark", "remarks",
        }
        # Pre-compile all field patterns for fast matching
        _all_field_pats = [p for _, fps, _, _ in FIELD_PATTERNS for p in fps]

        label_lines = []
        value_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            # Skip pure column-header lines (every word is a header word)
            words_on_line = re.findall(r'[a-zA-Z]+', stripped.lower())
            if words_on_line and all(w in _HEADER_WORDS for w in words_on_line):
                continue

            # Skip reference-range-only lines like "4.5 - 5.5" or "70-140"
            if re.match(r'^\s*\d[\d.,]*\s*[-]\s*\d[\d.,]*\s*$', stripped):
                continue

            if re.match(r'^\d', stripped) and not re.search(r'[a-zA-Z]{3,}', stripped):
                # Numeric line → value candidate
                value_lines.append(stripped)
            elif re.search(r'[a-zA-Z]{3,}', stripped):
                # Only add to label_lines if it matches a known field pattern
                # (this filters out hospital names, patient headers, etc.)
                if any(re.search(fp, stripped) for fp in _all_field_pats):
                    label_lines.append(stripped)

        for label_idx, label_stripped in enumerate(label_lines):
            if re.search(pat, label_stripped):
                if label_idx < len(value_lines):
                    val = _parse_number(value_lines[label_idx])
                    if val is not None:
                        return val

        # ── Strategy 4: 300-char window ───────────────────────────────
        for m in re.finditer(pat, text_l):
            # Only if something follows on the same line
            line_end = text_l.find('\n', m.end())
            line_rest = text_l[m.end(): line_end if line_end > 0 else m.end() + 300]
            if len(line_rest.strip()) > 2:
                val = _parse_number(text_l[m.end(): m.end() + 300])
                if val is not None:
                    return val

    return None


def extract_lab_values(image_bytes: bytes) -> Dict[str, float]:
    """
    Main entry point.

    Returns a dict with:
      _ocr_available: bool
      _valid_image: bool
      _min_fields_met: bool
      _error: str (only if something went wrong)
      age: int  (if extracted from header)
      sex: int  (0=Female, 1=Male, if extracted from header)
      <field>: float  (for each successfully extracted lab value)
    """
    if not TESSERACT_OK:
        logger.info("OCR not available – returning empty result.")
        return {"_ocr_available": False, "_valid_image": False}

    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"_ocr_available": True, "_valid_image": False,
                    "_error": "Could not decode image. The file may be corrupt or unsupported."}

        # ── Image quality / validity checks ──────────────────────────────
        gray_check = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        pixel_std  = float(gray_check.std())
        if pixel_std < 8.0:
            return {"_ocr_available": True, "_valid_image": False,
                    "_error": "The image appears to be blank or contains no readable content."}

        h, w = gray_check.shape[:2]
        if w < 50 or h < 50:
            return {"_ocr_available": True, "_valid_image": False,
                    "_error": "Image is too small to contain medical data."}

        # ── OCR extraction ────────────────────────────────────────────────
        text = _extract_text(img)
        logger.debug("OCR raw text (first 600 chars):\n%s", text[:600])

        results: Dict[str, float] = {"_ocr_available": True, "_valid_image": True}

        # Try to extract age and sex from report header
        age_sex = _extract_age_sex(text)
        if "age" in age_sex:
            results["age"] = age_sex["age"]
        if "sex" in age_sex:
            results["sex"] = age_sex["sex"]

        # Extract lab values
        for field_key, patterns, _unit, scale in FIELD_PATTERNS:
            raw = _search_field(text, patterns)
            if raw is not None:
                value = raw * scale

                # Special handling for platelets:
                # If OCR reads "110000" (no comma), it's likely in /µL not K/µL
                # Normalise to ×10³/µL by dividing by 1000
                if field_key == "platelets" and value > 600:
                    normalised = value / 1000.0
                    if 20 <= normalised <= 600:
                        value = normalised
                        logger.debug("Platelets: normalised %s → %s ×10³/µL", raw, value)

                value = _sanity_clip(field_key, value)
                if value is not None:
                    results[field_key] = round(value, 2)

        # Count meaningful lab fields (exclude meta-keys, age, sex, alt)
        lab_keys    = {k for k in results
                       if not k.startswith("_") and k not in ("alt", "age", "sex")}
        n_extracted = len(lab_keys)

        logger.info("OCR extracted %d lab fields: %s | age=%s sex=%s",
                    n_extracted, sorted(lab_keys),
                    results.get("age", "N/A"), results.get("sex", "N/A"))

        if n_extracted < 2:
            results["_valid_image"]    = False
            results["_min_fields_met"] = False
            results["_warning"] = (
                "Unable to extract valid medical information from this file. "
                "Please upload a clear image of a liver function test report."
            )
        else:
            results["_min_fields_met"] = True

        return results

    except Exception as e:
        logger.error("OCR extraction failed: %s", e)
        return {"_ocr_available": True, "_valid_image": False, "_error": str(e)}


# ── Sanity bounds (match SymptomData constraints) ─────────────────────────────

_BOUNDS = {
    # Match SymptomData constraints exactly so OCR values always pass Pydantic validation
    "bilirubin":     (0.1,   28.0),   # SymptomData: ge=0.1, le=28.0
    "albumin":       (1.0,    5.0),   # SymptomData: ge=1.0, le=5.0
    "cholesterol":   (50,  1800),     # SymptomData: ge=50, le=1800
    "ast":           (5,    460),     # SymptomData: ge=5, le=460
    "alk_phos":      (35,  14000),    # SymptomData: ge=35, le=14000
    "copper":        (4,    590),     # SymptomData: ge=4, le=590
    "triglycerides": (20,   600),     # SymptomData: ge=20, le=600
    "platelets":     (20,   600),     # SymptomData: ge=20, le=600 (×10³/µL)
    "prothrombin":   (8.0,  30.0),    # SymptomData: ge=8.0, le=30.0 (extended for severe cases)
    "alt":           (5,   1000),     # informational only
}


def _sanity_clip(field: str, value: float) -> Optional[float]:
    if field == "platelets" and 50000 <= value <= 500000:
        return value / 1000.0

    bounds = _BOUNDS.get(field)
    if bounds is None:
        return value
    lo, hi = bounds
    if lo <= value <= hi:
        return value
    return None  # discard implausible value
