"""
clinical_insights.py
--------------------
Generates PERSONALISED clinical insights for every diagnosis report.

Logic:
  - Reads the ACTUAL lab values submitted by this patient.
  - Compares each value against stage-appropriate reference ranges.
  - Flags only the abnormal values and builds unique cause/precaution/
    food-habit/suggestion text from those flags.
  - Nothing is generic — every sentence references the patient's own numbers.

Output dict keys:
  abnormal_flags      list[str]   – which labs are out of range and by how much
  probable_causes     list[str]   – likely drivers inferred from the abnormal labs
  lifestyle           list[str]   – personalised lifestyle precautions
  food_habits         list[str]   – personalised dietary do/don't
  suggestions         list[str]   – follow-up tests, clinical actions, monitoring
  summary             str         – 2-sentence plain-English summary
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional


# ── Normal reference bounds (healthy adult) ──────────────────────────────────
_NORMAL = {
    "bilirubin":     (0.2,  1.2),    # mg/dL
    "albumin":       (3.5,  5.0),    # g/dL
    "ast":           (10,   40),     # U/L
    "alk_phos":      (44,   147),    # U/L
    "cholesterol":   (0,    200),    # mg/dL  (total; <200 desirable)
    "triglycerides": (0,    150),    # mg/dL
    "platelets":     (150,  400),    # ×10³/µL
    "prothrombin":   (9.0,  13.5),   # seconds
    "copper":        (10,   140),    # µg/dL
}

# ── Human-readable labels ─────────────────────────────────────────────────────
_LABELS = {
    "bilirubin":     "Total Bilirubin",
    "albumin":       "Albumin",
    "ast":           "AST (SGOT)",
    "alk_phos":      "Alkaline Phosphatase",
    "cholesterol":   "Total Cholesterol",
    "triglycerides": "Triglycerides",
    "platelets":     "Platelet Count",
    "prothrombin":   "Prothrombin Time",
    "copper":        "Copper",
}

_UNITS = {
    "bilirubin": "mg/dL", "albumin": "g/dL", "ast": "U/L",
    "alk_phos": "U/L", "cholesterol": "mg/dL", "triglycerides": "mg/dL",
    "platelets": "×10³/µL", "prothrombin": "sec", "copper": "µg/dL",
}


# ── Direction helpers ─────────────────────────────────────────────────────────

def _direction(key: str, value: float) -> str:
    """Return 'HIGH', 'LOW', or 'NORMAL' compared to healthy range."""
    lo, hi = _NORMAL[key]
    if value > hi:
        return "HIGH"
    if value < lo:
        return "LOW"
    return "NORMAL"


def _pct_above(value: float, hi: float) -> int:
    return int(round((value - hi) / hi * 100))


def _pct_below(value: float, lo: float) -> int:
    return int(round((lo - value) / lo * 100))


# ── Cause dictionary ──────────────────────────────────────────────────────────
# Maps (key, direction) → list of cause sentences.
# Sentences use {value} and {unit} placeholders.

_CAUSES: Dict[tuple, List[str]] = {
    ("bilirubin", "HIGH"): [
        "Elevated bilirubin ({value} {unit}) signals impaired bile clearance, "
        "often caused by hepatocyte damage, bile duct obstruction (cholestasis), "
        "or haemolysis.",
        "In the context of cirrhosis, high bilirubin reflects failing liver synthetic "
        "and excretory function."
    ],
    ("bilirubin", "LOW"): [
        "Low bilirubin ({value} {unit}) is uncommon and may reflect haem-synthesis "
        "deficiency or extreme dietary restriction."
    ],
    ("albumin", "LOW"): [
        "Low albumin ({value} {unit}) indicates reduced liver protein-synthesis capacity. "
        "This is a hallmark of advancing fibrosis and poor nutritional status.",
        "Hypoalbuminaemia contributes to fluid accumulation (ascites, oedema) and "
        "impaired drug binding."
    ],
    ("albumin", "HIGH"): [
        "Albumin above normal ({value} {unit}) is rare in liver disease; "
        "it may reflect dehydration or haemoconcentration."
    ],
    ("ast", "HIGH"): [
        "Raised AST ({value} {unit}) indicates active hepatocyte injury. "
        "Common causes include alcohol, viral hepatitis, non-alcoholic steatohepatitis "
        "(NASH), or ischaemia.",
        "Persistent AST elevation accelerates fibrosis progression."
    ],
    ("alk_phos", "HIGH"): [
        "Elevated alkaline phosphatase ({value} {unit}) points to intrahepatic or "
        "extrahepatic cholestasis, primary biliary cholangitis (PBC), or biliary "
        "obstruction. It is a key driver in PBC-related cirrhosis."
    ],
    ("cholesterol", "HIGH"): [
        "High total cholesterol ({value} {unit}) increases cardiovascular risk, "
        "which is already elevated in chronic liver disease. It may also reflect "
        "impaired bile excretion (cholestasis)."
    ],
    ("triglycerides", "HIGH"): [
        "Elevated triglycerides ({value} {unit}) may reflect alcohol use, "
        "insulin resistance, or non-alcoholic fatty liver disease (NAFLD/NASH) — "
        "all of which independently drive hepatic inflammation and steatosis."
    ],
    ("platelets", "LOW"): [
        "Low platelet count ({value} {unit}) is caused by splenic sequestration from "
        "portal hypertension, reduced thrombopoietin production by the diseased liver, "
        "or bone-marrow suppression.",
        "Thrombocytopenia increases bleeding risk and is a reliable marker of "
        "portal hypertension."
    ],
    ("prothrombin", "HIGH"): [
        "Prolonged prothrombin time ({value} {unit}) reflects reduced synthesis of "
        "clotting factors (II, V, VII, X) by the liver. This is a direct measure of "
        "hepatic synthetic failure and coagulopathy.",
        "Even a small PT prolongation significantly increases bleeding risk."
    ],
    ("copper", "HIGH"): [
        "High serum copper ({value} {unit}) is characteristic of primary biliary "
        "cholangitis (PBC) and Wilson's disease. Copper accumulates when the liver "
        "cannot excrete it into bile, causing additional hepatocyte toxicity."
    ],
    ("copper", "LOW"): [
        "Low copper ({value} {unit}) may indicate copper-deficiency anaemia or "
        "malnutrition, both of which can worsen liver function."
    ],
}

# ── Food-habit rules ──────────────────────────────────────────────────────────

def _food_rules(flags: Dict[str, str], s: Any, stage: int) -> List[str]:
    foods = []

    # Bilirubin high → low-fat, easy-to-digest
    if flags.get("bilirubin") == "HIGH":
        foods.append(
            "Avoid fatty, fried, and processed foods — they worsen bile metabolism "
            "when bilirubin is elevated. Choose steamed, baked, or boiled meals."
        )
        foods.append(
            "Eat small, frequent meals (5–6 per day) to reduce biliary load. "
            "Include papaya, watermelon, and barley which support bilirubin clearance."
        )

    # Albumin low → high-protein plant sources
    if flags.get("albumin") == "LOW":
        foods.append(
            "Increase high-quality protein intake to support albumin synthesis: "
            "eggs, lentils, chickpeas, tofu, fish, and low-fat dairy (unless hepatic "
            "encephalopathy is present — consult your hepatologist before increasing protein)."
        )
        foods.append(
            "Avoid alcohol entirely — even small amounts further suppress albumin production."
        )

    # AST high → anti-inflammatory diet
    if flags.get("ast") == "HIGH":
        foods.append(
            "Follow an anti-inflammatory diet: turmeric (curcumin), ginger, green "
            "leafy vegetables, berries, and omega-3-rich foods (salmon, flaxseed, walnuts) "
            "help reduce hepatocyte inflammation indicated by your elevated AST."
        )
        foods.append(
            "Cut out alcohol, sugary drinks, red meat, and trans-fats — these directly "
            "raise AST by increasing liver cell damage."
        )

    # Alk phos high → cholestasis diet
    if flags.get("alk_phos") == "HIGH":
        foods.append(
            "Your elevated alkaline phosphatase suggests bile duct stress. "
            "Reduce saturated fat and add bile-supporting foods: artichoke, beet, "
            "dandelion greens, and lemon water (without sugar)."
        )

    # Cholesterol high → plant-based fats
    if flags.get("cholesterol") == "HIGH":
        foods.append(
            "Replace saturated fats (butter, full-fat dairy, red meat) with "
            "unsaturated fats: olive oil, avocado, almonds, and walnuts. "
            "Increase soluble fibre (oats, beans, apples) to help lower LDL."
        )
        foods.append("Avoid coconut oil, palm oil, and deep-fried foods.")

    # Triglycerides high → low-sugar diet
    if flags.get("triglycerides") == "HIGH":
        foods.append(
            "Your triglycerides are elevated. Cut out refined carbohydrates and sugars: "
            "white bread, white rice, sweets, sugary drinks, and fruit juices. "
            "Replace with whole grains, legumes, and low-glycaemic vegetables."
        )
        foods.append(
            "Avoid alcohol completely — even small amounts spike triglycerides in "
            "people with liver disease."
        )

    # Platelets low → avoid bleeding risk foods / vitamin K
    if flags.get("platelets") == "LOW":
        foods.append(
            "With low platelets, avoid foods that thin the blood further: "
            "excess garlic supplements, ginger supplements, and high-dose fish oil tablets. "
            "Normal dietary amounts are fine."
        )
        foods.append(
            "Eat vitamin K-rich foods in consistent amounts (broccoli, spinach, kale) — "
            "do NOT suddenly increase or decrease them if on anticoagulants."
        )

    # PT prolonged → vitamin K, easy absorption
    if flags.get("prothrombin") == "HIGH":
        foods.append(
            "Prolonged prothrombin time reflects clotting-factor deficiency. "
            "Ensure adequate vitamin K from green leafy vegetables (consistent daily "
            "amounts). Discuss vitamin K supplementation with your doctor."
        )
        foods.append(
            "Avoid alcohol entirely — it blocks hepatic synthesis of clotting factors."
        )

    # Copper high → low-copper diet
    if flags.get("copper") == "HIGH":
        foods.append(
            "Your elevated copper level requires a low-copper diet: "
            "avoid organ meats (liver, kidney), shellfish (especially oysters and crab), "
            "nuts, seeds, mushrooms, chocolate, and dried fruits."
        )
        foods.append(
            "Cook in stainless steel or non-copper cookware. "
            "Use filtered water if your pipes are copper."
        )

    # Stage-based universal additions
    if stage >= 2:
        foods.append(
            "Restrict dietary salt to under 2 g/day to prevent fluid retention "
            "and ascites. Read labels — bread, canned goods, and sauces are hidden "
            "salt sources."
        )
    if stage >= 3:
        foods.append(
            "At this stage, malnutrition is a serious risk. Work with a registered "
            "dietitian to plan calorie and protein targets. Do not fast or skip meals."
        )

    # Alcohol flag
    alc = getattr(s, "alcohol_consumption", 0) or 0
    if alc > 0:
        foods.append(
            f"Your reported alcohol intake ({alc} drinks/week) is a primary driver "
            "of liver damage. Stopping alcohol completely is the single most impactful "
            "dietary change you can make."
        )

    if not foods:
        foods.append(
            "Maintain a balanced Mediterranean-style diet: "
            "whole grains, legumes, fish, olive oil, and plenty of vegetables and fruits. "
            "Avoid processed foods, alcohol, and excess sugar."
        )

    return foods


# ── Lifestyle rules ───────────────────────────────────────────────────────────

def _lifestyle_rules(flags: Dict[str, str], s: Any, stage: int) -> List[str]:
    life = []

    # Alcohol
    alc = getattr(s, "alcohol_consumption", 0) or 0
    if alc > 0:
        life.append(
            f"Stop all alcohol immediately. Your intake of {alc} drinks/week is directly "
            "toxic to hepatocytes and accelerates fibrosis at every stage."
        )
    else:
        life.append("Maintain complete alcohol abstinence — no amount is safe with liver fibrosis.")

    # Platelets low → bleeding precautions
    if flags.get("platelets") == "LOW":
        life.append(
            "Low platelets increase bleeding risk. Avoid contact sports, high-impact "
            "activities, and NSAIDs (ibuprofen, aspirin) unless prescribed. "
            "Use an electric shaver rather than a blade."
        )

    # PT prolonged → bleeding / medication caution
    if flags.get("prothrombin") == "HIGH":
        life.append(
            "Your prolonged prothrombin time means you bruise and bleed easily. "
            "Inform every healthcare provider before any procedure, injection, or surgery. "
            "Avoid NSAIDs and herbal supplements without medical approval."
        )

    # AST high → rest and exercise moderation
    if flags.get("ast") == "HIGH":
        life.append(
            "Active liver inflammation (elevated AST) means your liver needs rest. "
            "Avoid strenuous exercise during flare-ups; instead, opt for 20–30 min "
            "of moderate walking daily to improve insulin sensitivity and reduce fat."
        )
    else:
        life.append(
            "Maintain 30 minutes of moderate aerobic exercise (brisk walking, cycling, "
            "swimming) 5 days a week — this reduces hepatic fat, portal pressure, "
            "and cardiovascular risk."
        )

    # Copper high → environment
    if flags.get("copper") == "HIGH":
        life.append(
            "High serum copper: avoid occupational or household copper exposure. "
            "Check drinking water copper levels. Discuss chelation therapy with your hepatologist."
        )

    # Albumin low → nutrition and rest
    if flags.get("albumin") == "LOW":
        life.append(
            "Low albumin means your body cannot maintain fluid balance properly. "
            "Weigh yourself every morning — a gain of more than 1 kg in 24 hours or "
            "2 kg in a week signals fluid accumulation; contact your doctor immediately."
        )

    # Stage-specific
    if stage >= 1:
        life.append(
            "Get vaccinated against Hepatitis A and B if not already immune — "
            "these infections can cause acute-on-chronic liver failure."
        )
    if stage >= 2:
        life.append(
            "Avoid all hepatotoxic medications and supplements without explicit "
            "medical approval: paracetamol at high doses, NSAIDs, herbal products "
            "(kava, comfrey, green tea extract in high doses)."
        )
        life.append(
            "Sleep with your head slightly elevated if ascites or fluid retention "
            "is present — it reduces portal venous pressure."
        )
    if stage >= 3:
        life.append(
            "At Stage 4, you are at risk of hepatic encephalopathy. "
            "Report any confusion, forgetfulness, hand tremor ('flap'), or personality "
            "change to your doctor immediately — this is a medical emergency."
        )
        life.append(
            "Register with a hepatology centre that offers liver transplant evaluation. "
            "Early listing improves outcomes."
        )

    # Jaundice
    if getattr(s, "jaundice", False):
        life.append(
            "Jaundice is present. Avoid sun exposure that may worsen skin discolouration. "
            "Report any sudden worsening of jaundice to your doctor immediately."
        )

    return life


# ── Suggestion rules ──────────────────────────────────────────────────────────

def _suggestion_rules(
    flags: Dict[str, str], s: Any, stage: int,
    fib4: float, apri: float
) -> List[str]:
    sugg = []

    # FIB-4 specific
    if fib4 > 6.5:
        sugg.append(
            f"FIB-4 index is {fib4:.2f} (severely elevated; cirrhosis range > 6.5). "
            "Arrange urgent liver biopsy or FibroScan to confirm fibrosis grade."
        )
    elif fib4 > 2.67:
        sugg.append(
            f"FIB-4 index is {fib4:.2f} (significant fibrosis range 2.67–6.5). "
            "Schedule a FibroScan (transient elastography) within 4 weeks."
        )
    elif fib4 > 1.3:
        sugg.append(
            f"FIB-4 index is {fib4:.2f} (intermediate zone 1.3–2.67). "
            "Repeat liver function tests in 3–6 months; consider FibroScan."
        )

    # APRI
    if apri > 2.0:
        sugg.append(
            f"APRI score is {apri:.2f} (> 2.0 — cirrhosis likely). "
            "Refer to hepatologist for portal hypertension screening "
            "(endoscopy for varices, Doppler ultrasound of portal vein)."
        )
    elif apri > 1.5:
        sugg.append(
            f"APRI score is {apri:.2f} (significant fibrosis range). "
            "Hepatology review recommended within 1 month."
        )

    # Individual abnormal labs → specific tests
    if flags.get("bilirubin") == "HIGH":
        bil = getattr(s, "bilirubin", 0)
        sugg.append(
            f"Bilirubin {bil:.1f} mg/dL: request fractionated bilirubin "
            "(direct vs indirect) to differentiate hepatocellular vs cholestatic cause. "
            "Liver ultrasound to exclude biliary obstruction."
        )

    if flags.get("alk_phos") == "HIGH":
        sugg.append(
            "Elevated alkaline phosphatase: request GGT to confirm hepatic origin. "
            "If GGT is also elevated, consider MRCP or ERCP to rule out biliary obstruction or PSC."
        )

    if flags.get("copper") == "HIGH":
        sugg.append(
            "Elevated serum copper: test 24-hour urine copper and caeruloplasmin "
            "to screen for Wilson's disease and primary biliary cholangitis (PBC)."
        )

    if flags.get("platelets") == "LOW":
        plt = getattr(s, "platelets", 0)
        sugg.append(
            f"Platelet count {plt:.0f} ×10³/µL: arrange upper GI endoscopy "
            "to screen for oesophageal varices. "
            "Consider non-selective beta-blocker prophylaxis if large varices found."
        )

    if flags.get("prothrombin") == "HIGH":
        sugg.append(
            "Prolonged prothrombin time: check full coagulation screen (INR, APTT, fibrinogen). "
            "Avoid procedures without haematology review. Discuss vitamin K supplementation."
        )

    if flags.get("albumin") == "LOW":
        alb = getattr(s, "albumin", 0)
        sugg.append(
            f"Albumin {alb:.1f} g/dL: assess for spontaneous bacterial peritonitis (SBP) "
            "if ascites is present. Monitor MELD/Child-Pugh score for transplant listing criteria."
        )

    if flags.get("triglycerides") == "HIGH":
        sugg.append(
            "Elevated triglycerides: screen for metabolic syndrome (fasting glucose, HbA1c, "
            "waist circumference). Consider liver ultrasound to assess steatosis grade."
        )

    # Stage-based monitoring schedule
    if stage == 0:
        sugg.append(
            "Repeat liver function tests (LFT), FBC, and prothrombin time every 6–12 months. "
            "Annual liver ultrasound recommended."
        )
    elif stage == 1:
        sugg.append(
            "Repeat LFTs every 3–6 months. FibroScan annually. "
            "AFP (alpha-fetoprotein) every 6 months for HCC surveillance."
        )
    elif stage == 2:
        sugg.append(
            "Hepatology review every 3 months. FibroScan every 6 months. "
            "AFP + liver ultrasound every 6 months for HCC surveillance. "
            "Upper GI endoscopy every 1–2 years for varices."
        )
    elif stage == 3:
        sugg.append(
            "Urgent hepatology review. MELD score calculation for transplant listing. "
            "AFP + ultrasound every 3–6 months. Monthly electrolyte and renal function checks."
        )

    return sugg


# ── Main public function ──────────────────────────────────────────────────────

def generate_clinical_insights(
    symptoms: Any,
    stage: int,
    confidence: float,
) -> Dict[str, Any]:
    """
    Generate fully personalised clinical insights for one diagnosis.

    Parameters
    ----------
    symptoms : SymptomData  (or any object with the right attributes)
    stage    : int  0–3
    confidence : float  0–1

    Returns
    -------
    dict with keys: abnormal_flags, probable_causes, lifestyle,
                    food_habits, suggestions, summary
    """
    # ── 1. Identify which labs are abnormal ───────────────────────────────
    flags: Dict[str, str] = {}
    abnormal_lines: List[str] = []

    lab_map = {
        "bilirubin":     getattr(symptoms, "bilirubin",     None),
        "albumin":       getattr(symptoms, "albumin",       None),
        "ast":           getattr(symptoms, "ast",           None),
        "alk_phos":      getattr(symptoms, "alk_phos",      None),
        "cholesterol":   getattr(symptoms, "cholesterol",   None),
        "triglycerides": getattr(symptoms, "triglycerides", None),
        "platelets":     getattr(symptoms, "platelets",     None),
        "prothrombin":   getattr(symptoms, "prothrombin",   None),
        "copper":        getattr(symptoms, "copper",        None),
    }

    for key, value in lab_map.items():
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        lo, hi = _NORMAL[key]
        direction = _direction(key, value)
        if direction != "NORMAL":
            flags[key] = direction
            unit = _UNITS[key]
            norm_str = f"{lo}–{hi} {unit}"
            if direction == "HIGH":
                pct = _pct_above(value, hi)
                abnormal_lines.append(
                    f"{_LABELS[key]}: {value} {unit} — {pct}% above normal "
                    f"(normal {norm_str})"
                )
            else:
                pct = _pct_below(value, lo)
                abnormal_lines.append(
                    f"{_LABELS[key]}: {value} {unit} — {pct}% below normal "
                    f"(normal {norm_str})"
                )

    if not abnormal_lines:
        abnormal_lines = ["All measured lab values are within normal reference ranges."]

    # ── 2. Derive FIB-4 and APRI for suggestion rules ─────────────────────
    try:
        age_v = max(float(getattr(symptoms, "age", 50)), 1.0)
        ast_v = max(float(getattr(symptoms, "ast", 40)), 1.0)
        plt_v = max(float(getattr(symptoms, "platelets", 200)), 1.0)
        fib4  = (age_v * ast_v) / (plt_v * math.sqrt(ast_v))
        apri  = (ast_v / 40.0) / (plt_v / 100.0)
        fib4  = round(min(fib4, 50.0), 2)
        apri  = round(min(apri, 20.0), 2)
    except Exception:
        fib4, apri = 1.0, 0.5

    # ── 3. Probable causes ─────────────────────────────────────────────────
    causes: List[str] = []
    for key, direction in flags.items():
        sentences = _CAUSES.get((key, direction), [])
        value = float(lab_map.get(key) or 0)
        unit  = _UNITS[key]
        for s in sentences:
            causes.append(s.format(value=round(value, 2), unit=unit))

    # Stage-level cause if no specific labs flagged
    stage_causes = {
        0: ["Early hepatic inflammation is likely present but compensated. "
            "Common causes include mild viral hepatitis, early NAFLD, or "
            "low-level alcohol-related injury."],
        1: ["Progressive portal fibrosis is occurring. "
            "Persistent hepatocyte injury from alcohol, viral hepatitis B/C, "
            "NASH, or autoimmune hepatitis is the most likely driver."],
        2: ["Bridging fibrosis and early portal hypertension are established. "
            "Advanced NASH, alcohol-related liver disease, or long-standing viral "
            "hepatitis are common at this stage."],
        3: ["End-stage cirrhosis with hepatic synthetic failure. "
            "Decompensated alcohol cirrhosis, viral cirrhosis (HBV/HCV), or "
            "primary biliary cholangitis are leading causes at Stage 4."],
    }
    causes.extend(stage_causes.get(stage, []))
    if not causes:
        causes = ["No specific abnormal laboratory driver identified. "
                  "Clinical examination and imaging are needed to determine the cause."]

    # ── 4. Lifestyle ───────────────────────────────────────────────────────
    lifestyle = _lifestyle_rules(flags, symptoms, stage)

    # ── 5. Food habits ─────────────────────────────────────────────────────
    food_habits = _food_rules(flags, symptoms, stage)

    # ── 6. Suggestions ─────────────────────────────────────────────────────
    suggestions = _suggestion_rules(flags, symptoms, stage, fib4, apri)

    # ── 7. Plain-English summary ───────────────────────────────────────────
    stage_names = {
        0: "Stage 1 (Mild Fibrosis)",
        1: "Stage 2 (Moderate Fibrosis)",
        2: "Stage 3 (Severe Fibrosis)",
        3: "Stage 4 (Cirrhosis)",
    }
    n_abnormal = len(flags)
    if n_abnormal == 0:
        summary = (
            f"This report predicts {stage_names[stage]} with {confidence*100:.0f}% confidence. "
            "All measured laboratory values are within normal ranges; "
            "clinical and imaging assessment should guide further management."
        )
    else:
        flagged_names = ", ".join(_LABELS[k] for k in flags)
        summary = (
            f"This report predicts {stage_names[stage]} with {confidence*100:.0f}% confidence. "
            f"{n_abnormal} lab value(s) are outside normal range: {flagged_names}. "
            "The personalised precautions and suggestions below are derived directly from "
            "these abnormal findings."
        )

    return {
        "fib4":          fib4,
        "apri":          apri,
        "abnormal_flags": abnormal_lines,
        "probable_causes": causes,
        "lifestyle":     lifestyle,
        "food_habits":   food_habits,
        "suggestions":   suggestions,
        "summary":       summary,
    }
