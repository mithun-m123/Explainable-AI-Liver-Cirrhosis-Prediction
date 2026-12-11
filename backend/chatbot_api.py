"""
LiverAI Medical Chatbot — v3
-----------------------------
Intelligent assistant for the Explainable AI Liver Cirrhosis Prediction platform.

Scope (STRICT):
  1. Liver cirrhosis — disease, causes, symptoms, stages, complications, prevention, treatment
  2. Lab values and medical terms used in the application
  3. Dashboard navigation and application features
  4. Prediction results, confidence scores, risk levels
  5. SHAP, LIME, Grad-CAM explainability
  6. ML/DL models (XGBoost, LightGBM, RF, EfficientNet)
  7. Clinical scores: FIB-4, APRI, ALBI

Off-topic questions are politely refused and redirected.
Groq LLM fallback if GROQ_API_KEY is set (strict system prompt enforces topic restriction).
"""

import os
import logging
import re
import importlib.util
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Optional: Groq LLM ────────────────────────────────────────────────────────
GROQ_AVAILABLE = importlib.util.find_spec("groq") is not None
if GROQ_AVAILABLE:
    try:
        from groq import Groq
    except Exception:
        Groq = None
        GROQ_AVAILABLE = False
else:
    Groq = None

# ─────────────────────────────────────────────────────────────────────────────
# OFF-TOPIC DETECTION
# Patterns that clearly indicate questions outside our scope.
# These are checked BEFORE knowledge base lookup.
# ─────────────────────────────────────────────────────────────────────────────
OFF_TOPIC_PATTERNS = [
    # Politics / geography
    r"\b(prime minister|president|parliament|government|election|capital city|country|nation)\b",
    r"\b(who (is|was) the (leader|president|pm|prime|chancellor))\b",
    # Entertainment / sport
    r"\b(movie|film|actor|actress|cricket|football|ipl|nba|oscar|grammy|celebrity|singer|song)\b",
    r"\b(who (won|is winning)|latest episode|release date)\b",
    # General science / math not related to liver
    r"\b(pythagorean|einstein|newton|quantum|relativity|black hole|solar system|planet|galaxy)\b",
    r"\b(calculate [0-9]|what is [0-9]+\s*[\+\-\*\/])\b",
    # Cooking / food / lifestyle
    r"\b(recipe|cook|ingredient|restaurant|cuisine|dish|meal|pasta|pizza|burger|cake)\b",
    r"\b(fashion|clothing|dress|shoes|makeup|beauty tip)\b",
    # Technology / coding outside the app
    r"\b(iphone|android|windows|linux|minecraft|gaming|coding tutorial|javascript tutorial|python tutorial)\b",
    r"\b(bubble sort|quick sort|merge sort|binary search|linked list|data structure)\b",
    r"\b(sorting algorithm|search algorithm|programming language|html tutorial|css tutorial)\b",
    # Finance
    r"\b(stock market|bitcoin|crypto|investment|forex|share price|mutual fund|nifty|sensex|nasdaq)\b",
    r"\b(stock price of|price of apple|price of google|market cap)\b",
    # Casual / unrelated questions
    r"\b(joke|funny|laugh|dating|relationship|love|romance)\b",
    r"\b(weather|forecast|temperature today|humidity)\b",
    r"\b(translate|grammar|essay|poem|story writing)\b",
    # General knowledge
    r"\b(capital of|population of|area of|flag of|currency of)\b",
    r"\b(world war|history of|who invented|who discovered)\b",
]
_OFF_TOPIC_RE = [re.compile(p, re.IGNORECASE) for p in OFF_TOPIC_PATTERNS]

# Words that override off-topic detection (always relevant to liver/app)
# NOTE: short words like "ast", "lab", "scan", "risk" are intentionally excluded
# to avoid false overrides (e.g. "pasta" contains "ast", "scandal" contains "scan")
LIVER_OVERRIDE_WORDS = {
    "liver", "cirrhosis", "fibrosis", "hepat", "bilirubin", "albumin",
    "sgot", "alk_phos", "platelet", "prothrombin", "copper", "cholesterol",
    "ascites", "edema", "jaundice", "hepatomegaly", "spiders", "portal hypertension",
    "shap value", "lime explanation", "gradcam", "xgboost", "lightgbm",
    "liver prediction", "liver stage", "liver model",
    "fib4", "fib-4", "apri score", "albi grade",
    "liver mri", "liver ultrasound", "liver scan", "liver ct",
    "lab report", "lab value", "blood test liver",
    "mode 1", "mode 2", "liverai", "liver disease",
    "hepatic encephalopathy", "oesophageal varices", "liver transplant",
    "hepatitis b", "hepatitis c", "nafld", "nash", "pbc",
    "cholestasis", "splenomegaly", "portal", "liver function",
    "liver cirrhosis", "liver fibrosis", "metavir",
}

# ─────────────────────────────────────────────────────────────────────────────
# KNOWLEDGE BASE
# Each entry: answer + keyword list + optional semantic_phrases list
# semantic_phrases are natural-language variants matched by substring
# ─────────────────────────────────────────────────────────────────────────────
KB: Dict[str, Dict] = {

    # ── Greeting ──────────────────────────────────────────────────────────────
    "greeting": {
        "answer": (
            "Hello! I'm the LiverAI Assistant — your specialist guide for this "
            "Explainable AI Liver Cirrhosis Prediction platform.\n\n"
            "I can help you with:\n"
            "  🫀 Liver cirrhosis — stages, symptoms, causes, complications, treatments\n"
            "  🧪 Lab values — Bilirubin, Albumin, AST, Platelets and what they mean\n"
            "  🤖 AI models — XGBoost, LightGBM, how the ensemble predicts your stage\n"
            "  📊 Clinical scores — FIB-4, APRI, ALBI explained\n"
            "  🔍 Explainability — SHAP values, LIME, Grad-CAM heatmaps\n"
            "  📱 App guidance — Mode 1/2, results page, dashboard, PDF reports\n\n"
            "What would you like to know?"
        ),
        "keywords": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "start", "help", "what can you do"],
        "semantic_phrases": ["who are you", "what are you", "what do you do", "how can you help"],
    },

    # ── Disease overview ──────────────────────────────────────────────────────
    "what_is_cirrhosis": {
        "answer": (
            "Liver cirrhosis is the irreversible scarring (fibrosis) of the liver caused by "
            "long-term damage. Healthy liver tissue is replaced by scar tissue, impairing the "
            "liver's ability to filter blood, process nutrients, and make proteins.\n\n"
            "Key facts:\n"
            "  • It develops slowly over years — often without symptoms in early stages\n"
            "  • Cirrhosis is the end-stage of chronic liver disease\n"
            "  • Once established, the scarring itself cannot be reversed, but progression\n"
            "    can be slowed or stopped with treatment\n\n"
            "Common causes: Chronic alcohol use, Hepatitis B/C, NAFLD/NASH (fatty liver),\n"
            "Primary Biliary Cholangitis (PBC — the disease in our training dataset)\n\n"
            "Progression: Fibrosis → Cirrhosis → Complications (ascites, varices, liver failure)"
        ),
        "keywords": ["cirrhosis", "what is cirrhosis", "liver disease", "liver cirrhosis", "what is liver", "define cirrhosis"],
        "semantic_phrases": ["tell me about liver cirrhosis", "explain cirrhosis", "what is liver cirrhosis", "liver scarring"],
    },

    # ── Stages ────────────────────────────────────────────────────────────────
    "stages": {
        "answer": (
            "This LiverAI system classifies liver fibrosis into 4 stages (METAVIR system):\n\n"
            "Stage 1 — Mild Fibrosis (F1)\n"
            "  • Early scarring around portal tracts; no bridges\n"
            "  • Usually no symptoms; liver function near-normal\n"
            "  • Model F1-score: ~86%\n\n"
            "Stage 2 — Moderate Fibrosis (F2)\n"
            "  • Scarring with occasional septa (bridges)\n"
            "  • Mild fatigue, occasional discomfort may appear\n"
            "  • Model F1-score: ~84%\n\n"
            "Stage 3 — Severe Fibrosis (F3)\n"
            "  • Numerous septa, approaching cirrhosis\n"
            "  • Noticeable symptoms; specialist review essential\n"
            "  • Model F1-score: ~83%\n\n"
            "Stage 4 — Cirrhosis (F4)\n"
            "  • Full cirrhosis; permanent structural damage\n"
            "  • High risk of life-threatening complications\n"
            "  • Model F1-score: ~95% ← most accurately detected\n\n"
            "In the Results page: your predicted stage is shown with a confidence %, "
            "risk level (Low / Medium / High / Critical), and a SHAP breakdown."
        ),
        "keywords": ["stage", "stages", "f1", "f2", "f3", "f4", "fibrosis stage", "mild", "moderate", "severe", "metavir"],
        "semantic_phrases": ["what are the stages", "explain the stages", "what does stage mean", "stages of liver", "cirrhosis stages"],
    },

    # ── Symptoms ──────────────────────────────────────────────────────────────
    "symptoms": {
        "answer": (
            "Symptoms of liver cirrhosis used in LiverAI's Mode 1 assessment:\n\n"
            "Early (F1-F2):\n"
            "  • Fatigue & weakness — the most common first sign\n"
            "  • Loss of appetite and unintentional weight loss\n"
            "  • Mild right-side abdominal discomfort\n\n"
            "Progressive (F2-F3):\n"
            "  • Jaundice — yellow skin/eyes (excess bilirubin)\n"
            "  • Ascites — abdominal fluid buildup\n"
            "  • Spider angiomas — spider-shaped vessels on skin\n"
            "  • Hepatomegaly — enlarged, palpable liver\n"
            "  • Oedema — leg/ankle swelling\n\n"
            "Advanced (F4):\n"
            "  • Hepatic encephalopathy — confusion, personality change\n"
            "  • Easy bruising and prolonged bleeding\n"
            "  • Dark urine, pale/clay stools\n"
            "  • Muscle wasting\n\n"
            "Tip: In Mode 1, click the ⓘ icon next to each symptom for a clinical explanation."
        ),
        "keywords": ["symptom", "symptoms", "signs", "jaundice", "fatigue", "ascites", "edema", "hepatomegaly", "spider angioma", "weight loss"],
        "semantic_phrases": ["what are the symptoms", "signs of cirrhosis", "how does cirrhosis feel", "symptoms of liver disease"],
    },

    # ── Causes ────────────────────────────────────────────────────────────────
    "causes": {
        "answer": (
            "Main causes of liver cirrhosis:\n\n"
            "1. Chronic alcohol use — damages liver cells over years (>14 units/week)\n"
            "2. Hepatitis C — chronic infection causes progressive fibrosis (20-30 yrs)\n"
            "3. Hepatitis B — especially without vaccination; can progress rapidly\n"
            "4. NAFLD/NASH — non-alcoholic fatty liver, linked to obesity and diabetes\n"
            "5. Primary Biliary Cholangitis (PBC) — autoimmune bile duct destruction\n"
            "   (This is the disease in the Mayo Clinic dataset our AI is trained on)\n"
            "6. Autoimmune hepatitis\n"
            "7. Genetic: Wilson's disease (copper overload), haemochromatosis (iron overload)\n"
            "8. Drug-induced liver injury (paracetamol overdose, methotrexate)\n\n"
            "The FIB-4 and APRI scores in our model were validated primarily for Hepatitis B/C."
        ),
        "keywords": ["cause", "causes", "why", "reason", "alcohol", "hepatitis", "fatty liver", "nafld", "pbc", "wilson", "haemochromatosis"],
        "semantic_phrases": ["what causes cirrhosis", "reason for liver disease", "why does cirrhosis happen", "how do you get cirrhosis"],
    },

    # ── Complications ─────────────────────────────────────────────────────────
    "complications": {
        "answer": (
            "Complications of advanced liver cirrhosis (Stage 3-4):\n\n"
            "Portal hypertension complications:\n"
            "  • Varices — enlarged veins in oesophagus/stomach that can rupture and bleed\n"
            "  • Ascites — fluid accumulation in the abdomen\n"
            "  • Splenomegaly — enlarged spleen, lowers platelet count\n\n"
            "Liver function failure:\n"
            "  • Hepatic encephalopathy — brain dysfunction from ammonia buildup\n"
            "  • Coagulopathy — abnormal clotting (elevated prothrombin time)\n"
            "  • Hypoalbuminaemia — low albumin causing generalised oedema\n"
            "  • Jaundice — from bilirubin processing failure\n\n"
            "Malignancy risk:\n"
            "  • Hepatocellular carcinoma (HCC) — liver cancer, 2-4% annual risk in cirrhosis\n"
            "  • Regular ultrasound + AFP every 6 months is recommended\n\n"
            "⚠️ These complications are medical emergencies. Seek immediate care if you "
            "experience vomiting blood, black stools, or sudden confusion."
        ),
        "keywords": ["complication", "complications", "varices", "encephalopathy", "ascites complication", "hcc", "liver cancer", "portal hypertension"],
        "semantic_phrases": ["what complications", "what can go wrong", "dangers of cirrhosis", "risks of cirrhosis", "serious problems liver"],
    },

    # ── Risk factors ──────────────────────────────────────────────────────────
    "risk_factors": {
        "answer": (
            "Risk factors for developing liver cirrhosis:\n\n"
            "Modifiable (can be changed):\n"
            "  • Heavy alcohol use (most preventable cause)\n"
            "  • Obesity and type 2 diabetes (→ NAFLD/NASH)\n"
            "  • Unprotected sex or sharing needles (→ Hepatitis B/C)\n"
            "  • Certain medications in high doses\n\n"
            "Non-modifiable:\n"
            "  • Family history of liver disease\n"
            "  • Genetic conditions (Wilson's disease, haemochromatosis)\n"
            "  • Age — fibrosis progresses faster in older patients\n"
            "  • Sex — PBC predominantly affects women (89% in our dataset)\n\n"
            "Risk scores used in LiverAI:\n"
            "  • FIB-4 > 2.67 = high risk of advanced fibrosis\n"
            "  • APRI > 2.0 = cirrhosis likely\n"
            "  • ALBI Grade 3 = severe liver function impairment"
        ),
        "keywords": ["risk", "risk factor", "risk factors", "who is at risk", "prone to", "likely to get", "vulnerable"],
        "semantic_phrases": ["who gets cirrhosis", "am i at risk", "what are the risk factors", "risk of cirrhosis"],
    },

    # ── Prevention ────────────────────────────────────────────────────────────
    "prevention": {
        "answer": (
            "How to prevent or slow liver cirrhosis:\n\n"
            "Primary prevention:\n"
            "  • Vaccinate against Hepatitis A and B\n"
            "  • Limit alcohol: < 14 units/week (women), < 21/week (men)\n"
            "  • Maintain healthy weight — BMI < 25 reduces NAFLD risk\n"
            "  • Avoid sharing needles or unprotected sex (Hepatitis C)\n"
            "  • Take medications only as prescribed\n\n"
            "Early detection (reduces progression):\n"
            "  • Regular liver function tests if you have risk factors\n"
            "  • FIB-4 screening every 2 years for at-risk patients\n"
            "  • Non-invasive FibroScan (transient elastography) as biopsy alternative\n\n"
            "If already diagnosed:\n"
            "  • Complete alcohol abstinence — even small amounts accelerate progression\n"
            "  • Coffee (2-4 cups/day) has shown liver-protective effects in multiple studies\n"
            "  • Low-sodium diet to prevent ascites\n"
            "  • Regular hepatology follow-up"
        ),
        "keywords": ["prevent", "prevention", "avoid", "reduce risk", "stop cirrhosis", "lifestyle", "vaccination", "alcohol limit"],
        "semantic_phrases": ["how to prevent cirrhosis", "can cirrhosis be prevented", "how to avoid liver disease", "prevention tips"],
    },

    # ── Treatment ─────────────────────────────────────────────────────────────
    "treatment": {
        "answer": (
            "Treatment approaches by stage:\n\n"
            "Stage 1-2 (Mild-Moderate Fibrosis):\n"
            "  • Treat the underlying cause:\n"
            "    - Antivirals for Hepatitis B/C\n"
            "    - Ursodeoxycholic acid (UDCA) for PBC\n"
            "    - Complete abstinence from alcohol\n"
            "  • Healthy diet, weight management, regular monitoring\n\n"
            "Stage 3 (Severe Fibrosis):\n"
            "  • Above + specialist hepatology care\n"
            "  • Endoscopy to screen for oesophageal varices\n"
            "  • Non-selective beta-blockers for portal hypertension\n\n"
            "Stage 4 (Cirrhosis):\n"
            "  • Diuretics (spironolactone + furosemide) for ascites\n"
            "  • Lactulose + rifaximin for hepatic encephalopathy\n"
            "  • MELD score evaluation for liver transplant listing\n"
            "  • Ultrasound + AFP every 6 months for HCC surveillance\n\n"
            "⚠️ This is educational information only. Your hepatologist will tailor treatment "
            "to your specific diagnosis, stage, and co-morbidities."
        ),
        "keywords": ["treatment", "treat", "cure", "medication", "medicine", "therapy", "transplant", "udca", "beta blocker", "diuretic"],
        "semantic_phrases": ["how is cirrhosis treated", "treatment for liver disease", "what medicine for cirrhosis", "can cirrhosis be cured"],
    },

    # ── Lab values ────────────────────────────────────────────────────────────
    "bilirubin": {
        "answer": (
            "Bilirubin — what it is and what it means in LiverAI:\n\n"
            "Bilirubin is a yellow pigment from red blood cell breakdown. "
            "The liver processes and excretes it in bile.\n\n"
            "Normal range: 0.2–1.2 mg/dL\n"
            "In this PBC dataset: 0.3–28.0 mg/dL\n\n"
            "Elevated bilirubin = liver cannot process it:\n"
            "  > 2.5 mg/dL → visible jaundice (yellow skin/eyes)\n"
            "  > 5 mg/dL   → significant liver impairment\n"
            "  > 10 mg/dL  → severe disease\n\n"
            "In the SHAP chart, a high bilirubin value will often appear as one of the top "
            "features pushing the prediction toward Stage 3 or 4.\n\n"
            "Feature importance in XGBoost model: 0.1073 (2nd most important feature)"
        ),
        "keywords": ["bilirubin", "bili", "yellow", "jaundice bilirubin"],
        "semantic_phrases": ["what is bilirubin", "high bilirubin", "bilirubin level", "bilirubin in liver"],
    },

    "albumin": {
        "answer": (
            "Albumin — what it is and what it means in LiverAI:\n\n"
            "Albumin is a protein made exclusively by the liver. It keeps fluid inside "
            "blood vessels and transports hormones and drugs.\n\n"
            "Normal range: 3.5–5.0 g/dL\n"
            "Low in cirrhosis: can fall below 2.8 g/dL\n\n"
            "Low albumin means:\n"
            "  • The liver is failing to produce enough protein\n"
            "  • Fluid leaks out of blood vessels → oedema, ascites\n\n"
            "Albumin is used in the ALBI formula:\n"
            "  ALBI = log10(Bilirubin × 17.1) × 0.66 + Albumin × (−0.085)\n\n"
            "In SHAP results: low albumin typically appears as a strong feature pushing "
            "predictions toward higher stages."
        ),
        "keywords": ["albumin", "protein albumin", "low albumin", "serum albumin"],
        "semantic_phrases": ["what is albumin", "albumin level", "low albumin meaning", "albumin in liver disease"],
    },

    "ast_sgot": {
        "answer": (
            "AST (Aspartate Aminotransferase) / SGOT — a liver damage marker:\n\n"
            "AST is an enzyme released into the blood when liver cells are damaged.\n\n"
            "Normal range: 10–40 U/L\n"
            "In this dataset: up to 460 U/L\n\n"
            "Elevated AST = active liver cell injury\n\n"
            "AST is used in two key clinical scores computed in this app:\n"
            "  FIB-4 = (Age × AST) / (Platelets × √AST)\n"
            "  APRI  = (AST / 40) / (Platelets / 100)\n\n"
            "AST vs ALT: Both are liver enzymes. AST > 2× ALT ratio often suggests "
            "alcoholic liver disease."
        ),
        "keywords": ["ast", "sgot", "aspartate", "aminotransferase", "sgot meaning", "alt ast"],
        "semantic_phrases": ["what is ast", "what is sgot", "high ast", "ast level", "liver enzyme"],
    },

    "platelets": {
        "answer": (
            "Platelets — blood cells for clotting, important in cirrhosis:\n\n"
            "Normal range: 150–400 ×10³/µL\n"
            "In this dataset: 62–563 ×10³/µL\n\n"
            "Why platelets drop in cirrhosis:\n"
            "  Portal hypertension enlarges the spleen, which traps platelets\n"
            "  → thrombocytopenia (low platelet count)\n\n"
            "Low platelets (< 150) = significant portal hypertension / advanced disease\n\n"
            "IMPORTANT for entering data in LiverAI:\n"
            "  Enter platelets in ×10³/µL (e.g., enter 251 for 251,000/µL)\n\n"
            "Platelets appear in both FIB-4 and APRI formulas — low platelets drive "
            "both scores higher, indicating worse disease."
        ),
        "keywords": ["platelet", "platelets", "platelet count", "low platelets", "thrombocytopenia"],
        "semantic_phrases": ["what are platelets", "platelet level", "platelet count liver", "low platelet count"],
    },

    "alkaline_phosphatase": {
        "answer": (
            "Alkaline Phosphatase (ALP / Alk_Phos) — bile duct marker:\n\n"
            "ALP is an enzyme that rises significantly when bile ducts are obstructed "
            "or inflamed.\n\n"
            "Normal range: 44–147 U/L\n"
            "In this PBC dataset: up to 13,862 U/L — values far above normal are expected\n\n"
            "High ALP indicates:\n"
            "  • Bile duct obstruction or cholestasis\n"
            "  • Often the FIRST lab value to rise in PBC (before symptoms)\n"
            "  • Also elevated in bone disease (interpret with GGT)\n\n"
            "In SHAP charts: elevated Alk_Phos may push the prediction toward early stages "
            "in PBC patients because it reflects bile duct disease, not end-stage failure."
        ),
        "keywords": ["alkaline phosphatase", "alp", "alk_phos", "alk phos", "bile duct enzyme"],
        "semantic_phrases": ["what is alkaline phosphatase", "high alp", "alk phos meaning", "alkaline phosphatase liver"],
    },

    "prothrombin": {
        "answer": (
            "Prothrombin Time (PT) — clotting test reflecting liver function:\n\n"
            "The liver makes clotting factors. When it fails, blood takes longer to clot.\n\n"
            "Normal range: 11–13.5 seconds\n"
            "In this dataset: 8–18 seconds\n\n"
            "Prolonged PT (> 13.5 sec):\n"
            "  • Liver cannot make enough clotting factors\n"
            "  • Increased risk of spontaneous bleeding\n"
            "  • Component of Child-Pugh and MELD scoring systems\n\n"
            "In LiverAI: encoded as PT_proxy = Prothrombin / 11 (one of 22 features used)\n\n"
            "In SHAP: elevated PT usually shows as a feature pushing toward Stage 3-4."
        ),
        "keywords": ["prothrombin", "prothrombin time", "pt", "clotting time", "inr", "coagulation"],
        "semantic_phrases": ["what is prothrombin time", "pt elevated", "clotting test", "prothrombin liver"],
    },

    "copper": {
        "answer": (
            "Copper — a specific marker for cholestatic liver disease:\n\n"
            "Serum copper accumulates when bile flow is blocked (cholestasis).\n\n"
            "Normal range: 70–140 µg/dL\n"
            "In this PBC dataset: 4–590 µg/dL\n\n"
            "High copper = significant bile duct obstruction\n"
            "It's particularly elevated in Primary Biliary Cholangitis (PBC), "
            "the disease in our training dataset.\n\n"
            "Important distinction:\n"
            "  • High copper in PBC = secondary accumulation from bile obstruction\n"
            "  • Wilson's disease = genetic disorder of copper metabolism (different condition)"
        ),
        "keywords": ["copper", "copper level", "serum copper", "cholestasis copper"],
        "semantic_phrases": ["what is copper in liver", "high copper liver", "copper test"],
    },

    "cholesterol_triglycerides": {
        "answer": (
            "Cholesterol and Triglycerides in liver disease:\n\n"
            "Cholesterol:\n"
            "  Normal: < 200 mg/dL\n"
            "  In this PBC dataset: up to 1,775 mg/dL — very elevated values are expected\n"
            "  High cholesterol in PBC = bile duct obstruction prevents cholesterol excretion\n\n"
            "Triglycerides:\n"
            "  Normal: < 150 mg/dL\n"
            "  In this dataset: 20–600 mg/dL\n"
            "  Can be elevated in fatty liver disease (NAFLD)\n"
            "  May decrease in end-stage cirrhosis as the liver loses its synthetic function\n\n"
            "Both are included in the 22 features used by the LiverAI model."
        ),
        "keywords": ["cholesterol", "triglyceride", "triglycerides", "lipid", "fat liver"],
        "semantic_phrases": ["cholesterol and liver", "triglycerides meaning", "high cholesterol cirrhosis"],
    },

    # ── Clinical scores ───────────────────────────────────────────────────────
    "fib4": {
        "answer": (
            "FIB-4 Index — validated non-invasive fibrosis score:\n\n"
            "Formula: FIB-4 = (Age × AST) / (Platelets × √AST)\n\n"
            "Interpretation:\n"
            "  < 1.30   → Low risk — advanced fibrosis (F3-F4) unlikely\n"
            "  1.30–2.67 → Indeterminate — further testing needed\n"
            "  > 2.67   → High risk — advanced fibrosis likely\n\n"
            "Key facts:\n"
            "  • Validated in hepatitis C and B patients; now used broadly\n"
            "  • Combines simple clinical data — no biopsy needed\n"
            "  • Age and low platelets both push FIB-4 higher\n\n"
            "In LiverAI: computed automatically from your input and included as one "
            "of 22 training features. Also shown in SHAP importance charts."
        ),
        "keywords": ["fib4", "fib-4", "fib 4", "fibrosis 4", "fibrosis index", "fibrosis score"],
        "semantic_phrases": ["what is fib4", "fib-4 score", "fib4 interpretation", "fibrosis index explained"],
    },

    "apri": {
        "answer": (
            "APRI Score — AST-to-Platelet Ratio Index:\n\n"
            "Formula: APRI = (AST / 40) / (Platelets / 100)\n\n"
            "Interpretation:\n"
            "  < 0.5   → Significant fibrosis (≥F2) unlikely\n"
            "  0.5–1.5 → Indeterminate zone\n"
            "  > 1.5   → Significant fibrosis likely\n"
            "  > 2.0   → Cirrhosis (F4) likely\n\n"
            "Key facts:\n"
            "  • WHO-endorsed for resource-limited settings\n"
            "  • Simple and cheap — only needs AST and platelet count\n"
            "  • Less accurate than FIB-4 for staging, better for cirrhosis yes/no\n\n"
            "In LiverAI: computed automatically and included in the 22 training features."
        ),
        "keywords": ["apri", "apri score", "ast platelet", "ast to platelet"],
        "semantic_phrases": ["what is apri", "apri score explained", "apri interpretation", "apri liver"],
    },

    "albi": {
        "answer": (
            "ALBI Grade — Albumin-Bilirubin liver function score:\n\n"
            "Formula: ALBI = log10(Bilirubin × 17.1) × 0.66 + Albumin × (−0.085)\n\n"
            "Grades:\n"
            "  Grade 1 (≤ −2.60)         → Well-preserved liver function\n"
            "  Grade 2 (−2.60 to −1.39)  → Moderate impairment\n"
            "  Grade 3 (> −1.39)          → Severe impairment\n\n"
            "Advantages over Child-Pugh:\n"
            "  • Uses only objective lab values (no subjective assessments like ascites grade)\n"
            "  • Better at discriminating function within Child-Pugh class A\n"
            "  • Validated across hepatocellular carcinoma and PBC\n\n"
            "In LiverAI: computed automatically from Bilirubin and Albumin inputs."
        ),
        "keywords": ["albi", "albumin bilirubin", "albi grade", "albi score"],
        "semantic_phrases": ["what is albi", "albi explained", "albi grade meaning", "albi liver function"],
    },

    # ── AI models ─────────────────────────────────────────────────────────────
    "ai_models": {
        "answer": (
            "How the LiverAI prediction engine works:\n\n"
            "The system uses a weighted ensemble of 4 machine learning models:\n\n"
            "Model            | Weight | CV Accuracy\n"
            "XGBoost          |  30%   | 85.5%\n"
            "LightGBM         |  30%   | 85.9%\n"
            "HistGradBoosting |  25%   | 84.8%\n"
            "Random Forest    |  15%   | 82.8%\n\n"
            "Final prediction = weighted average of all 4 model probabilities\n\n"
            "Ensemble performance:\n"
            "  Test accuracy: 87.1%  |  AUC: 96.9%\n\n"
            "For images (Mode 2 scan upload):\n"
            "  EfficientNet-B0 (ImageNet pretrained) analyses the scan\n"
            "  Image contributes 25% weight; clinical ensemble contributes 75%\n\n"
            "Training data: 16,524 samples (4,131 per stage, balanced with SMOTENC)\n"
            "Features used: 22 (15 original + 7 clinical engineered scores)"
        ),
        "keywords": ["ai model", "machine learning", "xgboost", "lightgbm", "random forest", "ensemble", "how prediction works", "model", "prediction engine"],
        "semantic_phrases": ["how does the ai work", "how does the model work", "what models are used", "how is prediction made", "explain the ai"],
    },

    "accuracy": {
        "answer": (
            "LiverAI model accuracy:\n\n"
            "Overall test accuracy:   87.1%\n"
            "Weighted F1 score:       87.1%\n"
            "AUC-ROC (weighted OVR):  96.9%\n\n"
            "Per-stage F1 scores:\n"
            "  Stage 1 (Mild):      86%\n"
            "  Stage 2 (Moderate):  84%\n"
            "  Stage 3 (Severe):    83%\n"
            "  Stage 4 (Cirrhosis): 95% ← most confidently predicted\n\n"
            "Before improvements: 65.9% (baseline)\n"
            "Improvement achieved: +21.2%\n\n"
            "Hardest boundary: Stage 1 vs Stage 2 — bilirubin values differ by only "
            "0.03 mg/dL on average in training data. Even clinicians cannot reliably "
            "distinguish these without biopsy."
        ),
        "keywords": ["accuracy", "how accurate", "performance", "f1 score", "auc", "model performance"],
        "semantic_phrases": ["how accurate is the model", "what is the accuracy", "model accuracy", "prediction accuracy"],
    },

    # ── Explainability ────────────────────────────────────────────────────────
    "shap": {
        "answer": (
            "SHAP (SHapley Additive exPlanations) — how this app explains predictions:\n\n"
            "SHAP assigns each feature a score showing how much it influenced the "
            "prediction (positively or negatively) relative to the baseline.\n\n"
            "Reading the SHAP chart in the Results page:\n"
            "  • Red bars → feature pushed prediction toward a higher stage\n"
            "  • Blue bars → feature pushed prediction toward a lower stage\n"
            "  • Longer bar = stronger influence on this prediction\n\n"
            "Example:\n"
            "  Bilirubin = 14.5 mg/dL → +0.34 (toward Stage 4)\n"
            "  Albumin   = 2.1 g/dL   → +0.18 (toward Stage 4)\n"
            "  Age       = 45 years   → −0.09 (toward Stage 1)\n\n"
            "Technical detail: TreeExplainer is used (optimised for XGBoost, LightGBM, RF). "
            "SHAP values are computed individually per prediction, not globally."
        ),
        "keywords": ["shap", "shapley", "explainability", "xai", "feature importance", "explain prediction", "transparency"],
        "semantic_phrases": ["what is shap", "how does shap work", "explain the shap chart", "shap values meaning", "feature importance chart"],
    },

    "lime": {
        "answer": (
            "LIME (Local Interpretable Model-agnostic Explanations) — another XAI method:\n\n"
            "LIME explains individual predictions by fitting a simple, interpretable model "
            "(e.g., linear regression) around a specific data point.\n\n"
            "How it works:\n"
            "  1. Perturb the input features slightly around one patient's data\n"
            "  2. See how the prediction changes with each perturbation\n"
            "  3. Fit a linear model to approximate the AI locally\n"
            "  4. The linear model's coefficients = feature contributions\n\n"
            "LIME vs SHAP in LiverAI:\n"
            "  • SHAP is the primary explanation method (mathematically grounded)\n"
            "  • LIME is available as an alternative local explanation\n"
            "  • Both appear on the Results/Explanation page\n\n"
            "Both show WHICH lab values most influenced your prediction, "
            "but using different mathematical approaches."
        ),
        "keywords": ["lime", "local interpretable", "lime explanation", "lime xai"],
        "semantic_phrases": ["what is lime", "how does lime work", "lime vs shap", "lime explanation"],
    },

    "gradcam": {
        "answer": (
            "Grad-CAM (Gradient-weighted Class Activation Mapping) — image explanation:\n\n"
            "When you upload a liver scan (MRI/CT/Ultrasound) in Mode 2, Grad-CAM generates "
            "a coloured heatmap showing which regions of the scan drove the prediction.\n\n"
            "Reading the heatmap on the Results page:\n"
            "  • Red/hot → region was most important to the prediction\n"
            "  • Blue/cool → region had little influence\n"
            "  • Overlaid on your original scan image\n\n"
            "Technical detail:\n"
            "  • Uses the gradient of the predicted class score w.r.t. the last conv layer\n"
            "  • Applied to EfficientNet-B0 (the image classifier in this system)\n"
            "  • Image contributes 25% to the final prediction weight\n\n"
            "Limitation: Image model is currently trained on ultrasound images. "
            "MRI/CT predictions use the same model with lower accuracy for those modalities."
        ),
        "keywords": ["grad-cam", "gradcam", "heatmap", "image explanation", "grad cam", "visualisation scan"],
        "semantic_phrases": ["what is grad cam", "heatmap explained", "how to read the heatmap", "gradcam liver", "scan explanation"],
    },

    # ── App navigation / dashboard ────────────────────────────────────────────
    "dashboard": {
        "answer": (
            "Dashboard guide (for doctors and admins):\n\n"
            "The Dashboard page shows aggregated statistics across all diagnoses:\n\n"
            "Charts available:\n"
            "  • Risk Distribution — pie/bar chart of Stage 1-4 across all patients\n"
            "  • Diagnosis Trends — time-series of diagnoses per day/week/month\n"
            "  • Confidence Score Distribution — histogram of model confidence levels\n"
            "  • Per-user stats — number of diagnoses per patient (admin only)\n\n"
            "Access:\n"
            "  • Doctor role: can view all patients' statistics\n"
            "  • Admin role: full access + retrain model trigger\n"
            "  • Patient role: redirected to Diagnosis page (no dashboard access)\n\n"
            "The dashboard is built with Recharts and updates on each page load."
        ),
        "keywords": ["dashboard", "charts", "statistics", "analytics", "trends", "risk distribution"],
        "semantic_phrases": ["what is the dashboard", "dashboard guide", "how to use dashboard", "explain the charts"],
    },

    "results_page": {
        "answer": (
            "How to read the Results page after a diagnosis:\n\n"
            "Predicted Stage:\n"
            "  • Shown prominently (Stage 1 / 2 / 3 / 4)\n"
            "  • Risk level badge: Low / Medium / High / Critical\n\n"
            "Confidence Score:\n"
            "  • Percentage (0–100%) showing how certain the model is\n"
            "  • High confidence (>85%) = model strongly agrees across all 4 sub-models\n"
            "  • Low confidence (<65%) = models disagree; seek clinical confirmation\n\n"
            "Probability breakdown:\n"
            "  • Bar chart showing probability for each of the 4 stages\n"
            "  • e.g., Stage 4: 72%, Stage 3: 18%, Stage 2: 7%, Stage 1: 3%\n\n"
            "SHAP / LIME chart:\n"
            "  • Shows which lab values most influenced this specific prediction\n\n"
            "Recommendations:\n"
            "  • Auto-generated clinical recommendations based on predicted stage\n\n"
            "Download PDF:\n"
            "  • Full report with all values, prediction, explanation, and recommendations"
        ),
        "keywords": ["results", "result page", "prediction result", "confidence score", "risk level", "probability", "what does the result mean"],
        "semantic_phrases": ["how to read results", "what does confidence mean", "what does risk level mean", "explain the prediction", "results page guide"],
    },

    "mode1": {
        "answer": (
            "Mode 1 — Symptoms Only (Quick Screening):\n\n"
            "When to use: No blood test results available; just clinical signs.\n\n"
            "How to complete Mode 1:\n"
            "  1. Click 'Start This Assessment' under Mode 1\n"
            "  2. Enter demographics: Age, Biological Sex\n"
            "  3. Enter lifestyle factors: Fatigue level (1-10), Alcohol consumption, Weight loss\n"
            "  4. Check applicable symptoms:\n"
            "     • Abdominal Swelling, Loss of Appetite, Jaundice, Persistent Fever\n"
            "  5. Check clinical findings (from doctor's exam):\n"
            "     • Ascites, Hepatomegaly, Spider Angiomas\n"
            "  6. Select Edema level: None / Controlled / Overt\n"
            "  7. Click 'Run Diagnosis'\n\n"
            "ⓘ icon: Click it next to any field for a clinical explanation of what it means.\n\n"
            "Limitation: Mode 1 uses rule-based scoring — less accurate than Mode 2. "
            "Use Mode 2 whenever lab values are available."
        ),
        "keywords": ["mode 1", "symptoms only", "mode1", "symptom mode", "no lab", "quick screening"],
        "semantic_phrases": ["how to use mode 1", "mode 1 guide", "symptoms assessment", "mode 1 explained"],
    },

    "mode2": {
        "answer": (
            "Mode 2 — Lab Report or MRI (High Accuracy):\n\n"
            "When to use: You have blood test results or a liver scan image.\n\n"
            "Two options in Mode 2:\n\n"
            "Option A — Lab Report:\n"
            "  1. Click 'Lab Report'\n"
            "  2. Upload a photo/scan of your blood test report\n"
            "  3. Click 'Extract Lab Values from Image' (OCR reads the values automatically)\n"
            "  4. Review extracted values shown with 'OCR' badge\n"
            "  5. Click 'Run Diagnosis'\n\n"
            "Option B — MRI / CT / Ultrasound:\n"
            "  1. Click 'MRI / CT / Ultrasound'\n"
            "  2. Upload your liver scan image (JPG, PNG, BMP, max 10MB)\n"
            "  3. Click 'Run Diagnosis'\n\n"
            "Image is analysed by EfficientNet-B0 and contributes 25% to the prediction.\n"
            "OCR uses Tesseract. Tip: use a clear, shadow-free photo of the report."
        ),
        "keywords": ["mode 2", "mode2", "lab report mode", "mri mode", "upload lab", "upload scan", "lab or mri"],
        "semantic_phrases": ["how to use mode 2", "mode 2 guide", "lab report upload", "mri upload", "mode 2 explained"],
    },

    "ocr": {
        "answer": (
            "OCR (Optical Character Recognition) for lab reports:\n\n"
            "LiverAI can automatically extract lab values from a photo of your blood test.\n\n"
            "Step-by-step:\n"
            "  1. In Mode 2, select 'Lab Report'\n"
            "  2. Upload a clear photo/scan of the report\n"
            "  3. Click 'Extract Lab Values from Image'\n"
            "  4. The system extracts: Bilirubin, Albumin, AST, Alk Phosphatase, Copper,\n"
            "     Cholesterol, Triglycerides, Platelets, Prothrombin Time\n"
            "  5. Successfully extracted values show an 'OCR' badge in teal\n"
            "  6. Missing values are listed — these need manual correction\n\n"
            "Technology: Tesseract OCR via pytesseract\n"
            "Best results: Use a well-lit, flat, shadow-free photo. Avoid blurry images.\n"
            "Supported formats: JPG, PNG, BMP (max 15 MB)"
        ),
        "keywords": ["ocr", "extract lab", "lab report upload", "ocr report", "auto extract", "tesseract"],
        "semantic_phrases": ["how does ocr work", "how to upload lab report", "extract values from image", "ocr explained"],
    },

    "pdf_report": {
        "answer": (
            "PDF Report — downloadable diagnosis summary:\n\n"
            "After every diagnosis, LiverAI automatically generates a PDF report.\n\n"
            "What the PDF contains:\n"
            "  • Patient details and date/time of diagnosis\n"
            "  • All entered lab values or uploaded file reference\n"
            "  • Predicted stage with confidence score and risk level\n"
            "  • Probability breakdown for all 4 stages\n"
            "  • SHAP feature importance chart\n"
            "  • Clinical recommendations based on the stage\n"
            "  • Medical disclaimer\n\n"
            "How to download:\n"
            "  • On the Results page: click 'Download PDF Report' button\n"
            "  • In History page: click the download icon next to any past diagnosis\n"
            "  • In Reports page: browse all your generated reports\n\n"
            "Technology: fpdf2 library"
        ),
        "keywords": ["pdf", "report", "download report", "pdf report", "diagnosis report"],
        "semantic_phrases": ["how to download report", "download pdf", "what is in the report", "pdf explained"],
    },

    "history": {
        "answer": (
            "Diagnosis History page:\n\n"
            "The History page shows all your past diagnoses in chronological order.\n\n"
            "Each entry shows:\n"
            "  • Date and time of diagnosis\n"
            "  • Predicted stage and risk level\n"
            "  • Confidence score\n"
            "  • Assessment mode used (Mode 1 or Mode 2)\n\n"
            "Actions available:\n"
            "  • Click any entry to view full results and SHAP explanation\n"
            "  • Download PDF for any past diagnosis\n"
            "  • Doctors can view all patients' histories\n\n"
            "This is useful for tracking disease progression over multiple assessments."
        ),
        "keywords": ["history", "past diagnoses", "diagnosis history", "previous results"],
        "semantic_phrases": ["how to see history", "view past diagnoses", "diagnosis history", "previous predictions"],
    },

    "sidebar": {
        "answer": (
            "Navigation sidebar — how to get around LiverAI:\n\n"
            "The sidebar (left panel) contains:\n\n"
            "For Patients:\n"
            "  🏠 Home — login/register page\n"
            "  🩺 Diagnosis — start a new Mode 1 or Mode 2 assessment\n"
            "  📋 Results/History — view past diagnoses\n"
            "  📄 Reports — download PDF reports\n"
            "  💬 Chatbot — this assistant\n\n"
            "For Doctors/Admins (additional):\n"
            "  📊 Dashboard — aggregated analytics and charts\n"
            "  👥 Patients — view and manage patient list\n\n"
            "Collapse/expand: Click the menu icon in the top navigation bar.\n\n"
            "Roles:\n"
            "  Patient → own data only\n"
            "  Doctor  → all patients' data\n"
            "  Admin   → full access + model retraining trigger"
        ),
        "keywords": ["sidebar", "navigation", "menu", "how to navigate", "where to find", "pages"],
        "semantic_phrases": ["how to navigate", "what is in sidebar", "navigation guide", "where is the", "how to go to"],
    },

    # ── Doctor / Medical safety ───────────────────────────────────────────────
    "see_doctor": {
        "answer": (
            "When to consult a doctor about liver health:\n\n"
            "See a doctor soon (within days-weeks):\n"
            "  • Persistent fatigue lasting more than 4 weeks\n"
            "  • Yellowing of skin or eyes (jaundice)\n"
            "  • Unexplained weight loss > 5 kg\n"
            "  • Persistent abdominal discomfort\n\n"
            "See a doctor urgently (same day):\n"
            "  • Swollen abdomen that appeared suddenly\n"
            "  • Confusion, forgetfulness, or personality change\n\n"
            "Go to emergency immediately:\n"
            "  • Vomiting blood or dark coffee-ground vomit\n"
            "  • Black, tarry, or bloody stools\n"
            "  • Severe abdominal pain\n"
            "  • High fever with ascites\n"
            "  • Loss of consciousness\n\n"
            "⚠️ LiverAI is a screening tool only. It does NOT replace a hepatologist's "
            "clinical assessment. Always confirm AI predictions with your doctor."
        ),
        "keywords": ["doctor", "when to see doctor", "emergency", "urgent", "hospital", "consult"],
        "semantic_phrases": ["should i see a doctor", "when to go to hospital", "is it an emergency", "need to see doctor", "doctor advice"],
    },

    "dataset": {
        "answer": (
            "Training datasets used in LiverAI:\n\n"
            "Primary: Mayo Clinic PBC Trial (1974–1984)\n"
            "  • 418 real patients with Primary Biliary Cholangitis\n"
            "  • Contains: N_Days, Status, Drug + 15 clinical features + Stage\n"
            "  • Source: Kaggle — joebeachcapital/cirrhosis-patient-survival-prediction\n\n"
            "Secondary: Merged liver dataset (1,955 rows)\n\n"
            "Augmentation: Deduplicated synthetic data (9,639 unique rows)\n\n"
            "After SMOTENC balancing:\n"
            "  • Total: 16,524 samples (4,131 per stage — perfectly balanced)\n\n"
            "Image datasets (~44,000 files):\n"
            "  • CirrMRI600+ — 628 MRI scans, 339 real patients (Istanbul University)\n"
            "  • LiTS — CT liver tumor segmentation challenge\n"
            "  • SMC-LUD — 5,385 ultrasound images (Samsung Medical Center)"
        ),
        "keywords": ["dataset", "training data", "mayo clinic", "pbc", "data used", "how many samples"],
        "semantic_phrases": ["what data was used", "training dataset", "how was model trained", "data source", "mayo clinic dataset"],
    },

    # ── Polite replies ────────────────────────────────────────────────────────
    "thanks": {
        "answer": "You're welcome! Feel free to ask any more questions about liver cirrhosis or the LiverAI platform.",
        "keywords": ["thank", "thanks", "thank you", "thx", "appreciated"],
        "semantic_phrases": ["thank you", "thanks a lot", "that helped"],
    },

    "bye": {
        "answer": (
            "Goodbye! Remember: LiverAI is a screening tool — always discuss your results "
            "with a qualified hepatologist. Take care of your liver health! 🫀"
        ),
        "keywords": ["bye", "goodbye", "exit", "quit", "close", "done"],
        "semantic_phrases": ["goodbye", "see you", "that's all", "i'm done"],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# OFF-TOPIC REFUSAL MESSAGE
# ─────────────────────────────────────────────────────────────────────────────
OFF_TOPIC_RESPONSE = (
    "I can only help with questions related to liver cirrhosis and this LiverAI application.\n\n"
    "Please ask me about:\n"
    "  • Liver cirrhosis — stages, symptoms, causes, complications, treatment\n"
    "  • Lab values — Bilirubin, Albumin, AST, Platelets, etc.\n"
    "  • Clinical scores — FIB-4, APRI, ALBI\n"
    "  • AI models, SHAP, LIME, Grad-CAM explanations\n"
    "  • How to use the app — Mode 1, Mode 2, Dashboard, Reports"
)

# ─────────────────────────────────────────────────────────────────────────────
# CHATBOT CLASS
# ─────────────────────────────────────────────────────────────────────────────
class MedicalChatbot:
    """LiverAI project-specific medical chatbot — v3."""

    GROQ_SYSTEM_PROMPT = """You are LiverAI Assistant, a specialist chatbot for the Explainable AI Liver Cirrhosis Prediction application.

You ONLY answer questions about:
1. Liver cirrhosis: stages (F1-F4/METAVIR), symptoms, causes, complications, risk factors, prevention, treatment
2. Lab values: Bilirubin, Albumin, AST/SGOT, Platelets, Prothrombin, Copper, Alkaline Phosphatase, Cholesterol, Triglycerides
3. Clinical scores: FIB-4, APRI, ALBI — formulas and interpretation
4. AI/ML models: XGBoost, LightGBM, HistGradientBoosting, Random Forest, EfficientNet, the ensemble
5. Explainability: SHAP, LIME, Grad-CAM — how to read the charts
6. App features: Mode 1 (symptoms), Mode 2 (lab report/MRI upload), Dashboard, Results page, PDF reports, OCR, History, Sidebar
7. Medical terms used in this application

STRICT RULE: If the user asks anything NOT related to the above topics, respond ONLY with:
"I can only help with liver cirrhosis and this LiverAI application. Please ask me something related to these topics."

Do NOT answer: politics, geography, entertainment, sports, general coding, finance, weather, cooking, relationships, or any other off-topic subject.

Format answers clearly with line breaks. Be concise and helpful. Always recommend consulting a hepatologist for personal medical decisions. Never diagnose individual patients."""

    def __init__(self):
        self.groq_client = None
        groq_key = os.getenv("GROQ_API_KEY")
        if GROQ_AVAILABLE and groq_key and Groq:
            try:
                self.groq_client = Groq(api_key=groq_key)
                logger.info("Chatbot: Groq LLM enabled (topic-restricted)")
            except Exception as e:
                logger.warning("Chatbot: Groq init failed: %s", e)
        else:
            logger.info("Chatbot: Using knowledge base (no Groq key)")

    # ── Public API ────────────────────────────────────────────────────────────

    async def start_conversation(self, session_id: str, user_info: Optional[Dict] = None) -> Dict:
        return {
            "session_id": session_id,
            "message": KB["greeting"]["answer"],
            "metadata": {"mode": "liverai_v3"},
        }

    async def process_message(
        self,
        session_id: Optional[str] = None,
        message: Optional[str] = None,
        context: Optional[Dict] = None,
        request: Any = None,
    ) -> Dict:
        if request is not None:
            message = getattr(request, "message", message) or ""
            session_id = getattr(request, "session_id", session_id)

        message = (message or "").strip()
        if not message:
            return {"message": "Please type a question and I'll do my best to help.", "completed": False}

        # Step 1: off-topic check
        if self._is_off_topic(message):
            return {
                "message": "I can only help with liver cirrhosis and the LiverAI application. "
                           "Please ask me something related to these topics.",
                "completed": False,
                "metadata": {"source": "off_topic_filter"},
            }

        # Step 2: knowledge base search
        kb_answer = self._search_kb(message)
        if kb_answer:
            return {"message": kb_answer, "completed": False, "metadata": {"source": "knowledge_base"}}

        # Step 3: Groq LLM (with strict system prompt)
        if self.groq_client:
            try:
                response = self.groq_client.chat.completions.create(
                    model="llama3-8b-8192",
                    messages=[
                        {"role": "system", "content": self.GROQ_SYSTEM_PROMPT},
                        {"role": "user",   "content": message},
                    ],
                    max_tokens=450,
                    temperature=0.3,
                )
                answer = response.choices[0].message.content.strip()
                return {"message": answer, "completed": False, "metadata": {"source": "groq_llm"}}
            except Exception as e:
                logger.warning("Groq failed: %s", e)

        # Step 4: smart fallback
        return {
            "message": self._smart_fallback(message),
            "completed": False,
            "metadata": {"source": "fallback"},
        }

    # ── Off-topic detection ───────────────────────────────────────────────────

    def _is_off_topic(self, message: str) -> bool:
        msg_lower = message.lower()

        # If any liver/app specific phrase is present → never off-topic
        for phrase in LIVER_OVERRIDE_WORDS:
            # Use word-boundary matching for single words, substring for phrases
            if " " in phrase:
                if phrase in msg_lower:
                    return False
            else:
                if re.search(r"\b" + re.escape(phrase) + r"\b", msg_lower):
                    return False

        # Check off-topic patterns
        for pattern in _OFF_TOPIC_RE:
            if pattern.search(msg_lower):
                return True

        return False

    # ── Knowledge base search ─────────────────────────────────────────────────

    def _search_kb(self, message: str) -> Optional[str]:
        msg_lower = message.lower()
        msg_clean = re.sub(r"[^\w\s]", " ", msg_lower)
        words = set(msg_clean.split())

        best_key   = None
        best_score = 0

        for key, entry in KB.items():
            score = 0

            # Keyword matching — use word boundaries to avoid substring false positives
            for kw in entry.get("keywords", []):
                kw_l = kw.lower()
                kw_words = kw_l.split()
                if len(kw_words) > 1:
                    # Multi-word phrase: substring match in full message
                    if kw_l in msg_lower:
                        score += len(kw_words) * 3
                    elif all(w in words for w in kw_words):
                        score += len(kw_words)
                else:
                    # Single word: whole-word boundary match to avoid "pasta"→"ast"
                    if re.search(r"\b" + re.escape(kw_l) + r"\b", msg_lower):
                        score += 3

            # Semantic phrase matching (natural language)
            for phrase in entry.get("semantic_phrases", []):
                if phrase.lower() in msg_lower:
                    score += 4

            if score > best_score:
                best_score = score
                best_key = key

        if best_score >= 3 and best_key:   # raised threshold from 1 to 3
            return KB[best_key]["answer"]

        return None

    # ── Fallback ──────────────────────────────────────────────────────────────

    def _smart_fallback(self, message: str) -> str:
        msg_l = message.lower()

        # Detect vague liver-related questions and suggest specifics
        if any(w in msg_l for w in ["liver", "cirrhosis", "hepat"]):
            return (
                "I have detailed information about liver cirrhosis. Could you be more specific? For example:\n"
                "• Ask about a specific symptom (e.g., 'What is ascites?')\n"
                "• Ask about a lab value (e.g., 'What does high bilirubin mean?')\n"
                "• Ask about the AI model (e.g., 'How does the prediction work?')\n"
                "• Ask about the app (e.g., 'How do I use Mode 2?')"
            )

        if any(w in msg_l for w in ["app", "application", "platform", "dashboard", "mode", "result"]):
            return (
                "I can guide you through any part of the LiverAI application. Try asking:\n"
                "• 'How do I use Mode 1?' or 'How do I upload a lab report?'\n"
                "• 'How do I read the results page?'\n"
                "• 'What does the confidence score mean?'\n"
                "• 'How do I download a PDF report?'"
            )

        return (
            "I specialise in liver cirrhosis and the LiverAI platform. Try asking:\n"
            "• A liver disease question (e.g., 'What are the stages of cirrhosis?')\n"
            "• A lab value question (e.g., 'What is FIB-4?')\n"
            "• An app question (e.g., 'How do I use Mode 2?')\n"
            "• Or click a suggested question on the left panel."
        )


# Global instance
chatbot = MedicalChatbot()
