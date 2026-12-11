import React, { useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import '../styles/pages/DiagnosisPage.css';
import api from '../api';

/* ─── Info tooltip component ───────────────────────────────────────────── */

const InfoIcon = ({ text }) => {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="info-icon-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      style={{
        position: 'relative',
        display: 'inline-flex',
        alignItems: 'center'
      }}
    >
      <button
        type="button"
        className="info-btn"
        aria-label="More information"
        aria-expanded={open}
        title="Hover to view information"
        onClick={(event) => event.preventDefault()}
        onKeyDown={(event) => {
          if (event.key === 'Escape') {
            setOpen(false);
          }
        }}
      >
        ⓘ
      </button>

      {open && (
        <span
          className="info-tooltip"
          role="tooltip"
          style={{
            display: 'block',
            position: 'absolute',
            zIndex: 1000,
            bottom: 'calc(100% + 10px)',
            left: '50%',
            transform: 'translateX(-50%)',
            width: 'max-content',
            maxWidth: 'min(260px, 80vw)',
            whiteSpace: 'normal',
            pointerEvents: 'none'
          }}
        >
          {text}
        </span>
      )}
    </span>
  );
};


/* ─── Two assessment modes ─────────────────────────────────────────────── */
const TEST_MODES = [
  {
    id: 'symptoms_only',
    icon: '📋',
    title: 'Symptoms Only',
    subtitle: 'Quick Screening',
    accuracy: 'Basic',
    accuracyColor: '#f59e0b',
    description: 'Fast screening based on visible symptoms and clinical history. No lab work or imaging needed.',
    tabs: ['symptoms'],
    badge: 'Fast · No labs required',
    badgeColor: '#f59e0b',
  },
  {
    id: 'full',
    icon: '🧪',
    title: 'Lab Report or MRI',
    subtitle: 'Clinical Assessment',
    accuracy: 'High',
    accuracyColor: '#10b981',
    description: 'Upload a blood test lab report or a liver scan (Ultrasound / CT / MRI) for a comprehensive AI-based prediction.',
    tabs: ['report'],
    badge: 'Recommended · High accuracy',
    badgeColor: '#10b981',
  },
];

/* ─── Default values ───────────────────────────────────────────────────── */
const DEFAULT_SYMPTOMS = {
  age: 45,
  sex: 0,
  fatigue_level: 5,
  alcohol_consumption: 0,
  weight_loss_kg: 0,
  abdominal_swelling: false,
  appetite_loss: false,
  jaundice: false,
  fever: false,
  ascites: false,
  hepatomegaly: false,
  spiders: false,
  edema: 0,
  // Normal healthy reference values — will be overridden by OCR when lab report is uploaded
  bilirubin: 0.8,
  cholesterol: 185,
  albumin: 4.2,
  copper: 70,
  alk_phos: 80,
  ast: 28,
  triglycerides: 95,
  platelets: 260,
  prothrombin: 11.5,
};

/* ─── Lab fields with info descriptions ────────────────────────────────── */
const LAB_FIELDS = [
  {
    name: 'bilirubin',     label: 'Bilirubin',            unit: 'mg/dL',   min: 0.1,  max: 28,    step: 0.1,  normal: '0.2–1.2',
    info: 'A yellow pigment produced when red blood cells break down. The liver processes bilirubin; high levels (jaundice) indicate liver dysfunction.',
  },
  {
    name: 'albumin',       label: 'Albumin',              unit: 'g/dL',    min: 1.0,  max: 5.0,   step: 0.1,  normal: '3.5–5.0',
    info: 'A protein made by the liver. Low albumin means the liver is not producing enough protein, a sign of advanced liver disease.',
  },
  {
    name: 'cholesterol',   label: 'Cholesterol',          unit: 'mg/dL',   min: 50,   max: 1775,  step: 1,    normal: '<200',
    info: 'Cholesterol is often elevated in Primary Biliary Cholangitis (PBC) due to bile duct damage. Levels up to 1775 mg/dL are seen in this dataset.',
  },
  {
    name: 'ast',           label: 'AST (SGOT)',           unit: 'U/L',     min: 5,    max: 460,   step: 1,    normal: '10–40',
    info: 'Aspartate aminotransferase — a liver enzyme. Elevated when liver cells are damaged. Also called SGOT in older literature.',
  },
  {
    name: 'alk_phos',      label: 'Alkaline Phosphatase', unit: 'U/L',     min: 35,   max: 14000, step: 1,    normal: '44–147',
    info: 'An enzyme very elevated in bile duct diseases like PBC. Values over 1,000 U/L are common in this dataset and expected.',
  },
  {
    name: 'copper',        label: 'Copper',               unit: 'μg/dL',   min: 4,    max: 590,   step: 1,    normal: '70–140',
    info: 'Copper accumulates in the liver when bile flow is obstructed. High serum copper levels are a marker of cholestatic liver disease.',
  },
  {
    name: 'triglycerides', label: 'Triglycerides',        unit: 'mg/dL',   min: 20,   max: 600,   step: 1,    normal: '<150',
    info: 'Blood fats processed by the liver. Can be elevated in fatty liver disease and reduced in end-stage cirrhosis.',
  },
  {
    name: 'platelets',     label: 'Platelets',            unit: '×10³/μL', min: 50,   max: 600,   step: 1,    normal: '150–400',
    info: 'Blood cells for clotting. Low platelets in cirrhosis occur because the enlarged spleen traps them. Enter in ×10³/µL (e.g., 251 = 251,000/µL).',
  },
  {
    name: 'prothrombin',   label: 'Prothrombin Time',     unit: 'sec',     min: 8.0,  max: 18.0,  step: 0.1,  normal: '11–13.5',
    info: 'Measures how long blood takes to clot. Longer times indicate the liver is not making enough clotting factors — a sign of liver failure.',
  },
];

const OCR_EXTRACTABLE = new Set(LAB_FIELDS.map(f => f.name));

/* ─── Symptom/clinical data with info ──────────────────────────────────── */
const SYMPTOM_CHECKS = [
  { name: 'abdominal_swelling', label: 'Abdominal Swelling', icon: '🫁',
    info: 'Swelling or bloating in the belly caused by fluid buildup (ascites) due to portal hypertension — a common sign of advanced liver disease.' },
  { name: 'appetite_loss',       label: 'Loss of Appetite',  icon: '🍽️',
    info: 'Persistent lack of desire to eat, often leading to unintentional weight loss. Common in early to mid-stage liver disease.' },
  { name: 'jaundice',            label: 'Jaundice',           icon: '🟡',
    info: 'Yellowing of the skin and whites of the eyes caused by excess bilirubin when the liver cannot process it. A key visible sign.' },
  { name: 'fever',               label: 'Persistent Fever',  icon: '🌡️',
    info: 'Recurrent low-grade fever may indicate liver inflammation or bacterial infection (spontaneous bacterial peritonitis) in cirrhosis.' },
];

const CLINICAL_CHECKS = [
  { name: 'ascites',      label: 'Ascites',         icon: '💧',
    info: 'Abnormal accumulation of fluid in the abdomen detected on physical exam or imaging. A key indicator of portal hypertension and decompensated cirrhosis.' },
  { name: 'hepatomegaly', label: 'Hepatomegaly',    icon: '🫀',
    info: 'Abnormal enlargement of the liver beyond its normal size, felt by a doctor during physical examination. Indicates liver inflammation or infiltration.' },
  { name: 'spiders',      label: 'Spider Angiomas', icon: '🕸️',
    info: 'Small spider-shaped blood vessels visible under the skin, usually on the chest or arms. Caused by elevated estrogen when the damaged liver cannot metabolise it.' },
];

/* ─── Component ─────────────────────────────────────────────────────────── */
const DiagnosisPage = ({ onPrediction }) => {
  const navigate = useNavigate();

  const [selectedMode,      setSelectedMode]      = useState(null);
  const [activeTab,         setActiveTab]         = useState('symptoms');
  const [symptoms,          setSymptoms]          = useState(DEFAULT_SYMPTOMS);
  const [imageFile,         setImageFile]         = useState(null);
  const [imagePreview,      setImagePreview]      = useState(null);
  const [loading,           setLoading]           = useState(false);
  const [error,             setError]             = useState('');
  // Mode 2: 'lab' = lab report upload, 'scan' = MRI/CT/US upload
  const [reportType,        setReportType]        = useState('lab');
  const [labReportFile,     setLabReportFile]     = useState(null);
  const [labReportPreview,  setLabReportPreview]  = useState(null);
  const [ocrLoading,        setOcrLoading]        = useState(false);
  const [ocrResult,         setOcrResult]         = useState(null);
  const [extractedFields,   setExtractedFields]   = useState(new Set());
  const labInputRef = useRef(null);

  const currentMode = TEST_MODES.find(m => m.id === selectedMode);
  const tabs = currentMode?.tabs || [];

  /* ── Handlers ─────────────────────────────────────────────────────── */
  const handleSelectMode = (id) => {
    setSelectedMode(id);
    setActiveTab(id === 'full' ? 'report' : 'symptoms');
    setError('');
  };

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    setSymptoms(prev => ({
      ...prev,
      [name]: type === 'checkbox' ? checked
        : (type === 'number' || type === 'range') ? (parseFloat(value) || 0)
        : value,
    }));
  };

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    // Reset any previous scan state on new upload
    setImageFile(file);
    setImagePreview(null);
    setError('');
    const r = new FileReader();
    r.onload = ev => setImagePreview(ev.target.result);
    r.readAsDataURL(file);
  };

  const handleLabReportChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setLabReportFile(file);
    setOcrResult(null);
    setExtractedFields(new Set());
    const r = new FileReader();
    r.onload = ev => setLabReportPreview(ev.target.result);
    r.readAsDataURL(file);
  };

  const handleRemoveLabReport = () => {
    setLabReportFile(null); setLabReportPreview(null);
    setOcrResult(null); setExtractedFields(new Set());
    setSymptoms(prev => ({ ...prev,
      bilirubin: DEFAULT_SYMPTOMS.bilirubin, cholesterol: DEFAULT_SYMPTOMS.cholesterol,
      albumin: DEFAULT_SYMPTOMS.albumin, copper: DEFAULT_SYMPTOMS.copper,
      alk_phos: DEFAULT_SYMPTOMS.alk_phos, ast: DEFAULT_SYMPTOMS.ast,
      triglycerides: DEFAULT_SYMPTOMS.triglycerides, platelets: DEFAULT_SYMPTOMS.platelets,
      prothrombin: DEFAULT_SYMPTOMS.prothrombin,
    }));
    if (labInputRef.current) labInputRef.current.value = '';
  };

  const handleExtractLabValues = async () => {
    if (!labReportFile) return;
    setOcrLoading(true); setOcrResult(null);
    try {
      const form = new FormData();
      form.append('image', labReportFile);
      const res = await api.post('/labs/extract-from-image', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      const data = res.data;

      // OCR engine not installed
      if (!data._ocr_available) {
        setOcrResult({ status: 'unavailable',
          message: 'OCR is not available on this server. Please contact support.' });
        return;
      }

      // Corrupt / undecodable file
      if (data._error) {
        setOcrResult({ status: 'invalid',
          message: `Unable to extract valid medical information from this file. ${data._error} Please upload a valid liver function test report.` });
        return;
      }

      // Blank / random / non-medical image
      if (data._valid_image === false) {
        setOcrResult({ status: 'invalid',
          message: data._warning ||
            'Unable to extract valid medical information from this file. Please upload a clear image of a liver function test report or a supported liver medical image.' });
        return;
      }

      // Too few fields — not enough medical data
      if (!data._min_fields_met) {
        setOcrResult({ status: 'insufficient',
          message: data._warning ||
            'Could not extract enough lab values from this image. Please ensure the image shows a complete liver function test report.' });
        return;
      }

      // Successfully extracted
      const extracted = {};
      const missing = [];
      LAB_FIELDS.forEach(({ name }) => {
        if (data[name] !== undefined) extracted[name] = data[name];
        else missing.push(name);
      });

      // Also use age and sex from report header if OCR found them
      const demographicUpdate = {};
      if (
  data.age !== undefined &&
  Number.isInteger(Number(data.age)) &&
  Number(data.age) >= 1 &&
  Number(data.age) <= 100
) {
  demographicUpdate.age = Number(data.age);
}
      if (data.sex !== undefined) {
        demographicUpdate.sex = data.sex;
      }

      // Apply extracted values into symptoms state
      setSymptoms(prev => ({ ...prev, ...extracted, ...demographicUpdate }));
      setExtractedFields(new Set([...Object.keys(extracted), ...Object.keys(demographicUpdate)]));
      setOcrResult({ status: 'success', extracted: { ...extracted, ...demographicUpdate }, missing });

    } catch (err) {
      setOcrResult({ status: 'error',
        message: err.response?.data?.detail || 'OCR extraction failed. Please try again.' });
    } finally { setOcrLoading(false); }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    if (selectedMode === 'symptoms_only') {
      const age = Number(symptoms.age);

if (!Number.isInteger(age) || age < 1 || age > 100) {
  setError('Please enter a valid whole-number age between 1 and 100.');
  return;
}
    } else {
      // ── Mode 2: Lab Report path ───────────────────────────────────
      if (reportType === 'lab') {
        if (!labReportFile) {
          setError('Please upload a lab report image.'); return;
        }
        // Require OCR to have been run
        if (!ocrResult) {
          setError('Please click "Auto-Extract Lab Values" before running diagnosis.'); return;
        }
        // Block if OCR reported an invalid or random image
        if (['invalid', 'insufficient', 'unavailable', 'error'].includes(ocrResult.status)) {
          setError(ocrResult.message ||
            'Unable to extract valid medical information from this file. Please upload a valid liver function test report.');
          return;
        }
        // Must have at least 2 extracted lab values (enforced by backend OCR too)
        if (ocrResult.status !== 'success' || Object.keys(ocrResult.extracted || {}).length < 2) {
          setError('Not enough lab values could be extracted. Please upload a clearer image of the report.'); return;
        }
      }

      // ── Mode 2: Scan path ─────────────────────────────────────────
      if (reportType === 'scan') {
        if (!imageFile) {
          setError('Please upload a liver scan image (Ultrasound / CT / MRI).'); return;
        }
        // Basic file-type check — only allow image files
        const allowedTypes = ['image/jpeg', 'image/png', 'image/bmp', 'image/tiff', 'image/webp'];
        if (!allowedTypes.includes(imageFile.type)) {
          setError('Unsupported file type. Please upload a JPG, PNG, or BMP image.'); return;
        }
        // Basic size sanity check
        if (imageFile.size < 1000) {
          setError('The uploaded file is too small to be a valid medical scan. Please upload a proper liver scan image.'); return;
        }
      }
    }

    setLoading(true);
    try {
      // Build symptoms payload — use current state (which has OCR values merged in)
      const sanitised = {
        ...symptoms,
        age: Number(symptoms.age),
        // Ensure numeric types for all lab fields
        bilirubin:     parseFloat(symptoms.bilirubin)     || DEFAULT_SYMPTOMS.bilirubin,
        cholesterol:   parseFloat(symptoms.cholesterol)   || DEFAULT_SYMPTOMS.cholesterol,
        albumin:       parseFloat(symptoms.albumin)       || DEFAULT_SYMPTOMS.albumin,
        copper:        parseFloat(symptoms.copper)        || DEFAULT_SYMPTOMS.copper,
        alk_phos:      parseFloat(symptoms.alk_phos)      || DEFAULT_SYMPTOMS.alk_phos,
        ast:           parseFloat(symptoms.ast)           || DEFAULT_SYMPTOMS.ast,
        triglycerides: parseFloat(symptoms.triglycerides) || DEFAULT_SYMPTOMS.triglycerides,
        platelets:     parseFloat(symptoms.platelets)     || DEFAULT_SYMPTOMS.platelets,
        prothrombin:   Math.min(parseFloat(symptoms.prothrombin)   || DEFAULT_SYMPTOMS.prothrombin, 30.0),
      };

      const form = new FormData();
      form.append('symptoms', JSON.stringify(sanitised));
      form.append('assessment_mode', selectedMode);
      if (selectedMode === 'full') {
        if (reportType === 'scan' && imageFile) form.append('image', imageFile);
        if (reportType === 'lab'  && labReportFile) form.append('lab_report', labReportFile);
      }

      const response = await api.post('/predict', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      onPrediction(response.data);
      navigate(`/results/${response.data.diagnosis_id}`);
    } catch (err) {
      const detail = err.response?.data?.detail;
      if (err.response?.status === 422 && typeof detail === 'string' && detail.includes('platelets')) {
        setError('Platelet value is out of range. Please check the extracted value and ensure it is in ×10³/µL units (e.g., 251 for 251,000/µL).');
      } else if (err.response?.status === 422 && typeof detail === 'string' && detail.includes('medical information')) {
        // Scan image rejected by backend validation
        setError(detail);
      } else if (err.response?.status === 422) {
        setError(detail || 'Some values are outside acceptable ranges. Please check your input.');
      } else {
        setError(detail || 'Diagnosis failed. Please try again.');
      }
    } finally { setLoading(false); }
  };

  /* ── Mode selector ────────────────────────────────────────────────── */
  if (!selectedMode) {
    return (
      <div className="diagnosis-page">
        <div className="mode-selector-header">
          <h1>🩺 Start a New Diagnosis</h1>
          <p>Choose the assessment type based on what information you have available</p>
        </div>
        <div className="mode-cards two-modes">
          {TEST_MODES.map(mode => (
            <div key={mode.id} className="mode-card" onClick={() => handleSelectMode(mode.id)}>
              <div className="mode-card-top">
                <div className="mode-card-icon">{mode.icon}</div>
                <div className="mode-accuracy-badge"
                  style={{ background: mode.accuracyColor + '20', color: mode.accuracyColor, border: `1px solid ${mode.accuracyColor}` }}>
                  {mode.accuracy} Accuracy
                </div>
              </div>
              <div className="mode-card-title">{mode.title}</div>
              <div className="mode-card-subtitle">{mode.subtitle}</div>
              <p className="mode-card-desc">{mode.description}</p>
              <div className="mode-card-steps">
                {mode.id === 'symptoms_only' && <span className="mode-step">📋 Symptoms &amp; Clinical Signs</span>}
                {mode.id === 'full'          && <span className="mode-step">🧪 Lab Report &nbsp;OR&nbsp; 🖼️ MRI / CT / Ultrasound</span>}
              </div>
              <div className="mode-card-footer" style={{ background: mode.badgeColor + '15', color: mode.badgeColor }}>
                {mode.badge}
              </div>
              <button className="mode-card-btn"
                style={{ background: `linear-gradient(135deg, ${mode.badgeColor}, ${mode.badgeColor}cc)` }}>
                Start This Assessment →
              </button>
            </div>
          ))}
        </div>
      </div>
    );
  }

  /* ── Diagnosis form ───────────────────────────────────────────────── */
  return (
    <div className="diagnosis-page">
      <div className="diagnosis-header">
        <div className="dh-left">
          <button className="btn-change-mode" onClick={() => setSelectedMode(null)}>← Change Mode</button>
          <div>
            <h1>{currentMode.icon} {currentMode.title}</h1>
            <p>{currentMode.subtitle} — {currentMode.description.split('.')[0]}</p>
          </div>
        </div>
        <div className="mode-accuracy-pill"
          style={{ background: currentMode.accuracyColor + '20', color: currentMode.accuracyColor, border: `1px solid ${currentMode.accuracyColor}` }}>
          {currentMode.accuracy} Accuracy Mode
        </div>
      </div>

      <div className="diagnosis-container">
        <div className="tabs">
          {tabs.map(tabId => {
            const META = {
              symptoms: { icon: '📋', label: 'Symptoms & History' },
              report:   { icon: '🧪', label: 'Lab Report or MRI' },
            };
            const isDone = tabs.indexOf(tabId) < tabs.indexOf(activeTab);
            return (
              <button key={tabId} type="button"
                className={`tab ${activeTab === tabId ? 'active' : ''} ${isDone ? 'done' : ''}`}
                onClick={() => setActiveTab(tabId)}>
                <span className="tab-icon">{isDone ? '✓' : META[tabId].icon}</span>
                <span className="tab-label">{META[tabId].label}</span>
              </button>
            );
          })}
        </div>

        <form onSubmit={handleSubmit} className="diagnosis-form">
          {error && <div className="error-message">⚠ {error}</div>}

          {/* ══ SYMPTOMS TAB (Mode 1) ══════════════════════════════ */}
          {activeTab === 'symptoms' && (
            <div className="form-section">
              <div className="section-header">
                <h3>Patient Demographics &amp; Symptoms</h3>
                <p className="section-hint">Clinical data based on the Mayo Clinic PBC trial dataset</p>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>
                    Age <span className="required">*</span>
                   <InfoIcon text="Patient age in years. Enter a whole number between 1 and 100." />
                  </label>
                  <input type="number" name="age" value={symptoms.age} onChange={handleChange}
                   placeholder="Enter age" required min="1" max="100" step="1" />
                </div>
                <div className="form-group">
                  <label>
                    Biological Sex
                    <InfoIcon text="Primary biliary cholangitis (the disease in our dataset) affects ~89% females. This influences the AI model's predictions." />
                  </label>
                  <select name="sex" value={symptoms.sex} onChange={handleChange}>
                    <option value={0}>Female</option>
                    <option value={1}>Male</option>
                  </select>
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>
                    Fatigue Level
                    <InfoIcon text="Rate your overall tiredness on a scale of 1 (no fatigue) to 10 (severe, debilitating exhaustion). Fatigue is the most common early symptom of liver disease." />
                  </label>
                  <div className="slider-row">
                    <input type="range" name="fatigue_level" value={symptoms.fatigue_level}
                      onChange={handleChange} min="1" max="10" step="1" />
                    <span className="range-badge">{symptoms.fatigue_level}/10</span>
                  </div>
                </div>
                <div className="form-group">
                  <label>
                    Alcohol Consumption
                    <InfoIcon text="Number of standard alcoholic drinks per week. Chronic heavy drinking (>14 units/week) is a leading cause of liver cirrhosis worldwide." />
                  </label>
                  <input type="number" name="alcohol_consumption" value={symptoms.alcohol_consumption}
                    onChange={handleChange} min="0" max="100" step="0.5" placeholder="0" />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>
                    Recent Weight Loss
                    <InfoIcon text="Unintentional weight loss in kilograms over the past 3 months. Unexplained weight loss is a common sign of chronic liver disease and cirrhosis." />
                  </label>
                  <input type="number" name="weight_loss_kg" value={symptoms.weight_loss_kg}
                    onChange={handleChange} min="0" max="30" step="0.1" placeholder="0" />
                </div>
              </div>

              {/* Symptom checklist */}
              <div className="form-subsection">
                <h4>Symptom Checklist</h4>
                <div className="checkbox-grid">
                  {SYMPTOM_CHECKS.map(({ name, label, icon, info }) => (
                    <label key={name} className={`checkbox-card ${symptoms[name] ? 'checked' : ''}`}>
                      <input type="checkbox" name={name} checked={symptoms[name]} onChange={handleChange} />
                      <span className="checkbox-icon">{icon}</span>
                      <span className="checkbox-label-text">{label}</span>
                      <InfoIcon text={info} />
                    </label>
                  ))}
                </div>
              </div>

              {/* Clinical findings */}
              <div className="form-subsection">
                <h4>Clinical Examination Findings</h4>
                <div className="checkbox-grid">
                  {CLINICAL_CHECKS.map(({ name, label, icon, info }) => (
                    <label key={name} className={`checkbox-card ${symptoms[name] ? 'checked' : ''}`}>
                      <input type="checkbox" name={name} checked={symptoms[name]} onChange={handleChange} />
                      <span className="checkbox-icon">{icon}</span>
                      <span className="checkbox-label-text">{label}</span>
                      <InfoIcon text={info} />
                    </label>
                  ))}
                </div>
              </div>

              {/* Edema */}
              <div className="form-subsection">
                <h4>
                  Peripheral Edema
                  <InfoIcon text="Swelling of legs, ankles, or feet from fluid retention. The liver makes albumin which keeps fluid in blood vessels; when it fails, fluid leaks into tissues. N=none, S=controlled with diuretics, Y=overt swelling." />
                </h4>
                <div className="edema-selector">
                  {[
                    { value: 0, label: 'None (N)',        desc: 'No peripheral edema' },
                    { value: 1, label: 'Controlled (S)',  desc: 'Resolved with diuretics' },
                    { value: 2, label: 'Overt (Y)',       desc: 'Present without diuretics' },
                  ].map(opt => (
                    <button key={opt.value} type="button"
                      className={`edema-btn ${symptoms.edema === opt.value ? 'active' : ''}`}
                      onClick={() => setSymptoms(prev => ({ ...prev, edema: opt.value }))}>
                      <span className="edema-label">{opt.label}</span>
                      <span className="edema-desc">{opt.desc}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* ══ REPORT TAB (Mode 2) — upload only ═════════════════ */}
          {activeTab === 'report' && (
            <div className="form-section">
              <div className="section-header">
                <h3>Lab Report or Medical Imaging</h3>
                <p className="section-hint">
                  Upload <strong>one</strong> of the following — a blood test lab report <em>or</em> a liver scan.
                </p>
              </div>

              {/* Pick: Lab Report OR Scan */}
              <div className="report-type-toggle">
                <button type="button"
                  className={`report-type-btn ${reportType === 'lab' ? 'active' : ''}`}
                  onClick={() => { setReportType('lab'); setImageFile(null); setImagePreview(null); }}>
                  <span className="report-type-icon">🧪</span>
                  <span className="report-type-label">Lab Report</span>
                  <span className="report-type-desc">Upload blood test report image</span>
                </button>
                <div className="report-type-or">OR</div>
                <button type="button"
                  className={`report-type-btn ${reportType === 'scan' ? 'active' : ''}`}
                  onClick={() => { setReportType('scan'); setLabReportFile(null); setLabReportPreview(null); setOcrResult(null); setExtractedFields(new Set()); }}>
                  <span className="report-type-icon">🖼️</span>
                  <span className="report-type-label">MRI / CT / Ultrasound</span>
                  <span className="report-type-desc">Upload liver scan image</span>
                </button>
              </div>

              {/* ── LAB REPORT UPLOAD ── */}
              {reportType === 'lab' && (
                <div className="lab-upload-section">
                  <div className="lab-upload-info">
                    <span className="info-icon-plain">ℹ️</span>
                    <p>
                      Upload a clear photo or scan of your blood test report.
                      Values are <strong>automatically extracted</strong> — no manual input needed.
                    </p>
                  </div>

                  {!labReportPreview ? (
                    <div className="lab-drop-zone"
                      onClick={() => labInputRef.current?.click()}
                      onDragOver={e => e.preventDefault()}
                      onDrop={e => {
                        e.preventDefault();
                        const f = e.dataTransfer.files[0];
                        if (f) {
                          setLabReportFile(f); setOcrResult(null); setExtractedFields(new Set());
                          const r = new FileReader();
                          r.onload = ev => setLabReportPreview(ev.target.result);
                          r.readAsDataURL(f);
                        }
                      }}>
                      <input ref={labInputRef} type="file" accept="image/*"
                        style={{ display: 'none' }} onChange={handleLabReportChange} />
                      <div className="drop-icon">📋</div>
                      <p><strong>Click to upload</strong> or drag &amp; drop</p>
                      <p className="drop-hint">JPG, PNG, BMP — max 15 MB</p>
                    </div>
                  ) : (
                    <div className="lab-preview-area">
                      <div className="lab-preview-img-wrap">
                        <img src={labReportPreview} alt="Lab report" className="lab-report-img" />
                      </div>
                      <div className="lab-preview-actions">
                        <span className="file-name-chip">📎 {labReportFile?.name}</span>
                        <button type="button" className="btn-remove-lab" onClick={handleRemoveLabReport}>✕ Remove</button>
                      </div>
                    </div>
                  )}

                  {/* Auto-extract button */}
                  {labReportFile && !ocrLoading && !ocrResult && (
                    <button type="button" className="btn-extract" onClick={handleExtractLabValues}>
                      🔍 Auto-Extract Lab Values
                    </button>
                  )}

                  {ocrLoading && (
                    <div className="ocr-loading">
                      <div className="ocr-spinner"></div>
                      <span>Reading lab report automatically…</span>
                    </div>
                  )}

                  {ocrResult && (
                    <div className={`ocr-result ocr-${ocrResult.status}`}>
                      {ocrResult.status === 'success' ? (
                        <>
                          <div className="ocr-result-title">
                            ✅ {Object.keys(ocrResult.extracted).length} values extracted automatically
                          </div>
                          <div className="ocr-chips">
                            {Object.entries(ocrResult.extracted).map(([k, v]) => {
                              const f = LAB_FIELDS.find(x => x.name === k);
                              return (
                                <span key={k} className="ocr-chip extracted">
                                  {f?.label || k}: <strong>{v}</strong> {f?.unit}
                                </span>
                              );
                            })}
                          </div>
                          {ocrResult.missing?.length > 0 && (
                            <p className="ocr-missing">
                              Could not read: {ocrResult.missing.map(m => LAB_FIELDS.find(x => x.name === m)?.label || m).join(', ')} — Some lab values could not be extracted. Please check the report
and enter the missing values before requesting a prediction.
                            </p>
                          )}
                          <button type="button" className="btn-extract" style={{marginTop:'0.5rem'}}
                            onClick={handleExtractLabValues}>
                            🔄 Re-extract
                          </button>
                        </>
                      ) : ocrResult.status === 'invalid' || ocrResult.status === 'insufficient' ? (
                        <div className="ocr-invalid-block">
                          <div className="ocr-invalid-icon">🚫</div>
                          <div className="ocr-invalid-msg">{ocrResult.message}</div>
                          <button type="button" className="btn-extract" style={{marginTop:'0.75rem'}}
                            onClick={handleRemoveLabReport}>
                            Upload a Different File
                          </button>
                        </div>
                      ) : (
                        <>
                          <div className="ocr-result-title">⚠️ {ocrResult.message}</div>
                          {ocrResult.status !== 'unavailable' && (
                            <button type="button" className="btn-extract" style={{marginTop:'0.5rem'}}
                              onClick={handleExtractLabValues}>
                              🔄 Try Again
                            </button>
                          )}
                        </>
                      )}
                    </div>
                  )}

                  {/* Extracted values summary */}
                  {extractedFields.size > 0 && (
                    <div className="extracted-summary">
                      <strong>Values used for prediction:</strong>
                      <div className="lab-values-grid">
                        {LAB_FIELDS.map(({ name, label, unit }) => (
                          <div key={name} className={`lab-value-chip ${extractedFields.has(name) ? 'ocr-filled' : 'default-val'}`}>
                            <span className="lvc-label">{label}</span>
                            <span className="lvc-val">{symptoms[name]} <span className="lvc-unit">{unit}</span></span>
                            {extractedFields.has(name) && <span className="lvc-badge">OCR</span>}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* ── SCAN UPLOAD ── */}
              {reportType === 'scan' && (
                <div className="scan-upload-section">
                  <div className="lab-upload-info">
                    <span className="info-icon-plain">ℹ️</span>
                    <p>
                      Upload a liver Ultrasound, CT scan, or MRI image. The image model analyses
                      texture and structural features and contributes 25% weight to the final prediction.
                    </p>
                  </div>
                  <div className={`image-upload-zone ${imagePreview ? 'has-image' : ''}`}>
                    {!imagePreview ? (
                      <>
                        <input type="file" accept="image/*" onChange={handleImageChange} id="image-input" />
                        <label htmlFor="image-input" className="upload-label">
                          <div className="upload-icon">🖼️</div>
                          <div className="upload-text"><strong>Click to upload</strong> or drag and drop</div>
                          <div className="upload-hint">Ultrasound / CT / MRI — JPG, PNG, BMP, up to 10 MB</div>
                        </label>
                      </>
                    ) : (
                      <div className="image-preview">
                        <img src={imagePreview} alt="Scan" />
                        <div className="image-info">
                          <span>📎 {imageFile?.name}</span>
                          <button type="button" className="btn-remove-img"
                            onClick={() => { setImageFile(null); setImagePreview(null); }}>✕ Remove</button>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Submit */}
          <div className="form-actions">
            <div className="submit-info">
              Mode: <strong>{currentMode?.title}</strong>
              <span className="submit-mode-badge"
                style={{ background: currentMode?.badgeColor + '20', color: currentMode?.badgeColor }}>
                {currentMode?.accuracy} Accuracy
              </span>
            </div>
            <button type="submit"
              className={`btn-submit btn-primary ${loading ? 'loading' : ''}`}
              disabled={loading}>
              {loading ? <><span className="spinner-sm"></span> Analyzing…</> : '🔍 Run Diagnosis'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};

export default DiagnosisPage;
