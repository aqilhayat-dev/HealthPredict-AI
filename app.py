"""
HealthPredict AI — simple, readable version
===========================================
A Streamlit app that uses two already-trained Random Forest models
(diabetes and heart disease) to make educational risk estimates.
Nothing is retrained here; the saved models are loaded with joblib.

How this file is organised (read top to bottom):
  1. Settings and text        5. Result card
  2. Form fields              6. PDF report reading
  3. Small display helpers    7. Pages (one function per page)
  4. Model prediction         8. main() — starts the app

Run with:  streamlit run app.py
"""

import html as html_lib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pymupdf  # PyMuPDF, reads PDF files
import streamlit as st

# ---------------------------------------------------------------------
# 1. SETTINGS AND TEXT
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CSS_FILE = BASE_DIR / "style.css"
SAMPLE_REPORT_FILE = BASE_DIR / "samples" / "sample_lab_report.pdf"

PAGES = ["Dashboard", "Diabetes Prediction", "Heart Disease Prediction", "Combined Risk",
         "What-If Simulator", "Health Report Analysis", "Evaluation", "About Project"]

DISCLAIMER = ("HealthPredict AI is an educational university project. Its results are "
              "statistical estimates from a machine learning model, <b>not a medical "
              "diagnosis</b>. Please consult a qualified healthcare professional about "
              "any health concern.")

# Guidance text in English and Urdu (page names stay English: they are nav keys)
TRANSLATIONS = {
    "hero_pill": ("AI-powered health risk screening · Educational project",
                  "AI پر مبنی صحت کے خطرات کی جانچ · تعلیمی منصوبہ"),
    "hero_text": ("Estimate diabetes and heart disease risk patterns with two trained Random Forest models. "
                  "Enter values yourself, upload a medical report PDF, explore combined risk, or test how "
                  "changing one measurement changes the estimate.",
                  "دو تربیت یافتہ Random Forest ماڈلز کے ساتھ ذیابیطس اور دل کی بیماری کے خطرات کا اندازہ لگائیں۔ "
                  "خود اقدار درج کریں، طبی رپورٹ PDF اپ لوڈ کریں، یا دیکھیں کہ ایک پیمائش بدلنے سے تخمینہ کیسے بدلتا ہے۔"),
    "disclaimer": (DISCLAIMER,
                   "طبی دستبرداری۔ HealthPredict AI ایک تعلیمی منصوبہ ہے۔ اس کے نتائج مشین لرننگ ماڈل کے "
                   "شماریاتی تخمینے ہیں، طبی تشخیص نہیں۔ کسی بھی صحت کے مسئلے کے لیے مستند طبی ماہر سے مشورہ کریں۔"),
    "model_prediction": ("Model prediction", "ماڈل کی پیش گوئی"),
    "attention_title": ("Values that need attention", "وہ اقدار جن پر توجہ درکار ہے"),
    "download_summary": ("Download result summary", "نتیجے کا خلاصہ ڈاؤن لوڈ کریں"),
    "download_pdf": ("Download PDF report", "PDF رپورٹ ڈاؤن لوڈ کریں"),
}

def t(key):
    """Return a guidance string in the selected language."""
    return TRANSLATIONS[key][1 if st.session_state.get("language") == "اردو" else 0]

# Real test-set results (accuracy is overall; precision/recall/F1 are class 1)
MODEL_RESULTS = {
    "diabetes": {"name": "Diabetes Random Forest", "accuracy": 76.62, "precision": 70, "recall": 59, "f1": 64},
    "heart": {"name": "Heart Disease Random Forest", "accuracy": 79.89, "precision": 78, "recall": 88, "f1": 83},
}

# Decision Tree (baseline) vs Random Forest (selected), from the notebooks
MODEL_COMPARISON = {
    "diabetes": {"label": "Diabetes", "test_size": 154, "confusion_matrix": [[86, 14], [22, 32]],
                 "decision_tree": {"accuracy": 68.18, "precision": 55, "recall": 48, "f1": 51},
                 "random_forest": {"accuracy": 76.62, "precision": 70, "recall": 59, "f1": 64}},
    "heart": {"label": "Heart disease", "test_size": 184, "confusion_matrix": [[57, 25], [12, 90]],
              "decision_tree": {"accuracy": 76.09, "precision": 77, "recall": 80, "f1": 79},
              "random_forest": {"accuracy": 79.89, "precision": 78, "recall": 88, "f1": 83}},
}

# Fictional demo patients (choice values use the exact dropdown labels)
SAMPLE_PATIENTS = {
    "diabetes": {
        "higher": {"Pregnancies": 6, "Glucose": 180, "BloodPressure": 82, "SkinThickness": 35,
                   "Insulin": 160, "BMI": 36.5, "DiabetesPedigreeFunction": 0.65, "Age": 52},
        "lower": {"Pregnancies": 1, "Glucose": 92, "BloodPressure": 68, "SkinThickness": 22,
                  "Insulin": 60, "BMI": 24.5, "DiabetesPedigreeFunction": 0.25, "Age": 28},
    },
    "heart": {
        "higher": {"age": 63, "sex": "Male", "cp": "Typical angina", "trestbps": 150, "chol": 260,
                   "fbs": "Yes (above 120)", "restecg": "Left ventricular hypertrophy", "thalch": 140,
                   "exang": "Yes", "oldpeak": 2.4, "slope": "Flat"},
        "lower": {"age": 38, "sex": "Female", "cp": "Non-anginal pain", "trestbps": 118, "chol": 175,
                  "fbs": "No (120 or below)", "restecg": "Normal", "thalch": 185,
                  "exang": "No", "oldpeak": 0.2, "slope": "Upsloping"},
    },
}

# Inline SVG icons (line icons drawn by the browser)
ICON_PATHS = {
    "home": '<path d="M3 9.5 12 3l9 6.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
    "drop": '<path d="M12 2.7S5 10 5 14.5a7 7 0 0 0 14 0C19 10 12 2.7 12 2.7z"/>',
    "heart": '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 0 0 0-7.8z"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h5"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M17 8l-5-5-5 5M12 3v12"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "layers": '<path d="M12 2 2 7l10 5 10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
}

def icon(name, size=24):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICON_PATHS[name]}</svg>')

# ---------------------------------------------------------------------
# 2. FORM FIELDS — one short row per input
# ---------------------------------------------------------------------

def number_field(label, kind, minimum, maximum, default, help_text, step=None, fmt=None):
    field = {"label": label, "kind": kind, "min": minimum, "max": maximum,
             "default": default, "help": help_text}
    if step is not None:
        field["step"], field["format"] = step, fmt
    return field

def choice_field(label, default, options):
    # options: {text shown to user: exact value the model saw in training}
    return {"label": label, "kind": "choice", "default": default, "options": options}

DIABETES_FIELDS = {
    "Pregnancies": number_field("Pregnancies", "int", 0, 25, 1, "Number of times pregnant (0 if none)."),
    "Glucose": number_field("Glucose (mg/dL)", "int", 0, 600, 117, "Plasma glucose concentration. Enter 0 if unknown - it is treated as missing, exactly as in training."),
    "BloodPressure": number_field("Blood pressure - diastolic (mm Hg)", "int", 0, 250, 72, "Diastolic blood pressure (the lower number). Enter 0 if unknown."),
    "SkinThickness": number_field("Skin thickness (mm)", "int", 0, 120, 23, "Triceps skin fold thickness. Enter 0 if unknown."),
    "Insulin": number_field("Insulin (mu U/ml)", "int", 0, 1000, 30, "2-hour serum insulin. Enter 0 if unknown."),
    "BMI": number_field("BMI (kg/m²)", "float", 0.0, 80.0, 32.0, "Body mass index. Enter 0 if unknown.", 0.1, "%.1f"),
    "DiabetesPedigreeFunction": number_field("Diabetes pedigree function", "float", 0.0, 3.0, 0.372, "A score describing diabetes family history (dataset range is about 0.08 to 2.42).", 0.001, "%.3f"),
    "Age": number_field("Age (years)", "int", 1, 120, 29, "The training data contains ages 21 to 81."),
}

HEART_FIELDS = {
    "age": number_field("Age (years)", "int", 1, 120, 54, "The training data contains ages 28 to 77."),
    "sex": choice_field("Sex", "Male", {"Male": "Male", "Female": "Female"}),
    "cp": choice_field("Chest pain type", "Asymptomatic", {"Typical angina": "typical angina", "Atypical angina": "atypical angina", "Non-anginal pain": "non-anginal", "Asymptomatic": "asymptomatic"}),
    "trestbps": number_field("Resting blood pressure (mm Hg)", "int", 0, 300, 130, "Resting systolic blood pressure (the upper number). Enter 0 if unknown - treated as missing, as in training."),
    "chol": number_field("Serum cholesterol (mg/dL)", "int", 0, 800, 240, "Total cholesterol. Enter 0 if unknown - treated as missing, as in training."),
    "thalch": number_field("Maximum heart rate achieved (bpm)", "int", 40, 250, 150, "Highest heart rate reached during exercise testing."),
    "oldpeak": number_field("ST depression (oldpeak)", "float", -3.0, 8.0, 1.0, "ST depression induced by exercise relative to rest.", 0.1, "%.1f"),
    "fbs": choice_field("Fasting blood sugar > 120 mg/dL", "No (120 or below)", {"No (120 or below)": False, "Yes (above 120)": True}),
    "restecg": choice_field("Resting ECG result", "Normal", {"Normal": "normal", "ST-T wave abnormality": "st-t abnormality", "Left ventricular hypertrophy": "lv hypertrophy"}),
    "exang": choice_field("Exercise-induced angina", "No", {"No": False, "Yes": True}),
    "slope": choice_field("Slope of peak exercise ST segment", "Flat", {"Upsloping": "upsloping", "Flat": "flat", "Downsloping": "downsloping"}),
}

# Everything that differs between the two diseases, in one place.
# zero_missing: columns where 0 means "not measured" (same cleaning as training).
# sources: which extracted PDF value fills which form field.
DISEASES = {
    "diabetes": {
        "name": "Diabetes", "model_file": "diabetes_random_forest.pkl", "fields": DIABETES_FIELDS,
        "features": list(DIABETES_FIELDS), "zero_missing": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
        "groups": [("Patient profile", ["Age", "Pregnancies", "DiabetesPedigreeFunction"]),
                   ("Blood tests", ["Glucose", "Insulin"]), ("Body measurements", ["BloodPressure", "SkinThickness", "BMI"])],
        "age_field": "Age", "age_range": (21, 81), "dataset": "diabetes.csv",
        "class0": "No diabetes", "class1": "Diabetes",
        "positive_title": "Diabetes pattern detected", "negative_title": "No diabetes pattern detected",
        "whatif": ["Glucose", "BMI", "BloodPressure", "Insulin", "Age"],
        "sources": {"Pregnancies": "pregnancies", "Glucose": "glucose", "BloodPressure": "bp_diastolic",
                    "SkinThickness": "skin_thickness", "Insulin": "insulin", "BMI": "bmi", "Age": "age"},
    },
    "heart": {
        "name": "Heart disease", "model_file": "heart_disease_random_forest.pkl", "fields": HEART_FIELDS,
        "features": list(HEART_FIELDS), "zero_missing": ["trestbps", "chol"],
        "groups": [("Patient profile", ["age", "sex"]), ("Cardiac measurements", ["trestbps", "chol", "thalch", "oldpeak"]),
                   ("Clinical indicators", ["cp", "fbs", "restecg", "exang", "slope"])],
        "age_field": "age", "age_range": (28, 77), "dataset": "heart_disease_uci.csv",
        "class0": "No heart disease", "class1": "Heart disease",
        "positive_title": "Heart disease pattern detected", "negative_title": "No heart disease pattern detected",
        "whatif": ["chol", "trestbps", "thalch", "oldpeak", "age"],
        "sources": {"age": "age", "sex": "sex", "cp": "cp", "trestbps": "bp_systolic", "chol": "cholesterol",
                    "fbs": "fbs", "restecg": "restecg", "thalch": "max_heart_rate", "exang": "exang",
                    "oldpeak": "oldpeak", "slope": "slope"},
    },
}

def cfg(disease):
    return DISEASES[disease]

def fields_of(disease):
    return DISEASES[disease]["fields"]

def default_values(disease):
    return {name: field["default"] for name, field in fields_of(disease).items()}

# ---------------------------------------------------------------------
# 3. SMALL DISPLAY HELPERS (HTML building blocks used on every page)
# ---------------------------------------------------------------------

def show_html(markup):
    """Show HTML. Leading spaces are removed so Markdown never treats it as code."""
    cleaned = "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())
    st.markdown(cleaned.replace("$", "&#36;"), unsafe_allow_html=True)

def load_css():
    if CSS_FILE.exists():
        st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    else:
        st.warning("style.css was not found next to app.py, so the default Streamlit look is being used.")

def go_to(page_name):
    st.session_state["page"] = page_name

def page_header(title, subtitle, icon_name):
    show_html(f'<div class="hp-page-header"><div class="hp-page-icon">{icon(icon_name)}</div>'
              f'<div><div class="hp-page-title">{title}</div><p class="hp-page-sub">{subtitle}</p></div></div>')

def section_title(text):
    show_html(f'<div class="hp-section-title">{text}</div>')

def group_title(text):
    show_html(f'<div class="hp-group-title">{text}</div>')

def note_box(text):
    show_html(f'<div class="hp-note">{icon("info", 20)}<div>{text}</div></div>')

def disclaimer_box():
    show_html(f'<div class="hp-disclaimer"><b>Medical disclaimer.</b> {t("disclaimer")}</div>')

def format_percent(value):
    return f"{value:g}%"

def _cls(base, extra=""):
    return base + (f" {extra}" if extra else "")

def metric_html(value, label, css_class=""):
    return f'<div class="{_cls("hp-metric", css_class)}"><b>{value}</b><span>{label}</span></div>'

def bar_html(label, percent, css_class=""):
    return (f'<div class="hp-bar-row"><div class="hp-bar-label"><span>{label}</span>'
            f'<b>{percent:.1f}%</b></div><div class="{_cls("hp-bar", css_class)}">'
            f'<span style="--w:{percent:.1f}%"></span></div></div>')

def card_html(icon_name, color, title, text, accent=""):
    return (f'<div class="{_cls("hp-card", accent)}"><div class="hp-card-icon {color}">{icon(icon_name)}</div>'
            f'<h3>{title}</h3><p>{text}</p></div>')

def grid_html(cards, style=""):
    style_attr = f' style="{style}"' if style else ""
    return f'<div class="hp-grid"{style_attr}>' + "".join(cards) + "</div>"

def chips_html(pairs):
    return '<div class="hp-chips">' + "".join(
        f'<span class="hp-chip">{icon(name, 16)}{label}</span>' for label, name in pairs) + "</div>"

def attention_html(title, items, footer=""):
    rows = "".join(f"<li>{html_lib.escape(item)}</li>" for item in items)
    return f'<div class="hp-attention"><div class="hp-attention-title">{title}</div><ul>{rows}</ul>{footer}</div>'

def model_card_html(disease, bar_class=""):
    """Dashboard card: the four test metrics as bars."""
    data = MODEL_RESULTS[disease]
    bars = "".join(
        f'<div class="hp-bar-row"><div class="hp-bar-label"><span>{label}</span>'
        f'<b>{format_percent(data[key])}</b></div><div class="{_cls("hp-bar", bar_class)}">'
        f'<span style="--w:{data[key]}%"></span></div></div>'
        for label, key in [("Accuracy", "accuracy"), ("Precision (class 1)", "precision"),
                           ("Recall (class 1)", "recall"), ("F1-score (class 1)", "f1")])
    tag = "Diabetes" if disease == "diabetes" else "Heart disease"
    return (f'<div class="hp-model-card"><div class="hp-model-head"><h3>{data["name"]}</h3>'
            f'<span class="{_cls('hp-tag', bar_class)}">{tag}</span></div>{bars}</div>')

# ---------------------------------------------------------------------
# 4. MODEL LOADING AND PREDICTION
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model(file_name):
    """Load a saved model with joblib. Returns (model, error_message)."""
    model_path = MODELS_DIR / file_name
    if not model_path.exists():
        return None, f"Model file not found: {model_path}. Place the .pkl file inside the 'models' folder."
    try:
        return joblib.load(model_path), None
    except Exception as error:
        return None, (f"The model file {file_name} could not be loaded ({error}). "
                      "Install the package versions listed in requirements.txt.")

def validate_inputs(disease, selected):
    """Return error messages (empty list means everything is valid)."""
    errors = []
    for name, field in fields_of(disease).items():
        value = selected.get(name)
        if value is None:
            errors.append(f"<b>{field['label']}</b> is required.")
        elif field["kind"] != "choice" and not (field["min"] <= value <= field["max"]):
            errors.append(f"<b>{field['label']}</b> must be between {field['min']} and {field['max']}.")
    return errors

def build_dataframe(disease, model, selected):
    """One-row DataFrame with the exact feature names/order from training.

    Choice fields are converted to the original training values. The saved
    pipeline does its own encoding and imputation.
    """
    config = cfg(disease)
    row = {}
    for name in config["features"]:
        field = config["fields"][name]
        row[name] = field["options"][selected[name]] if field["kind"] == "choice" else float(selected[name])
    data = pd.DataFrame([row], columns=config["features"])
    # Same cleaning as training: a 0 in these columns means "not measured"
    data[config["zero_missing"]] = data[config["zero_missing"]].replace(0, np.nan)
    if hasattr(model, "feature_names_in_"):
        data = data[list(model.feature_names_in_)]
    return data

def run_model(model, input_data):
    probabilities = None
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(input_data)[0]
        probabilities = {int(c): float(p) for c, p in zip(model.classes_, values)}
    return {"predicted_class": int(model.predict(input_data)[0]),
            "probabilities": probabilities, "input_data": input_data}

def make_prediction(disease, selected, source="Prediction form"):
    """Run one prediction. Returns (result, error_message)."""
    model, error = load_model(cfg(disease)["model_file"])
    if error:
        return None, error
    try:
        result = run_model(model, build_dataframe(disease, model, selected))
        result.update({"disease": disease, "selected": dict(selected)})
        record_history(disease, result["predicted_class"],
                       (result["probabilities"] or {}).get(1, 0.0) * 100, source)
        return result, None
    except Exception as prediction_error:
        return None, f"The model could not make a prediction: {prediction_error}"

def predict_probability(disease, selected):
    """Return (predicted_class, probability_of_class_1_percent, error)."""
    model, error = load_model(cfg(disease)["model_file"])
    if error:
        return None, None, error
    try:
        result = run_model(model, build_dataframe(disease, model, selected))
        return result["predicted_class"], (result["probabilities"] or {}).get(1, 0.0) * 100, None
    except Exception as prediction_error:
        return None, None, f"The model could not make a prediction: {prediction_error}"

def show_validation_errors(errors):
    items = "".join(f"<li>{message}</li>" for message in errors)
    st.markdown(f"**Please fix the following before predicting:**<ul>{items}</ul>", unsafe_allow_html=True)

def record_history(disease, predicted_class, probability_percent, source):
    """Keep a session-only history so users can see trends across checks."""
    try:
        from datetime import datetime
        history = st.session_state.setdefault("prediction_history", [])
        history.append({"Check": len(history) + 1, "Time": datetime.now().strftime("%H:%M:%S"),
                        "Disease": cfg(disease)["name"], "Source": source,
                        "Predicted class": int(predicted_class),
                        "Probability %": round(float(probability_percent), 1)})
    except Exception:
        pass  # history is a convenience; never let it break a prediction

# ---------------------------------------------------------------------
# 4B. GUIDANCE: estimate band, warnings, attention values, summaries
# ---------------------------------------------------------------------

def estimate_band(probability_percent):
    """Display band for the gauge. The model's class decision is unchanged."""
    if probability_percent < 30:
        return "Lower model estimate"
    if probability_percent <= 60:
        return "Moderate model estimate"
    return "Higher model estimate"

def training_range_warnings(disease, selected):
    """Warnings when inputs fall outside what the model saw in training."""
    if not selected:
        return []
    config = cfg(disease)
    warnings = []
    low, high = config["age_range"]
    age = selected.get(config["age_field"])
    if age is not None and not (low <= float(age) <= high):
        warnings.append(f"Age {float(age):g} is outside the training age range ({low}-{high} years), "
                        "so this estimate may be less reliable.")
    missing = [n for n in config["zero_missing"] if float(selected.get(n) or 0) == 0]
    if disease == "diabetes" and len(missing) >= 2:
        warnings.append(f"{len(missing)} measurements were entered as 0 (not measured) and were filled by the "
                        "model's median imputer. More real measurements would make the estimate more trustworthy.")
    if disease == "heart" and missing:
        warnings.append("Resting blood pressure and/or cholesterol was entered as 0 (not measured) and was "
                        "filled by the model's imputer, so treat this estimate with extra care.")
    return warnings

# Attention rules: (field, [(minimum value, message), ...]) — first match wins.
# Messages use {v} for the entered value. This guidance comes from usual
# measurement ranges, NOT from the model (a Random Forest gives no single reason).
ATTENTION_RULES = {
    "diabetes": [
        ("Glucose", [(140, "Glucose ({v:g} mg/dL) is high and needs medical attention."), (100, "Glucose ({v:g} mg/dL) is on the higher side; discuss it with a clinician.")]),
        ("BMI", [(30, "BMI ({v:g} kg/m²) is in the obesity range."), (25, "BMI ({v:g} kg/m²) is in the overweight range.")]),
        ("BloodPressure", [(90, "Diastolic blood pressure ({v:g} mm Hg) is high."), (80, "Diastolic blood pressure ({v:g} mm Hg) is elevated.")]),
        ("Age", [(45, "Age ({v:g} years) is itself a diabetes risk factor.")]),
    ],
    "heart": [
        ("trestbps", [(140, "Resting blood pressure ({v:g} mm Hg) is high."), (130, "Resting blood pressure ({v:g} mm Hg) is elevated.")]),
        ("chol", [(240, "Total cholesterol ({v:g} mg/dL) is high."), (200, "Total cholesterol ({v:g} mg/dL) is borderline high.")]),
        ("oldpeak", [(2, "ST depression / oldpeak ({v:g}) is high."), (1, "ST depression / oldpeak ({v:g}) is elevated.")]),
        ("age", [(55, "Age ({v:g} years) is itself a heart-disease risk factor.")]),
    ],
}

def attention_items(disease, selected):
    """Plain-language list (max 5) of entered values that need attention."""
    if not selected:
        return []
    items = []
    for name, rules in ATTENTION_RULES[disease]:
        if disease == "heart" and name == "oldpeak":
            if str(selected.get("fbs", "")).startswith("Yes"):
                items.append("Fasting blood sugar above 120 mg/dL was recorded.")
            if str(selected.get("exang", "")) == "Yes":
                items.append("Exercise-induced angina was recorded as Yes.")
        value = selected.get(name)
        if value is None:
            continue
        for minimum, message in rules:
            if float(value) >= minimum:
                items.append(message.format(v=float(value)))
                break
    return items[:5]

def build_summary_text(result):
    """A plain-text summary the user can download and discuss with a doctor."""
    disease = result["disease"]
    config = cfg(disease)
    selected = result.get("selected") or {}
    probabilities = result.get("probabilities") or {}
    class_name = config["class1"] if result["predicted_class"] == 1 else config["class0"]
    lines = ["HealthPredict AI - Result Summary", "=================================",
             f"Check: {config['name']}",
             f"Model prediction: Class {result['predicted_class']} - {class_name}"]
    if probabilities:
        probability = probabilities.get(1, 0.0) * 100
        lines.append(f"Model probability of class 1: {probability:.1f}% ({estimate_band(probability)})")
    lines += ["", "Entered values:"] + [
        f"- {field['label']}: {selected[name]}"
        for name, field in config["fields"].items() if name in selected]
    for title, items in [("Values that need attention:", attention_items(disease, selected)),
                         ("Reliability warnings:", training_range_warnings(disease, selected))]:
        if items:
            lines += ["", title] + [f"- {item}" for item in items]
    lines += ["", "Important: HealthPredict AI is an educational university project. This result is a",
              "statistical estimate from a machine learning model, not a medical diagnosis.",
              "Please consult a qualified healthcare professional about any health concern."]
    return "\n".join(lines)

def build_combined_summary(diabetes_result, heart_result, combined_score):
    return "\n".join([
        "HealthPredict AI - Combined Cardio-Metabolic Summary",
        "=====================================================",
        f"Diabetes estimate: class {diabetes_result[0]}, probability {diabetes_result[1]:.1f}%",
        f"Heart disease estimate: class {heart_result[0]}, probability {heart_result[1]:.1f}%",
        f"Combined score (average of the two probabilities): {combined_score:.1f}% ({estimate_band(combined_score)})",
        "",
        "The combined score is an educational summary of two separate model",
        "estimates. It is not a diagnosis. Shared drivers such as BMI, blood",
        "pressure, glucose and cholesterol affect both conditions, so a",
        "clinician review is recommended when either estimate is high.",
    ])

def generate_pdf_report(result):
    """Build a one-page PDF result report with PyMuPDF. Returns bytes."""
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((56, 64), "HealthPredict AI - Result Report", fontsize=18, color=(0.04, 0.15, 0.27))
    page.insert_text((56, 86), "Educational estimate only - not a medical diagnosis",
                     fontsize=10, color=(0.45, 0.25, 0.02))
    body = "\n".join(build_summary_text(result).splitlines()[2:])  # PDF has its own title
    page.insert_textbox(pymupdf.Rect(56, 110, 556, 760), body, fontsize=10.5, color=(0.09, 0.15, 0.23))
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes

# ---------------------------------------------------------------------
# 4C. SAMPLE PATIENTS, BMI CALCULATOR, EVALUATION DATA
# ---------------------------------------------------------------------

def apply_sample_patient(disease, sample_name):
    sample = dict(SAMPLE_PATIENTS[disease][sample_name])
    for name, value in sample.items():
        st.session_state[f"{disease}_{name}"] = value
    st.session_state[f"{disease}_saved_inputs"] = sample
    st.session_state.pop(f"{disease}_result", None)

def reset_form_values(disease):
    defaults = default_values(disease)
    for name, value in defaults.items():
        st.session_state[f"{disease}_{name}"] = value
    st.session_state[f"{disease}_saved_inputs"] = defaults
    st.session_state.pop(f"{disease}_result", None)

def render_sample_controls(disease):
    section_title("Quick demo samples")
    st.caption("Fictional demo patients for fast, repeatable testing. You can edit every value after loading one.")
    buttons = [("Load sample: Higher risk", f"{disease}_sample_higher", apply_sample_patient, (disease, "higher"), "primary"),
               ("Load sample: Lower risk", f"{disease}_sample_lower", apply_sample_patient, (disease, "lower"), "secondary"),
               ("Reset form", f"{disease}_reset", reset_form_values, (disease,), "secondary")]
    for column, (label, key, callback, args, button_type) in zip(st.columns(3), buttons):
        with column:
            st.button(label, key=key, on_click=callback, args=args, type=button_type)

def apply_bmi_calculation():
    """BMI = weight (kg) / height (m)^2 — fills the diabetes BMI field."""
    height_cm = float(st.session_state.get("bmi_height_cm") or 0)
    weight_kg = float(st.session_state.get("bmi_weight_kg") or 0)
    if height_cm <= 0:
        return
    bmi = max(0.0, min(80.0, round(weight_kg / ((height_cm / 100) ** 2), 1)))
    st.session_state["diabetes_BMI"] = bmi
    saved = dict(st.session_state.get("diabetes_saved_inputs") or default_values("diabetes"))
    saved["BMI"] = bmi
    st.session_state["diabetes_saved_inputs"] = saved
    st.session_state.pop("diabetes_result", None)

def render_bmi_calculator():
    section_title("BMI calculator")
    st.caption("BMI = weight in kg / (height in metres)². The result fills the BMI field below.")
    columns = st.columns([1, 1, 1])
    with columns[0]:
        st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0, step=0.5, key="bmi_height_cm")
    with columns[1]:
        st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=70.0, step=0.5, key="bmi_weight_kg")
    with columns[2]:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        st.button("Calculate and fill BMI", key="bmi_calculate", on_click=apply_bmi_calculation, type="primary")

def get_feature_importance(disease):
    """Random Forest feature importances as [(readable_name, percent), ...]."""
    model, error = load_model(cfg(disease)["model_file"])
    if error:
        return []
    try:
        importances = [float(v) * 100 for v in model.named_steps["classifier"].feature_importances_]
        if disease == "diabetes":
            names = list(getattr(model, "feature_names_in_", cfg(disease)["features"]))
        else:
            names = [raw.split("__", 1)[-1].replace("_", " ")
                     for raw in model.named_steps["preprocessor"].get_feature_names_out()]
        return sorted(zip(names, importances), key=lambda pair: -pair[1])
    except Exception:
        return []

@st.cache_data(show_spinner=False)
def compute_evaluation(disease):
    """Recompute test-set evaluation from the SAVED model.

    Uses the same stratified 80/20 split (random_state 42) as the notebooks,
    so accuracy and the confusion matrix reproduce the reported results
    exactly, while ROC-AUC and threshold trade-offs add new evidence.
    Returns None when the dataset file is unavailable.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
    from sklearn.model_selection import train_test_split

    config = cfg(disease)
    dataset_file = BASE_DIR / "datasets" / config["dataset"]
    model, error = load_model(config["model_file"])
    if error or not dataset_file.exists():
        return None

    frame = pd.read_csv(dataset_file)
    if disease == "diabetes":
        features, target = frame.drop("Outcome", axis=1).copy(), frame["Outcome"]
    else:
        features = frame.drop(["id", "dataset", "num", "ca", "thal"], axis=1).copy()
        target = (frame["num"] > 0).astype(int)
    features[config["zero_missing"]] = features[config["zero_missing"]].replace(0, np.nan)

    _, x_test, _, y_test = train_test_split(features, target, test_size=0.20, random_state=42, stratify=target)
    probabilities = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
    predictions = model.predict(x_test)
    fpr, tpr, _ = roc_curve(y_test, probabilities)

    def percent(part, whole):
        return round(part / whole * 100, 1) if whole else 0

    thresholds = []
    for threshold in (0.30, 0.40, 0.50, 0.60, 0.70):
        tn, fp, fn, tp = confusion_matrix(y_test, (probabilities >= threshold).astype(int)).ravel()
        thresholds.append({"Threshold": f"{threshold:.2f}",
                           "Sensitivity (recall) %": percent(tp, tp + fn),
                           "Specificity %": percent(tn, tn + fp),
                           "Precision %": percent(tp, tp + fp),
                           "Missed positives": int(fn), "False alarms": int(fp)})

    return {"accuracy": round(float(accuracy_score(y_test, predictions)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 3),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "test_size": int(len(y_test)),
            "roc_points": pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr}),
            "thresholds": pd.DataFrame(thresholds),
            "y_test": [int(v) for v in y_test],
            "probabilities": [float(v) for v in probabilities]}

# ---------------------------------------------------------------------
# 5. RESULT CARD
# ---------------------------------------------------------------------

def render_result_card(result):
    """Result card with probability gauge, guidance, warnings and downloads."""
    config = cfg(result["disease"])
    is_positive = result["predicted_class"] == 1
    title = config["positive_title"] if is_positive else config["negative_title"]
    class_name = config["class1"] if is_positive else config["class0"]
    probabilities = result["probabilities"]

    gauge_html = bars_html = ""
    if probabilities is not None:
        p1 = probabilities.get(1, 0.0) * 100
        gauge_html = (f'<div class="hp-gauge" style="--pct:{p1:.1f}"><div class="hp-gauge-inner">'
                      f'<b>{p1:.1f}%</b><small>probability of class 1</small></div></div>')
        bars_html = ('<div class="hp-result-bars">'
                     + bar_html(f"Class 0 - {config['class0']}", probabilities.get(0, 0.0) * 100)
                     + bar_html(f"Class 1 - {config['class1']}", p1, "rose") + "</div>")

    show_html(f"""
        <div class="hp-result {'positive' if is_positive else ''}">
            <div class="hp-result-label">{t("model_prediction")}</div>
            <div class="hp-result-main">
                {gauge_html}
                <div class="hp-result-text">
                    <span class="hp-class-pill">Predicted class: {result["predicted_class"]} - {class_name}</span>
                    <h3>{title}</h3>
                    <p>This is the output of the saved Random Forest model for the values you entered.
                    It describes a statistical pattern, not your health status.</p>
                </div>
            </div>
            {bars_html}
            <div class="hp-result-note">{icon("shield", 18)}<div>
                <b>Educational estimate only.</b> This result is not a confirmed diagnosis and has not been
                clinically validated. Please consult a qualified healthcare professional for any health concern.
            </div></div>
        </div>
    """)

    selected = result.get("selected") or {}
    if probabilities is not None:
        show_html(f'<div class="hp-note">{icon("activity", 20)}<div>'
                  f'<b>{estimate_band(probabilities.get(1, 0.0) * 100)}.</b> This band only helps you read '
                  f'the probability gauge. The predicted class above is still the model\'s own decision.</div></div>')

    attention = attention_items(result["disease"], selected)
    if attention:
        footer = ("<p>These points come from the entered measurements and usual ranges. "
                  "They are educational guidance, not the model's exact internal reason.</p>")
        show_html(attention_html(t("attention_title"), attention, footer))

    for warning in training_range_warnings(result["disease"], selected):
        st.warning(warning)

    downloads = [(t("download_summary"), build_summary_text(result), "summary.txt", "text/plain", "download_summary"),
                 (t("download_pdf"), generate_pdf_report(result), "report.pdf", "application/pdf", "download_pdf")]
    for column, (label, data, suffix, mime, key) in zip(st.columns(2), downloads):
        with column:
            st.download_button(label, data=data, file_name=f"healthpredict_{result['disease']}_{suffix}",
                               mime=mime, key=f"{key}_{result['disease']}")

    with st.expander("See the exact data sent to the model"):
        st.caption("Empty cells (NaN) are values that were entered as 0, which the model's own imputer fills in.")
        st.dataframe(result["input_data"])

# ---------------------------------------------------------------------
# 6. FORM WIDGETS (shared by prediction pages and the report page)
# ---------------------------------------------------------------------

def render_field(field, key, initial, hint=""):
    """Draw one input widget (number box or dropdown) and return its value."""
    label = field["label"] + (f"  ·  {hint}" if hint else "")
    if field["kind"] == "choice":
        choices = list(field["options"])
        index = choices.index(initial) if initial in choices else None
        return st.selectbox(label, choices, index=index, key=key, help=field.get("help"),
                            placeholder="Select an option")
    if field["kind"] == "int":
        value = None if initial is None else int(round(initial))
        return st.number_input(label, min_value=int(field["min"]), max_value=int(field["max"]),
                               value=value, step=1, key=key, help=field.get("help"),
                               placeholder="Enter a value")
    value = None if initial is None else float(initial)
    return st.number_input(label, min_value=float(field["min"]), max_value=float(field["max"]),
                           value=value, step=float(field.get("step", 0.1)),
                           format=field.get("format", "%.2f"), key=key, help=field.get("help"),
                           placeholder="Enter a value")

def render_form_groups(disease, key_prefix, initial_values, hints=None):
    """Lay fields out in one column per group. Returns {field name: value}."""
    hints = hints or {}
    selected = {}
    for column, (title, field_names) in zip(st.columns(len(cfg(disease)["groups"])), cfg(disease)["groups"]):
        with column:
            group_title(title)
            for name in field_names:
                selected[name] = render_field(fields_of(disease)[name], f"{key_prefix}_{name}",
                                              initial_values.get(name), hints.get(name, ""))
    return selected

# ---------------------------------------------------------------------
# 7. PDF TEXT EXTRACTION
#    Simple text patterns (regular expressions). Deliberately cautious:
#    a value is used only when found in the text AND in a plausible range.
# ---------------------------------------------------------------------

# Number measurements: (title, unit, label patterns, min, max, gap, extras)
NUMBER_SPECS = {
    "age": ("Age", "years", [r"\bage\b\s*(?:/\s*(?:sex|gender))?"], 1, 120, 12, {}),
    "pregnancies": ("Pregnancies", "", [r"pregnanc(?:y|ies)", r"\bgravida\b"], 0, 25, 12, {}),
    "glucose": ("Glucose", "mg/dL", [r"glucose", r"blood\s*sugar", r"\bFBS\b", r"\bFBG\b", r"\bRBS\b"],
                20, 600, 40, {"exclude_before": r"urine|hba1c|a1c|average|estimated|eag", "mmol_factor": 18.016}),
    "insulin": ("Insulin", "mu U/ml", [r"insulin"], 1, 1000, 30, {"exclude_before": r"anti|proinsulin"}),
    "skin_thickness": ("Skin thickness", "mm",
                       [r"skin\s*-?\s*fold(?:\s*thickness)?", r"skin\s*thickness", r"triceps\s*(?:skin\s*-?\s*fold)?"],
                       1, 120, 25, {}),
    "bmi": ("BMI", "kg/m²", [r"\bBMI\b", r"body\s*mass\s*index"], 8, 80, 25, {}),
    "cholesterol": ("Total cholesterol", "mg/dL", [r"(?:total\s*)?cholesterol(?:\s*,?\s*total)?"],
                    50, 700, 40, {"exclude_before": r"hdl|ldl|vldl|non[\s-]*hdl",
                                  "exclude_inside": r"hdl|ldl|ratio", "mmol_factor": 38.67}),
    "max_heart_rate": ("Maximum heart rate", "bpm",
                       [r"max(?:imum)?\.?\s*heart\s*rate", r"peak\s*heart\s*rate", r"\bthalach?\b"], 40, 250, 25, {}),
    "oldpeak": ("ST depression (oldpeak)", "", [r"\boldpeak\b", r"st\s*depression"], -3, 8, 25, {}),
}

# Rows of the extraction results table: (key, title, unit)
RESULT_ROWS = [
    ("age", "Age", "years"), ("sex", "Sex", ""), ("pregnancies", "Pregnancies", ""),
    ("glucose", "Glucose", "mg/dL"), ("bp_systolic", "Blood pressure - systolic", "mm Hg"),
    ("bp_diastolic", "Blood pressure - diastolic", "mm Hg"), ("insulin", "Insulin", "mu U/ml"),
    ("skin_thickness", "Skin thickness", "mm"), ("bmi", "BMI", "kg/m²"),
    ("cholesterol", "Total cholesterol", "mg/dL"), ("max_heart_rate", "Maximum heart rate", "bpm"),
    ("oldpeak", "ST depression (oldpeak)", ""), ("cp", "Chest pain type", ""),
    ("fbs", "Fasting blood sugar > 120", ""), ("restecg", "Resting ECG", ""),
    ("exang", "Exercise-induced angina", ""), ("slope", "ST segment slope", ""),
]

YES_NO = [(r"\b(?:true|yes)\b", True), (r"\b(?:false|no)\b", False)]

# Choice measurements: (key, label pattern, [(word pattern, value), ...])
CHOICE_SPECS = [
    ("cp", r"chest\s*pain(?:\s*type)?", [(r"atypical\s*angina", "atypical angina"), (r"typical\s*angina", "typical angina"), (r"non[\s-]*anginal", "non-anginal"), (r"asymptomatic", "asymptomatic")]),
    ("fbs", r"fasting\s*blood\s*sugar\s*(?:>|greater\s*than)\s*120(?:\s*mg/dl)?|\bfbs\s*>\s*120", YES_NO),
    ("restecg", r"resting\s*(?:ecg|ekg|electrocardiogra\w*)|\brestecg\b", [(r"normal", "normal"), (r"st[\s-]*t(?:\s*wave)?\s*abnormality", "st-t abnormality"), (r"(?:lv|left\s*ventricular)\s*hypertrophy", "lv hypertrophy")]),
    ("exang", r"exercise[\s-]*induced\s*angina|\bexang\b", YES_NO),
    ("slope", r"\bslope\b|peak\s*exercise\s*st\s*segment", [(r"upsloping", "upsloping"), (r"flat", "flat"), (r"downsloping", "downsloping")]),
]

def empty_result(note=""):
    return {"value": None, "snippet": "", "note": note}

def shorten(text, limit=90):
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit] + "..."

def find_number(text, spec):
    """Look for 'label ... number' and return the first plausible value."""
    _, unit, labels, minimum, maximum, gap, extra = spec
    valid, rejected = [], []
    for label in labels:
        pattern = label + r"[^\d\-]{0," + str(gap) + r"}?(-?\d+(?:\.\d+)?)\s*(mmol\s*/\s*l)?"
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            before = text[max(0, match.start() - 20):match.start()]
            if extra.get("exclude_before") and re.search(extra["exclude_before"], before, re.IGNORECASE):
                continue
            if extra.get("exclude_inside") and re.search(extra["exclude_inside"], match.group(0), re.IGNORECASE):
                continue
            value, note = float(match.group(1)), ""
            if match.group(2) and extra.get("mmol_factor"):  # report uses mmol/L: convert to mg/dL
                note = f"Converted from {value:g} mmol/L to mg/dL."
                value = round(value * extra["mmol_factor"], 1)
            if minimum <= value <= maximum:
                valid.append({"value": value, "snippet": shorten(match.group(0)), "note": note})
            else:
                rejected.append(value)
    if valid:
        chosen = dict(valid[0])
        different = sorted({item["value"] for item in valid})
        if len(different) > 1:
            shown = ", ".join(f"{v:g}" for v in different[:4])
            chosen["note"] = (chosen["note"] + f" Several different values found ({shown}); the first was used.").strip()
        return chosen
    if rejected:
        return empty_result(f"Found {rejected[0]:g}, which is outside the expected range "
                            f"{minimum}-{maximum} {unit} - the unit may differ, so it was not used.")
    return empty_result()

def find_blood_pressure(text):
    """Return (systolic, diastolic) results. Reads '120/80' or 'Systolic: 120'."""
    pair = re.search(r"(?:blood\s*pressure|\bBP\b)[^\d]{0,25}?(\d{2,3})\s*/\s*(\d{2,3})", text, re.IGNORECASE)
    if pair:
        systolic, diastolic = int(pair.group(1)), int(pair.group(2))
        if 70 <= systolic <= 260 and 40 <= diastolic <= 150 and systolic > diastolic:
            snippet = shorten(pair.group(0))
            return ({"value": float(systolic), "snippet": snippet, "note": ""},
                    {"value": float(diastolic), "snippet": snippet, "note": ""})
        invalid = empty_result(f"Found {systolic}/{diastolic}, which is not a plausible blood pressure - not used.")
        return invalid, dict(invalid)
    systolic = find_number(text, ("", "mm Hg", [r"systolic(?:\s*(?:bp|blood\s*pressure))?"], 70, 260, 20, {}))
    diastolic = find_number(text, ("", "mm Hg", [r"diastolic(?:\s*(?:bp|blood\s*pressure))?"], 40, 150, 20, {}))
    return systolic, diastolic

def find_choice(text, label_pattern, options, window=40):
    """Find a label, then look for one of the allowed words right after it."""
    for label_match in re.finditer(label_pattern, text, flags=re.IGNORECASE):
        after = text[label_match.end():label_match.end() + window]
        found = [(m.start(), value) for pattern, value in options
                 if (m := re.search(pattern, after, flags=re.IGNORECASE))]
        if found:
            snippet = shorten(text[label_match.start():label_match.end() + window], 70)
            return {"value": min(found)[1], "snippet": snippet, "note": ""}
    return empty_result()

def find_sex(text):
    patterns = [r"\b(?:sex|gender)\b\s*[:\-]?\s*(male|female|m|f)\b",
                r"\bage\s*/\s*(?:sex|gender)\s*[:\-]?\s*\d{1,3}\s*(?:years?|yrs?|y)?\s*[/,\-]?\s*(male|female|m|f)\b"]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = "Male" if match.group(1).lower().startswith("m") else "Female"
            return {"value": value, "snippet": shorten(match.group(0)), "note": ""}
    return empty_result()

def extract_measurements(text):
    """Run every extractor. Returns {key: {value, snippet, note}}."""
    text = text.replace("\u00a0", " ")
    found = {key: find_number(text, spec) for key, spec in NUMBER_SPECS.items()}
    found["bp_systolic"], found["bp_diastolic"] = find_blood_pressure(text)
    found["sex"] = find_sex(text)
    for key, label_pattern, options in CHOICE_SPECS:
        found[key] = find_choice(text, label_pattern, options)
    return found

def analyse_pdf(pdf_bytes, file_name):
    """Read a PDF fully in memory (nothing is saved) and extract values."""
    report = {"file_name": file_name, "error": None, "is_scanned": False, "pages": 0,
              "characters": 0, "text_preview": "", "measurements": {}}
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        report["error"] = "This file could not be opened as a PDF. It may be damaged or not a real PDF file."
        return report
    try:
        if document.needs_pass:
            report["error"] = "This PDF is password-protected. Please remove the password and upload it again."
            return report
        report["pages"] = document.page_count
        page_texts = [page.get_text() for page in document]
        has_images = any(page.get_images() for page in document)
    except Exception:
        report["error"] = "The PDF was opened but its content could not be read."
        return report
    finally:
        document.close()

    text = "\n".join(page_texts)
    report["characters"] = len(text.strip())
    report["text_preview"] = text.strip()[:4000]
    if report["characters"] < 30:  # almost no selectable text -> scanned/image PDF
        report["is_scanned"] = True
        report["has_images"] = has_images
        return report
    report["measurements"] = extract_measurements(text)
    return report

def status_of(item):
    if item["value"] is not None and not item["note"]:
        return "Found", "ok"
    if item["value"] is not None:
        return "Check", "warn"
    if item["note"]:
        return "Unreliable", "bad"
    return "Not found", "none"

def render_extraction_table(measurements):
    rows = ""
    for key, title, unit in RESULT_ROWS:
        item = measurements.get(key, empty_result())
        status_text, status_class = status_of(item)
        if item["value"] is None:
            shown = "-"
        elif isinstance(item["value"], float):
            shown = f"{item['value']:g} {unit}".strip()
        else:
            shown = str(item["value"])
        detail = html_lib.escape(item["snippet"])
        if item["note"]:
            detail += f"<br><i>{html_lib.escape(item['note'])}</i>"
        rows += (f"<tr><td><b>{title}</b></td><td>{html_lib.escape(shown)}</td>"
                 f'<td><span class="hp-badge {status_class}">{status_text}</span></td>'
                 f'<td class="muted">{detail or "-"}</td></tr>')
    show_html(f'<div class="hp-table-wrap"><table class="hp-table">'
              f'<thead><tr><th>Measurement</th><th>Extracted value</th><th>Status</th>'
              f'<th>Matched text / note</th></tr></thead><tbody>{rows}</tbody></table></div>')

def prefill_for_field(field, raw_value):
    """Turn an extracted value into something the form widget accepts (or None)."""
    if raw_value is None:
        return None
    if field["kind"] == "choice":
        for label, model_value in field["options"].items():
            if model_value == raw_value and type(model_value) is type(raw_value):
                return label
        return None
    return raw_value if field["min"] <= raw_value <= field["max"] else None

# ---------------------------------------------------------------------
# 8. PAGES
# ---------------------------------------------------------------------

def render_sidebar():
    with st.sidebar:
        show_html(f'<div class="hp-brand"><div class="hp-brand-logo">{icon("activity", 24)}</div>'
                  f'<div><div class="hp-brand-name">HealthPredict AI</div>'
                  f'<div class="hp-brand-sub">Health risk insights</div></div></div>'
                  f'<div class="hp-side-label">Navigation</div>')
        st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
        st.selectbox("Language / زبان", ["English", "اردو"], key="language")
        status_rows = ""
        for disease, label in [("diabetes", "Diabetes model"), ("heart", "Heart disease model")]:
            ready = load_model(cfg(disease)["model_file"])[1] is None
            status_rows += (f'<div class="hp-status-row"><span class="hp-dot {"ok" if ready else "bad"}"></span>'
                            f'{label} {"ready" if ready else "missing"}</div>')
        show_html(f'<div class="hp-side-card"><div class="hp-side-label" style="margin:0 0 .4rem">Model status</div>'
                  f'{status_rows}</div>'
                  f'<div class="hp-side-card">Educational use only. Results are estimates, not a medical diagnosis.</div>')

def page_dashboard():
    show_html(f"""
        <div class="hp-hero">
            <svg class="hp-hero-ecg" viewBox="0 0 400 120" fill="none" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
                <path d="M0 62 H90 L110 62 L128 18 L152 106 L172 40 L188 62 H260 L280 62 L296 30 L316 92 L332 62 H400"/>
            </svg>
            <span class="hp-hero-pill">{t("hero_pill")}</span>
            <div class="hp-hero-title">Welcome to <span>HealthPredict AI</span></div>
            <p class="hp-hero-text">{t("hero_text")}</p>
            <div class="hp-hero-stats">
                <div><b>2</b><span>Trained Random Forest models</span></div>
                <div><b>0.82 / 0.90</b><span>Test ROC-AUC (diabetes / heart)</span></div>
                <div><b>PDF</b><span>Report extraction + PDF results</span></div>
                <div><b>EN / اردو</b><span>Guidance language toggle</span></div>
            </div>
        </div>
    """)

    section_title("What would you like to do?")
    features = [
        ("drop", "teal", "accent-teal", "Diabetes Prediction", "Enter 8 clinical measurements such as glucose, BMI and age to get a diabetes risk estimate."),
        ("heart", "rose", "accent-rose", "Heart Disease Prediction", "Provide 11 cardiac and clinical indicators to estimate a heart disease risk pattern."),
        ("upload", "cyan", "accent-cyan", "Health Report Upload", "Upload a text-based PDF report, review the extracted values, then run a prediction."),
        ("layers", "navy", "accent-teal", "Combined Risk", "Run both models together for one cardio-metabolic summary with shared risk drivers."),
        ("chart", "amber", "accent-cyan", "What-If Simulator", "Move one measurement at a time and watch the model estimate change live."),
        ("cpu", "teal", "accent-rose", "Evaluation", "ROC curves, threshold trade-offs and feature importance — the evidence behind the models."),
    ]
    targets = ["Diabetes Prediction", "Heart Disease Prediction", "Health Report Analysis",
               "Combined Risk", "What-If Simulator", "Evaluation"]
    for row_start in range(0, len(features), 3):
        for column, (feature, target) in zip(st.columns(3), zip(features[row_start:row_start + 3],
                                                                 targets[row_start:row_start + 3])):
            icon_name, color, accent, title, text = feature
            with column:
                show_html(card_html(icon_name, color, title, text, accent))
                st.button(f"Open {title}", key=f"open_{target}", on_click=go_to, args=(target,), type="primary")

    section_title("Project highlights")
    show_html(grid_html([
        card_html("cpu", "teal", "Pre-trained pipelines",
                  "Saved Scikit-learn pipelines include their own imputers and encoders. Nothing is retrained."),
        card_html("file", "cyan", "Report analysis",
                  "PyMuPDF reads text-based PDFs and every extracted value stays editable before prediction."),
        card_html("lock", "navy", "Private by design",
                  "Uploaded reports are processed in memory only and are never saved to disk."),
        card_html("check", "amber", "Input validation",
                  "Required fields, ranges and clear error messages guard every prediction."),
    ]))

    section_title("Model performance summary")
    show_html('<p style="color:#64748B;margin:-.4rem 0 1rem;font-size:.9rem">Test-set results. Accuracy is overall; precision, recall and F1-score are for class 1.</p>')
    for column, (disease, bar_class) in zip(st.columns(2), [("diabetes", ""), ("heart", "rose")]):
        with column:
            show_html(model_card_html(disease, bar_class))

    section_title("Technology overview")
    show_html(chips_html([("Python", "cpu"), ("Streamlit", "layers"), ("Custom CSS", "file"), ("Pandas", "database"),
                          ("NumPy", "chart"), ("Scikit-learn", "cpu"), ("Joblib", "database"), ("PyMuPDF", "file")]))

    section_title("Your checks this session")
    history = st.session_state.get("prediction_history") or []
    if not history:
        st.caption("No predictions yet in this session. Run a diabetes, heart or combined check and it will appear here as a trend.")
    else:
        history_frame = pd.DataFrame(history)
        st.dataframe(history_frame, hide_index=True)
        st.line_chart(history_frame.set_index("Check")["Probability %"])
        columns = st.columns(2)
        with columns[0]:
            st.download_button("Download history (CSV)", data=history_frame.to_csv(index=False),
                               file_name="healthpredict_history.csv", mime="text/csv", key="download_history")
        with columns[1]:
            if st.button("Clear history", key="clear_history"):
                st.session_state["prediction_history"] = []
                st.rerun()

    disclaimer_box()

PREDICTION_PAGES = {
    "diabetes": {
        "title": "Diabetes Prediction", "icon": "drop",
        "subtitle": "Estimate a diabetes risk pattern from 8 clinical measurements.",
        "note": ("Enter <b>0</b> for any measurement you do not know (glucose, blood pressure, skin thickness, insulin or BMI). "
                 "As in training, a 0 is treated as a <b>missing value</b> and filled by the model's own median imputer."),
        "submit": "Predict diabetes risk",
    },
    "heart": {
        "title": "Heart Disease Prediction", "icon": "heart",
        "subtitle": "Estimate a heart disease risk pattern from 11 clinical indicators.",
        "note": ("The saved pipeline performs its own preprocessing, so the original category values are passed directly. "
                 "As in training, a resting blood pressure or cholesterol of <b>0</b> is treated as a missing value."),
        "submit": "Predict heart disease risk",
    },
}

def page_prediction(disease):
    """One shared prediction page; only the texts and fields differ per disease."""
    page = PREDICTION_PAGES[disease]
    page_header(page["title"], page["subtitle"], page["icon"])
    _, error = load_model(cfg(disease)["model_file"])
    if error:
        st.error(error)
        return

    note_box(page["note"])
    render_sample_controls(disease)
    if disease == "diabetes":
        render_bmi_calculator()

    initial = st.session_state.get(f"{disease}_saved_inputs") or default_values(disease)
    with st.form(f"{disease}_form"):
        selected = render_form_groups(disease, disease, initial)
        submitted = st.form_submit_button(page["submit"], type="primary")

    if submitted:
        st.session_state[f"{disease}_saved_inputs"] = selected
        errors = validate_inputs(disease, selected)
        if errors:
            st.session_state.pop(f"{disease}_result", None)
            show_validation_errors(errors)
        else:
            result, prediction_error = make_prediction(disease, selected)
            if prediction_error:
                st.session_state.pop(f"{disease}_result", None)
                st.error(prediction_error)
            else:
                st.session_state[f"{disease}_result"] = result

    if st.session_state.get(f"{disease}_result"):
        render_result_card(st.session_state[f"{disease}_result"])
    disclaimer_box()

def page_diabetes():
    page_prediction("diabetes")

def page_heart():
    page_prediction("heart")

def page_report():
    page_header("Health Report Analysis", "Upload a PDF report, review the extracted values, then run a prediction.", "file")
    note_box("Reports are read <b>in memory only</b> and are never saved. Extraction works for text-based PDFs. "
             "Only values actually found in the report are filled in - nothing is guessed.")

    section_title("Step 1 - Upload your report")
    if SAMPLE_REPORT_FILE.exists():
        st.download_button("Download sample lab report (fictional demo PDF)",
                           data=SAMPLE_REPORT_FILE.read_bytes(), file_name="sample_lab_report.pdf",
                           mime="application/pdf", key="download_sample_report")
        st.caption("Use the sample PDF to test extraction safely. It contains fictional demo values, not a real patient.")
    uploaded = st.file_uploader("Drag and drop a PDF health report here, or click to browse",
                                type=["pdf"], key="report_file")

    if uploaded is None:
        st.session_state.pop("report_data", None)
        st.session_state.pop("report_result", None)
        steps = [(1, "Upload", "Drop a text-based PDF lab or health report."),
                 (2, "Review", "Check the extracted values and edit or complete them."),
                 (3, "Predict", "Run the saved diabetes or heart disease model.")]
        show_html('<div class="hp-grid" style="margin-top:1.2rem">' + "".join(
            f'<div class="hp-card"><div class="hp-step-num">{n}</div><h3>{title}</h3><p>{text}</p></div>'
            for n, title, text in steps) + "</div>")
        disclaimer_box()
        return

    # Analyse the file only once per upload (kept in session state)
    token = f"{uploaded.name}-{uploaded.size}"
    report = st.session_state.get("report_data")
    if report is None or report.get("token") != token:
        with st.spinner("Reading the PDF..."):
            report = analyse_pdf(uploaded.getvalue(), uploaded.name)
        report["token"] = token
        report["id"] = st.session_state.get("report_counter", 0) + 1
        st.session_state["report_counter"] = report["id"]
        st.session_state["report_data"] = report
        st.session_state.pop("report_result", None)

    if report["error"]:
        st.error(report["error"])
        return
    if report["is_scanned"]:
        st.warning("**No readable text was found in this PDF.** It looks like a scanned or image-only document. "
                   "Reading scanned pages requires **OCR (optical character recognition)**, which is not part of this "
                   "project. Please upload a text-based PDF (for example one downloaded from a lab portal), or enter the "
                   "values manually on the Diabetes or Heart Disease pages.")
        return

    measurements = report["measurements"]
    found_count = sum(1 for item in measurements.values() if item["value"] is not None)
    st.success(f"Read {report['pages']} page(s) and {report['characters']:,} characters from "
               f"{report['file_name']}. Recognised {found_count} measurement(s).")
    if found_count == 0:
        st.warning("No known measurements were recognised. The report may use different wording. "
                   "You can still enter every value manually below.")

    section_title("Step 2 - Extracted measurements")
    render_extraction_table(measurements)
    st.caption("Extraction is based on text matching and can be wrong. Always compare the values with your original report.")
    with st.expander("View the text extracted from the PDF (first 4,000 characters)"):
        st.text(report["text_preview"])

    section_title("Step 3 - Choose a prediction and review the values")
    choice = st.radio("Which prediction do you want to run?", ["Diabetes", "Heart disease"],
                      horizontal=True, key="report_disease")
    disease = "diabetes" if choice == "Diabetes" else "heart"

    # Fill each field ONLY with a value found in the report; otherwise leave it empty
    initial, hints, missing = {}, {}, []
    for name, field in fields_of(disease).items():
        source_key = cfg(disease)["sources"].get(name)
        raw_value = measurements[source_key]["value"] if source_key else None
        initial[name] = prefill_for_field(field, raw_value)
        hints[name] = "enter manually" if initial[name] is None else "from report"
        if initial[name] is None:
            missing.append(field["label"])

    if missing:
        st.warning("These required values could not be extracted reliably and must be entered manually: "
                   + ", ".join(missing) + ".")
    if disease == "diabetes":
        st.info("The diabetes model expects the **diastolic** (lower) blood pressure and a 2-hour glucose/insulin style "
                "measurement, so please double-check those. The diabetes pedigree function is a calculated "
                "family-history score that does not appear in standard reports, so it is always entered manually.")
    elif measurements["fbs"]["value"] is None and measurements["glucose"]["value"] is not None:
        st.info(f"A glucose value of {measurements['glucose']['value']:g} mg/dL was found. 'Fasting blood sugar > 120' "
                "is only meaningful for a fasting measurement, so it was not filled in automatically.")

    with st.form(f"report_form_{disease}"):
        selected = render_form_groups(disease, f"report{report['id']}_{disease}", initial, hints)
        submitted = st.form_submit_button(f"Run {choice.lower()} prediction", type="primary")

    if submitted:
        errors = validate_inputs(disease, selected)
        if errors:
            st.session_state.pop("report_result", None)
            show_validation_errors(errors)
        else:
            result, prediction_error = make_prediction(disease, selected, source="PDF report")
            if prediction_error:
                st.session_state.pop("report_result", None)
                st.error(prediction_error)
            else:
                st.session_state["report_result"] = result

    result = st.session_state.get("report_result")
    if result and result["disease"] == disease:
        render_result_card(result)
    disclaimer_box()

def apply_combined_sample(sample_name):
    for disease in ("diabetes", "heart"):
        sample = dict(SAMPLE_PATIENTS[disease][sample_name])
        for name, value in sample.items():
            st.session_state[f"combined_{disease}_{name}"] = value
        st.session_state[f"combined_{disease}_saved"] = sample
    st.session_state.pop("combined_token", None)

def combined_form(disease, step_title, submit_label):
    """One half of the Combined Risk page. Returns True when its form was submitted validly."""
    section_title(step_title)
    initial = st.session_state.get(f"combined_{disease}_saved") or default_values(disease)
    with st.form(f"combined_{disease}_form"):
        selected = render_form_groups(disease, f"combined_{disease}", initial)
        submitted = st.form_submit_button(submit_label, type="primary")
    if not submitted:
        return False
    errors = validate_inputs(disease, selected)
    if errors:
        show_validation_errors(errors)
        return False
    st.session_state[f"combined_{disease}_saved"] = selected
    return True

def page_combined():
    page_header("Combined Risk", "One cardio-metabolic summary from both models together.", "layers")
    note_box("Diabetes and heart disease share drivers such as BMI, blood pressure, glucose and cholesterol. "
             "This page runs <b>both saved models</b> and summarises them together. The combined score is the "
             "average of the two model probabilities — an educational summary, not a diagnosis.")

    section_title("Quick demo samples")
    columns = st.columns(2)
    with columns[0]:
        st.button("Load both: Higher risk", key="combined_sample_higher",
                  on_click=apply_combined_sample, args=("higher",), type="primary")
    with columns[1]:
        st.button("Load both: Lower risk", key="combined_sample_lower",
                  on_click=apply_combined_sample, args=("lower",))

    if combined_form("diabetes", "Step 1 - Diabetes measurements", "Save diabetes values"):
        st.success("Diabetes values saved. Now complete the heart measurements below.")
    heart_submitted = combined_form("heart", "Step 2 - Heart measurements", "Run combined prediction")

    diabetes_saved = st.session_state.get("combined_diabetes_saved")
    heart_saved = st.session_state.get("combined_heart_saved")
    if diabetes_saved and heart_saved and heart_submitted:
        diabetes_class, diabetes_prob, diabetes_error = predict_probability("diabetes", diabetes_saved)
        heart_class, heart_prob, heart_error = predict_probability("heart", heart_saved)
        if diabetes_error or heart_error:
            st.error(diabetes_error or heart_error)
        else:
            combined_score = (diabetes_prob + heart_prob) / 2
            token = f"{diabetes_prob:.2f}-{heart_prob:.2f}-{diabetes_saved}-{heart_saved}"
            if st.session_state.get("combined_token") != token:
                record_history("diabetes", diabetes_class, diabetes_prob, "Combined risk")
                record_history("heart", heart_class, heart_prob, "Combined risk")
                st.session_state["combined_token"] = token

            section_title("Combined cardio-metabolic summary")
            metrics = [(f"{diabetes_prob:.1f}%", f"Diabetes probability (class {diabetes_class})", "teal"),
                       (f"{heart_prob:.1f}%", f"Heart probability (class {heart_class})", "rose"),
                       (f"{combined_score:.1f}%", f"Combined score — {estimate_band(combined_score)}", "")]
            for column, (value, label, css_class) in zip(st.columns(3), metrics):
                with column:
                    show_html(metric_html(value, label, css_class))

            show_html('<div class="hp-model-card" style="margin-top:1rem">'
                      + bar_html("Diabetes", diabetes_prob)
                      + bar_html("Heart disease", heart_prob, "rose")
                      + bar_html("Combined score (average)", combined_score, "grey")
                      + '<p style="color:#64748B;font-size:.88rem;margin:.8rem 0 0">The combined score averages two separate model '
                        "probabilities for a simple overview. Each model's own class decision is unchanged.</p></div>")

            shared_attention = attention_items("diabetes", diabetes_saved) + attention_items("heart", heart_saved)
            if shared_attention:
                footer = "<p>These measurements affect cardio-metabolic health broadly. Discuss them with a clinician.</p>"
                show_html(attention_html("Shared values that need attention", shared_attention[:7], footer))

            st.download_button("Download combined summary",
                               data=build_combined_summary((diabetes_class, diabetes_prob),
                                                           (heart_class, heart_prob), combined_score),
                               file_name="healthpredict_combined_summary.txt", mime="text/plain",
                               key="download_combined")

    disclaimer_box()

def page_whatif():
    page_header("What-If Simulator", "Change one measurement at a time and watch the model estimate move.", "chart")
    note_box("This simulator changes <b>model inputs only</b>. It shows how sensitive the saved Random Forest "
             "estimate is to each measurement. It is not medical advice, and some inputs such as age cannot "
             "be changed in real life — they are included to explain model behaviour.")

    disease_label = st.radio("Choose a model", ["Diabetes", "Heart disease"], horizontal=True, key="whatif_disease")
    disease = "diabetes" if disease_label == "Diabetes" else "heart"
    base_label = st.selectbox("Starting sample patient", ["Higher risk", "Lower risk"], key="whatif_base_label")
    base = dict(SAMPLE_PATIENTS[disease]["higher" if base_label == "Higher risk" else "lower"])

    if st.button("Reset sliders to sample", key=f"whatif_reset_{disease}"):
        for name in cfg(disease)["whatif"]:
            st.session_state[f"whatif_{disease}_{name}"] = base[name]

    selected = dict(base)
    section_title("Move the sliders")
    columns = st.columns(2)
    for index, name in enumerate(cfg(disease)["whatif"]):
        field = fields_of(disease)[name]
        with columns[index % 2]:
            if field["kind"] == "int":
                selected[name] = st.slider(field["label"], min_value=int(field["min"]), max_value=int(field["max"]),
                                           value=int(base[name]), step=1, key=f"whatif_{disease}_{name}")
            else:
                selected[name] = st.slider(field["label"], min_value=float(field["min"]), max_value=float(field["max"]),
                                           value=float(base[name]), step=float(field.get("step", 0.1)),
                                           key=f"whatif_{disease}_{name}")

    base_class, base_prob, base_error = predict_probability(disease, base)
    current_class, current_prob, current_error = predict_probability(disease, selected)
    if base_error or current_error:
        st.error(base_error or current_error)
        disclaimer_box()
        return

    change = current_prob - base_prob
    direction = "higher" if change > 0.05 else ("lower" if change < -0.05 else "unchanged")
    section_title("Live result")
    metrics = [(f"{base_prob:.1f}%", "Starting sample probability", ""),
               (f"{current_prob:.1f}%", f"Current probability (class {current_class})",
                "rose" if current_class == 1 else "teal"),
               (f"{change:+.1f} pts", f"Change vs sample ({direction})", "")]
    for column, (value, label, css_class) in zip(st.columns(3), metrics):
        with column:
            show_html(metric_html(value, label, css_class))

    show_html('<div class="hp-model-card" style="margin-top:1rem">'
              + bar_html("Starting sample", base_prob, "grey")
              + bar_html("After your changes", current_prob, "rose" if current_class == 1 else "")
              + '<p style="color:#64748B;font-size:.88rem;margin:.8rem 0 0">Try lowering glucose or BMI for diabetes, or cholesterol '
                "and blood pressure for heart disease, and observe how the Random Forest estimate responds.</p></div>")

    attention = attention_items(disease, selected)
    if attention:
        show_html(attention_html("Values that need attention now", attention))

    disclaimer_box()

def render_feature_importance(disease):
    pairs = get_feature_importance(disease)
    if not pairs:
        st.caption("Feature importance is unavailable because the model could not be loaded.")
        return
    top_pairs = pairs[:10]
    max_value = max(value for _, value in top_pairs) or 1
    bars = "".join(
        f'<div class="hp-bar-row"><div class="hp-bar-label"><span>{html_lib.escape(name)}</span>'
        f'<b>{value:.1f}%</b></div><div class="{_cls('hp-bar', 'rose' if disease == 'heart' else '')}">'
        f'<span style="--w:{value / max_value * 100:.1f}%"></span></div></div>'
        for name, value in top_pairs)
    show_html(f'<div class="hp-model-card">{bars}'
              '<p style="color:#64748B;font-size:.88rem;margin:.8rem 0 0">Random Forest feature importance: how much each '
              "input contributed to the forest's decisions during training. Higher means the model relied on it more; "
              "it does not prove medical causation.</p></div>")

def page_evaluation():
    page_header("Evaluation", "ROC curves, threshold trade-offs and feature importance from the saved models.", "cpu")
    note_box("These results are recomputed from the <b>saved models</b> on the same stratified 80/20 test split "
             "(random_state 42) used in the notebooks, so accuracy and confusion matrices match the reported "
             "results exactly. <b>ROC-AUC</b> summarises ranking quality across all thresholds: 0.5 is guessing, "
             "1.0 is perfect separation.")

    for disease in ("diabetes", "heart"):
        evaluation = compute_evaluation(disease)
        label = cfg(disease)["name"]
        section_title(f"{label} — evaluation evidence")
        if evaluation is None:
            st.warning("Evaluation data is unavailable. Make sure the datasets folder and model files are present.")
            continue

        metrics = [(f"{evaluation['accuracy']:.2f}%", "Test accuracy", "teal"),
                   (f"{evaluation['roc_auc']:.3f}", "ROC-AUC", "rose"),
                   (f"{evaluation['test_size']}", "Unseen test records", "")]
        for column, (value, label, css_class) in zip(st.columns(3), metrics):
            with column:
                show_html(metric_html(value, label, css_class))

        columns = st.columns(2)
        with columns[0]:
            st.markdown("**ROC curve** (higher and more top-left is better)")
            st.line_chart(evaluation["roc_points"].set_index("False positive rate")["True positive rate"])
        with columns[1]:
            st.markdown("**Feature importance** (top inputs the forest relied on)")
            render_feature_importance(disease)

        st.markdown("**Threshold trade-off** — lowering the threshold catches more true positives but creates more false alarms.")
        threshold = st.slider(f"{label} decision threshold", min_value=0.30, max_value=0.70, value=0.50,
                              step=0.05, key=f"eval_threshold_{disease}")
        from sklearn.metrics import confusion_matrix
        y_test = np.array(evaluation["y_test"])
        flagged = (np.array(evaluation["probabilities"]) >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, flagged).ravel()

        def percent(part, whole):
            return part / whole * 100 if whole else 0

        values = [(f"{percent(tp, tp + fn):.1f}%", "Sensitivity (recall)"),
                  (f"{percent(tn, tn + fp):.1f}%", "Specificity"),
                  (f"{percent(tp, tp + fp):.1f}%", "Precision"),
                  (f"{fn} missed / {fp} alarms", "Errors at this threshold")]
        for column, (value, caption) in zip(st.columns(4), values):
            with column:
                show_html(metric_html(value, caption))
        st.dataframe(evaluation["thresholds"], hide_index=True)

    section_title("Decision Tree vs Random Forest")
    render_model_comparison()
    section_title("Confusion matrices at the default 0.50 threshold")
    render_confusion_matrices()
    disclaimer_box()

def render_model_comparison():
    rows = ""
    for disease in ("diabetes", "heart"):
        data = MODEL_COMPARISON[disease]
        for model_name, key, selected in [("Decision Tree", "decision_tree", ""),
                                          ("Random Forest", "random_forest", "Selected")]:
            m = data[key]
            rows += (f"<tr><td>{data['label']}</td><td>{model_name}</td>"
                     f"<td>{format_percent(m['accuracy'])}</td><td>{format_percent(m['precision'])}</td>"
                     f"<td>{format_percent(m['recall'])}</td><td>{format_percent(m['f1'])}</td>"
                     f"<td>{selected}</td></tr>")
    show_html(f'<div class="hp-model-card"><table class="hp-table">'
              f'<thead><tr><th>Disease</th><th>Model</th><th>Accuracy</th><th>Precision</th>'
              f'<th>Recall</th><th>F1-score</th><th>Decision</th></tr></thead><tbody>{rows}</tbody></table>'
              f'<p style="color:#64748B;font-size:.88rem;margin:.8rem 0 0">Precision, recall and F1-score are for class 1. '
              f'Random Forest was selected for the app because it performed better on unseen test data for both diseases.</p></div>')

def render_confusion_matrices():
    for column, disease in zip(st.columns(2), ("diabetes", "heart")):
        data = MODEL_COMPARISON[disease]
        (tn, fp), (fn, tp) = data["confusion_matrix"]
        with column:
            show_html(f"""
                <div class="hp-model-card">
                    <div class="hp-model-head"><h3>{data['label']} Random Forest</h3>
                    <span class="hp-tag">Test set: {data['test_size']}</span></div>
                    <table class="hp-cm">
                        <tr><th></th><th>Predicted 0</th><th>Predicted 1</th></tr>
                        <tr><th>Actual 0</th><td class="good">{tn}<span>True Negative</span></td><td class="bad">{fp}<span>False Positive</span></td></tr>
                        <tr><th>Actual 1</th><td class="bad">{fn}<span>False Negative</span></td><td class="good">{tp}<span>True Positive</span></td></tr>
                    </table>
                    <p style="color:#64748B;font-size:.88rem;margin:.8rem 0 0">
                    Reading: {tn} true negatives, {fp} false positives, {fn} false negatives and {tp} true positives.</p>
                </div>
            """)

def metric_chart_html():
    """Grouped bar chart comparing both models, built with plain HTML/CSS."""
    groups = ""
    for label, key in [("Accuracy", "accuracy"), ("Precision", "precision"),
                       ("Recall", "recall"), ("F1-score", "f1")]:
        diabetes_value, heart_value = MODEL_RESULTS["diabetes"][key], MODEL_RESULTS["heart"][key]
        groups += (f'<div class="hp-chart-group"><div class="hp-chart-bars">'
                   f'<div class="hp-col" style="--h:{diabetes_value}%"><span>{format_percent(diabetes_value)}</span></div>'
                   f'<div class="hp-col heart" style="--h:{heart_value}%"><span>{format_percent(heart_value)}</span></div>'
                   f'</div><div class="hp-chart-label">{label}</div></div>')
    return (f'<div class="hp-model-card"><div class="hp-chart">{groups}</div>'
            f'<div class="hp-legend"><span><i style="background:#0F9D9A"></i>Diabetes Random Forest</span>'
            f'<span><i style="background:#E11D48"></i>Heart Disease Random Forest</span></div></div>')

def text_card(title, tag, text, tag_class=""):
    tag_html = f'<span class="{_cls('hp-tag', tag_class)}">{tag}</span>' if tag else ""
    return (f'<div class="hp-model-card"><div class="hp-model-head"><h3>{title}</h3>{tag_html}</div>'
            f'<p style="color:#3E5368;line-height:1.7;margin:0">{text}</p></div>')

def page_about():
    page_header("About Project", "Objectives, data, algorithms and evaluation results.", "info")

    section_title("Introduction")
    show_html('<div class="hp-model-card"><p style="margin:0;color:#3E5368;line-height:1.7"> '
              "HealthPredict AI is a university AI semester project that wraps two trained machine learning models in a "
              "professional, easy-to-use web application. Users can enter clinical measurements manually or upload a PDF "
              "health report; the app extracts the available values, lets the user review and edit them, and then asks the "
              "saved models for an educational risk estimate.</p></div>")

    section_title("Objectives")
    show_html(grid_html([
        card_html("drop", "teal", "Predict diabetes", "Use 8 clinical features to classify a diabetes outcome."),
        card_html("heart", "rose", "Predict heart disease", "Use 11 clinical features to classify heart disease presence."),
        card_html("file", "cyan", "Read health reports", "Extract measurements from text-based PDF reports for review."),
        card_html("shield", "navy", "Stay responsible", "Present results clearly as educational estimates, never diagnoses."),
    ]))

    section_title("Datasets")
    show_html(grid_html([
        text_card("Diabetes dataset", "768 records",
                  "Eight numeric features (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, "
                  "DiabetesPedigreeFunction, Age) and a binary Outcome. A 0 in Glucose, BloodPressure, SkinThickness, "
                  "Insulin and BMI means \"not measured\" and is converted to a missing value."),
        text_card("Heart disease dataset", "920 records",
                  "UCI heart disease data. Eleven features are used: age, trestbps, chol, thalch, oldpeak (numerical) and "
                  "sex, cp, fbs, restecg, exang, slope (categorical). The columns ca and thal were dropped because of many "
                  "missing values. The target is 1 when num is greater than 0.", "rose"),
    ], "grid-template-columns:repeat(auto-fit,minmax(300px,1fr))"))

    section_title("Algorithms and preprocessing")
    show_html(grid_html([
        text_card("Diabetes pipeline", "",
                  "Median imputer followed by a Random Forest classifier (100 trees, random_state 42). "
                  "80/20 stratified train-test split."),
        text_card("Heart disease pipeline", "",
                  "ColumnTransformer: median imputation for numerical features; most-frequent imputation and one-hot "
                  "encoding for categorical features; then a Random Forest classifier (100 trees, random_state 42). "
                  "80/20 stratified train-test split."),
    ], "grid-template-columns:repeat(auto-fit,minmax(300px,1fr))")
              + '<p style="color:#64748B;font-size:.88rem;margin-top:.8rem">A Decision Tree was trained as a baseline in the '
                "notebooks; Random Forest was selected for the application.</p>")

    section_title("Model evaluation results")
    show_html('<p style="color:#64748B;margin:-.4rem 0 1rem;font-size:.9rem">Actual test-set results. Accuracy is overall; precision, recall and F1-score are for class 1.</p>')
    for column, (disease, css_class) in zip(st.columns(2), [("diabetes", "teal"), ("heart", "rose")]):
        data = MODEL_RESULTS[disease]
        cards = "".join(metric_html(format_percent(data[key]), label, css_class)
                        for label, key in [("Accuracy", "accuracy"), ("Precision (class 1)", "precision"),
                                           ("Recall (class 1)", "recall"), ("F1-score (class 1)", "f1")])
        with column:
            show_html(f'<div style="font-weight:700;color:#0B2545;margin-bottom:.6rem">{data["name"]}</div>'
                      f'<div class="hp-grid" style="grid-template-columns:repeat(2,1fr)">{cards}</div>')

    show_html('<div class="hp-section-title">Model comparison chart</div>')
    show_html(metric_chart_html())

    section_title("Decision Tree vs Random Forest")
    render_model_comparison()

    section_title("Confusion matrices (selected Random Forest models)")
    render_confusion_matrices()

    section_title("Viva enhancements in this version")
    show_html(grid_html([
        card_html("check", "teal", "Sample patients", "Fictional higher-risk and lower-risk demo patients for fast, repeatable testing."),
        card_html("chart", "cyan", "Model comparison", "Decision Tree vs Random Forest results and confusion matrices are shown openly."),
        card_html("activity", "navy", "BMI calculator", "Height and weight are converted to BMI automatically for the diabetes form."),
        card_html("shield", "amber", "Responsible guidance", "Attention values, training-range warnings and a downloadable summary support the result."),
    ]))

    section_title("Technologies")
    show_html(chips_html([(name, "check") for name in
                          ["Python", "Streamlit", "Custom CSS", "Pandas", "NumPy", "Scikit-learn", "Joblib", "PyMuPDF"]]))

    disclaimer_box()
    show_html('<div class="hp-footer">HealthPredict AI · University AI semester project</div>')

# ---------------------------------------------------------------------
# 9. MAIN
# ---------------------------------------------------------------------

PAGE_FUNCTIONS = {
    "Dashboard": page_dashboard,
    "Diabetes Prediction": page_diabetes,
    "Heart Disease Prediction": page_heart,
    "Combined Risk": page_combined,
    "What-If Simulator": page_whatif,
    "Health Report Analysis": page_report,
    "Evaluation": page_evaluation,
    "About Project": page_about,
}

def main():
    st.set_page_config(page_title="HealthPredict AI", page_icon="🩺", layout="wide",
                       initial_sidebar_state="expanded")
    load_css()
    st.session_state.setdefault("page", "Dashboard")
    render_sidebar()
    PAGE_FUNCTIONS.get(st.session_state["page"], page_about)()

if __name__ == "__main__":
    main()
