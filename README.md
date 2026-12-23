# HealthPredict AI

**Diabetes and Heart Disease Risk Prediction — University Semester Project**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68%2B-FF4B4B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E)
![Model](https://img.shields.io/badge/Model-Random%20Forest-green)
![Status](https://img.shields.io/badge/Status-Educational%20Project-lightgrey)

HealthPredict AI is a machine learning web application that estimates the risk pattern for **diabetes** and **heart disease** from clinical measurements. It was built as a university semester project to apply the machine learning concepts taught in class — Decision Tree and Random Forest — in a complete, usable product: data cleaning, model training, evaluation, and an interactive Streamlit interface.

> **Important:** This is an educational project. Its results are statistical estimates from machine learning models, **not a medical diagnosis**. Please consult a qualified healthcare professional about any health concern.

---

## Features

| Page | What it does |
|---|---|
| **Dashboard** | Project overview, model performance summary, and prediction history with trend chart and CSV download |
| **Diabetes Prediction** | Risk estimate from 8 clinical measurements, with sample patients, BMI calculator, attention values, and downloadable result summary (TXT/PDF) |
| **Heart Disease Prediction** | Risk estimate from 11 clinical indicators, with the same guidance and download tools |
| **Combined Risk** | Runs both models together and shows a combined cardio-metabolic score |
| **What-If Simulator** | Move sliders for glucose, BMI, blood pressure, cholesterol, and more, and watch the estimate change live |
| **Health Report Analysis** | Upload a text-based PDF lab report; values are extracted automatically, shown for review and editing, then used for prediction |
| **Evaluation** | ROC curves, interactive decision-threshold trade-off, feature importance, and confusion matrices |
| **About Project** | Datasets, preprocessing, and Decision Tree vs Random Forest comparison |

Additional details:

- English / Urdu toggle for key guidance text
- Training-range warnings when an input falls outside the data the model learned from
- Plain-language "Values That Need Attention" after every prediction
- Sample lab report included in `samples/` for testing PDF extraction

## How It Works

1. The user enters clinical measurements manually, loads a sample patient, or uploads a PDF health report.
2. For PDF reports, text is extracted with PyMuPDF and measurements are detected with pattern matching and plausibility checks. The user reviews and can edit every value before prediction.
3. Inputs pass through the same preprocessing pipeline used in training (missing-value imputation and, for heart disease, one-hot encoding).
4. A trained **Random Forest** model (100 trees) outputs a predicted class and probability.
5. The result is presented with a risk band, attention values, warnings, and a downloadable summary.

The app loads pre-trained models from `models/` — it does not retrain on startup.

## Datasets

| Dataset | Records | Features | Target |
|---|---:|---:|---|
| Diabetes (Pima Indians Diabetes) | 768 | 8 numerical | `Outcome` — 0 = no diabetes, 1 = diabetes |
| Heart Disease (UCI, combined Cleveland / Hungary / Switzerland / VA Long Beach) | 920 | 11 (5 numerical, 6 categorical) | Binary — 1 when the original `num` value is greater than 0 |

## Preprocessing

- **Diabetes:** A value of 0 in Glucose, BloodPressure, SkinThickness, Insulin, or BMI is medically impossible, so it is treated as missing and filled with the **median** inside the pipeline.
- **Heart disease:** Columns `ca` (66.4% missing) and `thal` (52.8% missing) were dropped. Numerical features use median imputation; categorical features use most-frequent imputation followed by **one-hot encoding**. A `ColumnTransformer` sends each column to its correct method.
- All preprocessing is inside a scikit-learn **Pipeline**, so training and the app apply exactly the same steps, and imputation values are learned from training data only.
- Both datasets use an **80/20 stratified train–test split** (`random_state=42`).

## Models and Results

Two models taught in class were trained and compared in the notebooks: **Decision Tree** and **Random Forest**. Random Forest performed better on unseen test data and was selected for the app.

| Disease | Decision Tree Accuracy | Random Forest Accuracy | RF Precision | RF Recall | RF F1 | RF ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Diabetes | 68.18% | **76.62%** | 70% | 59% | 64% | 0.821 |
| Heart disease | 76.09% | **79.89%** | 78% | 88% | 83% | 0.897 |

Confusion matrices (Random Forest, test set):

- **Diabetes:** `[[86, 14], [22, 32]]` — 154 test records
- **Heart disease:** `[[57, 25], [12, 90]]` — 184 test records

The Evaluation page recomputes these results live from the saved models on the same test split, so the numbers in the app reproduce the notebook results exactly.

## Tech Stack

- **Python 3.11+**
- **Streamlit** — web interface
- **scikit-learn** — Decision Tree, Random Forest, preprocessing pipelines
- **pandas / NumPy** — data handling
- **PyMuPDF** — PDF text extraction and report generation
- **Joblib** — saving and loading trained models

## Project Structure

```text
HealthPredict-AI/
├── app.py                  # Streamlit application
├── style.css               # Custom UI styling
├── requirements.txt        # Python dependencies
├── README.md
├── APP_CODE_GUIDE.md       # Guide to the app.py code sections
├── RUN_ME_WINDOWS.txt      # Quick run instructions for Windows
├── .streamlit/
│   └── config.toml         # Streamlit theme configuration
├── datasets/
│   ├── diabetes.csv
│   └── heart_disease_uci.csv
├── models/
│   ├── diabetes_random_forest.pkl
│   └── heart_disease_random_forest.pkl
├── notebooks/
│   ├── 01_diabetes_analysis.ipynb
│   └── 02_heart_disease_analysis.ipynb
└── samples/
    └── sample_lab_report.pdf
```

## Getting Started

### Windows

```powershell
git clone https://github.com/YOUR-USERNAME/HealthPredict-AI.git
cd HealthPredict-AI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/YOUR-USERNAME/HealthPredict-AI.git
cd HealthPredict-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local address Streamlit shows in your browser (usually `http://localhost:8501`).

**Quick test:** open Diabetes Prediction, click the **Higher risk** sample patient, and predict — the model returns about **91%**. The **Lower risk** sample returns about **2%**. For heart disease, the samples return about **84%** and **3%**.

## Limitations

- Diabetes recall is **59%** — the model missed 22 of 54 positive test cases. This is the project's main limitation, and it is reported honestly in the app. For health screening, missing a sick patient (false negative) is more serious than a false alarm.
- The datasets are small and historical; results may not generalise to other populations.
- PDF extraction works on text-based reports only. Scanned reports would need OCR, which is planned as future work.
- Probabilities are model estimates, not clinically validated risks.

## Future Work

- Improve diabetes recall with threshold tuning, class weighting, and cross-validation
- Add OCR support for scanned lab reports
- Add per-prediction explanations (for example, SHAP values)
- Collect a larger, more recent dataset and validate on an external population
- Deploy the app online for public demo access

## Author

**Aqeel Abbas** — BSE, 4th Semester

University semester project for the Artificial Intelligence course.

## License

This project was created for educational purposes. The datasets belong to their original owners (Pima Indians Diabetes dataset; UCI Heart Disease dataset).
