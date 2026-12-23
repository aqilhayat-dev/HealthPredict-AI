# HealthPredict AI

Streamlit app for diabetes and heart disease risk estimation using the saved Random Forest pipelines in `models/`.

**Important:** HealthPredict AI is an educational university project. Its results are statistical estimates from machine learning models, **not a medical diagnosis**. Please consult a qualified healthcare professional about any health concern.

## What the app does

1. **Dashboard** — project overview and model performance summary.
2. **Diabetes Prediction** — estimate a diabetes risk pattern from 8 clinical measurements.
3. **Heart Disease Prediction** — estimate a heart disease risk pattern from 11 clinical indicators.
4. **Health Report Analysis** — upload a text-based PDF report, review extracted values, then predict.
5. **About Project** — datasets, preprocessing, Decision Tree vs Random Forest comparison, confusion matrices and evaluation results.

## Viva enhancements in this version

- **Sample Patient buttons** (Higher risk / Lower risk / Reset) for fast, repeatable demo testing.
- **BMI Calculator** using height and weight: `BMI = weight (kg) / (height (m))²`.
- **Model Comparison table** showing Decision Tree vs Random Forest test results.
- **Confusion matrices** for the selected Random Forest models.
- **Values That Need Attention** after each prediction, based on entered measurements and usual ranges.
- **Training-Range Warnings** when age or missing measurements make an estimate less reliable.
- **Downloadable Result Summary** (`.txt`) with entered values, probability, attention points and disclaimer.
- **Sample lab report PDF** in `samples/sample_lab_report.pdf` (fictional demo values) for testing PDF extraction.

The trained model files and reported test results are unchanged in this enhanced version.

## Competition enhancements (v2)

- **Combined Risk page:** both models together with a combined cardio-metabolic score and shared attention values.
- **What-If Simulator:** move glucose/BMI/BP/cholesterol sliders and watch the Random Forest estimate change live.
- **Evaluation page:** ROC curves (Diabetes ROC-AUC 0.821, Heart ROC-AUC 0.897), an interactive threshold trade-off (sensitivity vs false alarms), and Random Forest feature importance.
- **Prediction history & trends:** every check this session is listed, charted and downloadable as CSV.
- **PDF result reports:** download a one-page PDF summary in addition to the text summary.
- **English / Urdu toggle** for key guidance text (hero, disclaimer, result headings).
- **Redesigned competition UI:** gradient mesh background, glass cards, animated hero ECG, gradient metrics and buttons, themed Streamlit config.

Evaluation metrics are recomputed from the saved models on the same stratified 80/20 test split used in the notebooks, so accuracy and confusion matrices reproduce the reported results exactly.

## Models and results

Two models taught in class were trained and compared in the notebooks: **Decision Tree** and **Random Forest** (100 trees, `random_state=42`). Random Forest performed better on unseen test data and was selected for the app.

| Disease | Decision Tree Accuracy | Random Forest Accuracy | RF Precision | RF Recall | RF F1 |
|---|---:|---:|---:|---:|---:|
| Diabetes | 68.18% | 76.62% | 70% | 59% | 64% |
| Heart disease | 76.09% | 79.89% | 78% | 88% | 83% |

Confusion matrices (Random Forest, test set):

- Diabetes: `[[86, 14], [22, 32]]` — 86 TN, 14 FP, 22 FN, 32 TP (154 test records)
- Heart disease: `[[57, 25], [12, 90]]` — 57 TN, 25 FP, 12 FN, 90 TP (184 test records)

## Datasets and preprocessing

- **Diabetes:** 768 records, 8 features. A 0 in Glucose, BloodPressure, SkinThickness, Insulin and BMI means "not measured", so it is converted to missing and filled with the median inside the pipeline.
- **Heart disease:** 920 UCI records, 11 model features. Target is 1 when `num > 0`. Columns `ca` and `thal` were dropped because of many missing values. Numerical features use median imputation; categorical features use most-frequent imputation and one-hot encoding.
- Both models use an 80/20 stratified train-test split.

## Setup

Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.11+. Do not retrain: the app loads `models/*.pkl` as they are.

## Viva demo guide (2 minutes)

1. Open the **Dashboard** and introduce the project: two diseases, two compared models, Random Forest selected, PDF report support.
2. Open **Diabetes Prediction**, click **Load sample: Higher risk**, then **Predict diabetes risk**. Explain the probability, attention values and disclaimer.
3. Click **Load sample: Lower risk** and predict again to show the contrast.
4. Open **Heart Disease Prediction** and repeat with one sample patient.
5. Open **Health Report Analysis**, download/upload `samples/sample_lab_report.pdf`, show extracted values, complete any missing field, then predict.
6. Open **About Project** and explain the Decision Tree vs Random Forest table and one confusion matrix.
7. Close with limitations: small/older datasets, diabetes recall is low, text-PDF extraction only (OCR is future work), and no clinical validation.

## Limitations and future work

- Diabetes recall (59%) means some positive cases are missed; improving recall is the first future improvement.
- Datasets are small and may not represent every population.
- Some model inputs are not available in routine reports.
- PDF extraction works for text-based PDFs; scanned reports need OCR.
- Future work: larger/local data, recall-focused threshold tuning, explainability, OCR, Urdu support, live deployment and clinical validation with healthcare professionals.
