# Cardiovascular Disease Risk Analysis

An educational and research-oriented machine learning full-stack application for analyzing cardiovascular disease risk using the **Framingham Heart Study** dataset.

Built with Python, Flask, Pandas, Scikit-Learn, and Chart.js, this application allows users to upload custom datasets, inspect missing value summaries, train a Logistic Regression risk model dynamically, analyze medical feature distributions, evaluate performance metrics (Accuracy, Balanced Accuracy, Precision, Recall, F1 Score, ROC-AUC, and Brier Score), visualize confusion matrices and ROC curves, inspect model coefficient rankings, and assess individual 10-year CHD (Coronary Heart Disease) risk.

---

## Key Features

1. **Dataset Ingestion & Validation**:
   - Accepts `.csv` datasets up to 200 MB.
   - Validates mandatory 16 Framingham columns (`male`, `age`, `education`, `currentSmoker`, `cigsPerDay`, `BPMeds`, `prevalentStroke`, `prevalentHyp`, `diabetes`, `totChol`, `sysBP`, `diaBP`, `BMI`, `heartRate`, `glucose`, `TenYearCHD`).
   - Displays clear validation error messages for missing columns.

2. **Data Preprocessing & Data Leakage Prevention**:
   - Automatically handles missing values: median imputation for numerical features and mode imputation for categorical features.
   - Imputations and feature scaling (`StandardScaler`) are fit **only** on the training split (75%) to prevent data leakage.

3. **Machine Learning Model Training**:
   - Trains an unweighted `LogisticRegression` model on standardized inputs so predicted probabilities reflect the dataset's observed event prevalence instead of class-weight-adjusted scores.
   - Automatically serializes trained model state to `models/logistic_regression.pkl`.

4. **Dynamic Performance Evaluation**:
   - Calculates **Accuracy**, **Balanced Accuracy**, **Precision**, **Recall**, **F1 Score**, **ROC-AUC**, and **Brier Score** on a held-out stratified test split. Brier Score measures probability error (lower is better); the dashboard also compares mean predicted risk with the observed test event rate.
   - Visual **Confusion Matrix** (True Negative, False Positive, False Negative, True Positive) with clear explanations.
   - Interactive **ROC Curve** plotting False Positive Rate vs. True Positive Rate.

5. **Exploratory Data Analysis (EDA)**:
   - Interactive distribution charts for 10 key clinical and demographic attributes.
   - Feature Correlation Heatmap matrix.

6. **Feature Importance Ranking**:
   - Horizontal bar chart ranking absolute standardized logistic-regression coefficients.

7. **Patient Risk Prediction**:
   - Patient assessment form with 15 clinical inputs and strict validation bounds.
   - Requires all clinical inputs and validates their ranges before using `model.predict_proba()` to estimate positive class probability percentage.
   - Prominent Risk Level Classification badge (Low / Moderate / High Risk).
   - Clear medical disclaimers on educational/research scope.

---

## Technology Stack

- **Frontend**: HTML5, CSS3 (Navy & Teal healthcare dashboard theme), JavaScript (Vanilla ES6), Chart.js
- **Backend**: Python 3, Flask REST API
- **Machine Learning**: Pandas, NumPy, Scikit-learn, Joblib
- **Data Visualizations**: Chart.js, Matplotlib, Seaborn

---

## Dataset Schema

The dataset schema includes 16 clinical, demographic, and behavioral parameters. Model performance and predicted probabilities depend on the supplied data and are not clinically validated estimates:

| Column | Description | Type / Values |
| :--- | :--- | :--- |
| `male` | Gender of patient | 0 = Female, 1 = Male |
| `age` | Age in years | Integer (20 - 100) |
| `education` | Education level | 1 = Some HS, 2 = HS/GED, 3 = Some College, 4 = College Degree |
| `currentSmoker` | Whether patient currently smokes | 0 = No, 1 = Yes |
| `cigsPerDay` | Average cigarettes smoked per day | Integer (0 - 100) |
| `BPMeds` | On Blood Pressure Medication | 0 = No, 1 = Yes |
| `prevalentStroke` | History of stroke | 0 = No, 1 = Yes |
| `prevalentHyp` | History of hypertension | 0 = No, 1 = Yes |
| `diabetes` | History of diabetes | 0 = No, 1 = Yes |
| `totChol` | Total cholesterol level (mg/dL) | Continuous |
| `sysBP` | Systolic blood pressure (mmHg) | Continuous |
| `diaBP` | Diastolic blood pressure (mmHg) | Continuous |
| `BMI` | Body Mass Index (kg/m²) | Continuous |
| `heartRate` | Heart rate (bpm) | Continuous |
| `glucose` | Blood glucose level (mg/dL) | Continuous |
| **`TenYearCHD`** | **Target Variable: 10-year risk of CHD** | **0 = No event, 1 = Recorded 10-year CHD event** |

---

## Project Structure

```
cardiovascular-risk-analysis/
│
├── app.py                      # Flask backend API & dataset processing pipeline
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── data/
│   └── framingham.csv          # Pre-loaded Framingham Heart Study dataset
│
├── models/
│   └── logistic_regression.pkl # Trained ML model & scaler artifacts
│
├── templates/
│   └── index.html              # Main responsive single-page application dashboard
│
├── static/
│   ├── css/
│   │   └── style.css           # Modern healthcare dashboard styles
│   └── js/
│       └── app.js              # Tab navigation, API calls, Chart.js visualizations
│
└── notebooks/
    └── model_training.ipynb    # Jupyter notebook for model training & evaluation
```

---

## Setup & Installation

### 1. Create a Virtual Environment

Open terminal / command prompt in the project root directory:

```bash
python -m venv venv
```

Activate virtual environment:

**Windows (PowerShell / Command Prompt):**
```powershell
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Flask web server:

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## How Prediction Works

1. Navigate to the **Risk Prediction** tab.
2. Fill in the patient's clinical parameters (e.g., Age, Blood Pressure, Cholesterol, Glucose, Smoking Status).
3. Click **Analyze Risk**.
4. The system sends all 15 validated inputs to the Flask backend, applies training imputers and scalers, and computes `model.predict_proba()`.
5. The result card displays the exact probability percentage, risk tier, and educational disclaimers.

---

## Medical Disclaimer

> [!CAUTION]
> **Disclaimer**: This application is intended for **educational and research purposes only**. The predictions generated by this system are based on a machine learning statistical model and should **not** be considered medical advice, clinical diagnosis, or treatment decisions. Consult a qualified healthcare professional for medical evaluation and decisions.
