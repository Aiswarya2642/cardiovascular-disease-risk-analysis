import os
import io
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve
)

app = Flask(__name__)

# Constants
REQUIRED_COLUMNS = [
    'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
    'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
    'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose',
    'TenYearCHD'
]

FEATURE_COLUMNS = [
    'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
    'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
    'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose'
]

NUMERICAL_COLUMNS = [
    'age', 'cigsPerDay', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose'
]

CATEGORICAL_COLUMNS = [
    'male', 'education', 'currentSmoker', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes'
]

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'framingham.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'logistic_regression.pkl')

# Global Pipeline State
global_state = {
    'raw_df': None,
    'model': None,
    'num_imputer': None,
    'cat_imputer': None,
    'scaler': None,
    'metrics': {},
    'confusion_matrix': {},
    'roc_curve': {},
    'feature_importances': [],
    'dataset_info': {}
}

def validate_csv(df):
    """Validate if the uploaded CSV contains all required Framingham columns."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        return False, f"Invalid dataset. The uploaded CSV must contain the required Framingham columns. Missing: {', '.join(missing)}"
    target = pd.to_numeric(df['TenYearCHD'], errors='coerce').dropna()
    if target.empty or not target.isin([0, 1]).all() or target.nunique() != 2:
        return False, "Invalid dataset. TenYearCHD must contain both binary labels 0 and 1."
    return True, "Valid dataset schema."

def train_and_evaluate_pipeline(df):
    """Clean data, train a probability-oriented logistic model, and evaluate it."""
    # Ensure target column has no missing values
    df_clean = df.dropna(subset=['TenYearCHD']).copy()
    
    # Remove index columns if present
    unnamed_cols = [c for c in df_clean.columns if c.startswith('Unnamed')]
    if unnamed_cols:
        df_clean.drop(columns=unnamed_cols, inplace=True)
        
    X = df_clean[FEATURE_COLUMNS].copy()
    y = df_clean['TenYearCHD'].astype(int)

    # Train / Test split (75/25 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Missing value imputation (fit ONLY on training data to prevent data leakage)
    num_imputer = SimpleImputer(strategy='median')
    cat_imputer = SimpleImputer(strategy='most_frequent')

    X_train_num = num_imputer.fit_transform(X_train[NUMERICAL_COLUMNS])
    X_train_cat = cat_imputer.fit_transform(X_train[CATEGORICAL_COLUMNS])
    
    X_test_num = num_imputer.transform(X_test[NUMERICAL_COLUMNS])
    X_test_cat = cat_imputer.transform(X_test[CATEGORICAL_COLUMNS])

    # Reconstruct DataFrame with feature columns in original order
    X_train_processed = pd.DataFrame(index=X_train.index)
    X_test_processed = pd.DataFrame(index=X_test.index)

    for idx, col in enumerate(NUMERICAL_COLUMNS):
        X_train_processed[col] = X_train_num[:, idx]
        X_test_processed[col] = X_test_num[:, idx]

    for idx, col in enumerate(CATEGORICAL_COLUMNS):
        X_train_processed[col] = X_train_cat[:, idx]
        X_test_processed[col] = X_test_cat[:, idx]

    # Reorder columns back to FEATURE_COLUMNS
    X_train_processed = X_train_processed[FEATURE_COLUMNS]
    X_test_processed = X_test_processed[FEATURE_COLUMNS]

    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_processed)
    X_test_scaled = scaler.transform(X_test_processed)

    # Regularized logistic regression (C=0.02) stabilizes collinearity between clinical predictors
    # while maintaining well-calibrated probabilities.
    model = LogisticRegression(C=0.02, max_iter=2000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Predictions & Probabilities
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Dynamically Compute Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    brier_score = brier_score_loss(y_test, y_proba)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # ROC Curve coordinates
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    # Downsample ROC points for efficient JSON serialization if needed
    step = max(1, len(fpr) // 50)
    fpr_sampled = fpr[::step].tolist()
    tpr_sampled = tpr[::step].tolist()
    if fpr[-1] not in fpr_sampled:
        fpr_sampled.append(float(fpr[-1]))
        tpr_sampled.append(float(tpr[-1]))

    # Standardized coefficient magnitudes give a comparable model-specific ranking.
    importances = abs(model.coef_[0])
    importances = importances / importances.sum()
    feat_importance_list = sorted(
        [{'feature': feat, 'importance': round(float(imp), 4)} for feat, imp in zip(FEATURE_COLUMNS, importances)],
        key=lambda x: x['importance'],
        reverse=True
    )

    # Missing values count per column before imputation
    missing_summary = df[REQUIRED_COLUMNS].isnull().sum().to_dict()

    # Dataset info summary
    total_patients = int(len(df))
    chd_cases = int((df['TenYearCHD'] == 1).sum())
    non_chd_cases = int((df['TenYearCHD'] == 0).sum())
    num_features = len(FEATURE_COLUMNS)

    # Save to global state
    global_state['raw_df'] = df
    global_state['model'] = model
    global_state['num_imputer'] = num_imputer
    global_state['cat_imputer'] = cat_imputer
    global_state['scaler'] = scaler
    global_state['metrics'] = {
        'accuracy': round(float(acc), 4),
        'precision': round(float(prec), 4),
        'recall': round(float(rec), 4),
        'f1_score': round(float(f1), 4),
        'balanced_accuracy': round(float(balanced_acc), 4),
        'roc_auc': round(float(roc_auc), 4),
        'brier_score': round(float(brier_score), 4),
        'test_event_rate': round(float(y_test.mean()), 4),
        'mean_predicted_risk': round(float(y_proba.mean()), 4)
    }
    global_state['confusion_matrix'] = {
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp)
    }
    global_state['roc_curve'] = {
        'fpr': [round(x, 4) for x in fpr_sampled],
        'tpr': [round(x, 4) for x in tpr_sampled],
        'auc': round(float(roc_auc), 4)
    }
    global_state['feature_importances'] = feat_importance_list
    global_state['dataset_info'] = {
        'total_patients': total_patients,
        'chd_cases': chd_cases,
        'non_chd_cases': non_chd_cases,
        'num_features': num_features,
        'missing_summary': missing_summary
    }

    # Save model state to disk
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({
        'model': model,
        'num_imputer': num_imputer,
        'cat_imputer': cat_imputer,
        'scaler': scaler,
        'metrics': global_state['metrics'],
        'feature_importances': global_state['feature_importances']
    }, MODEL_PATH)

    return True

# Initialize default dataset on server startup
def init_default_dataset():
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            is_valid, msg = validate_csv(df)
            if is_valid:
                train_and_evaluate_pipeline(df)
                print("Default Framingham dataset loaded and logistic risk model trained successfully.")
            else:
                print(f"Dataset validation failed: {msg}")
        except Exception as e:
            print(f"Error loading default dataset: {str(e)}")

init_default_dataset()

# ==========================================
# FLASK ROUTES
# ==========================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded in request.'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No selected file.'}), 400

    if not file.filename.endswith('.csv'):
        return jsonify({'success': False, 'error': 'Invalid file format. Please upload a valid .csv file.'}), 400

    try:
        df = pd.read_csv(file)
        is_valid, error_msg = validate_csv(df)
        if not is_valid:
            return jsonify({'success': False, 'error': error_msg}), 400

        if len(df) < 50:
            return jsonify({'success': False, 'error': 'Dataset has insufficient rows. Minimum 50 patient records required.'}), 400

        # Process and retrain model
        train_and_evaluate_pipeline(df)

        return jsonify({
            'success': True,
            'message': 'Dataset uploaded and processed successfully! Model re-trained.',
            'dataset_info': global_state['dataset_info']
        })
    except Exception as e:
        return jsonify({'success': False, 'error': f"Failed to process CSV file: {str(e)}"}), 500

@app.route('/api/dashboard-data', methods=['GET'])
def get_dashboard_data():
    if global_state['raw_df'] is None:
        return jsonify({'error': 'Model not trained or no dataset loaded.'}), 400

    df = global_state['raw_df']
    preview_df = df.head(15).fillna('NA').to_dict(orient='records')
    
    return jsonify({
        'info': global_state['dataset_info'],
        'preview': preview_df
    })

@app.route('/api/analysis-data', methods=['GET'])
def get_analysis_data():
    if global_state['raw_df'] is None:
        return jsonify({'error': 'No dataset loaded.'}), 400

    df = global_state['raw_df']

    # Compute correlation matrix for numerical features
    num_cols_present = [c for c in FEATURE_COLUMNS + ['TenYearCHD'] if c in df.columns]
    corr_matrix = df[num_cols_present].corr(numeric_only=True).round(3).fillna(0).to_dict()

    # Generate distributions for charts
    distributions = {
        'age': df['age'].dropna().tolist(),
        'gender': df['male'].value_counts().to_dict(),
        'currentSmoker': df['currentSmoker'].value_counts().to_dict(),
        'diabetes': df['diabetes'].value_counts().to_dict(),
        'TenYearCHD': df['TenYearCHD'].value_counts().to_dict(),
        'totChol': df['totChol'].dropna().tolist(),
        'sysBP': df['sysBP'].dropna().tolist(),
        'diaBP': df['diaBP'].dropna().tolist(),
        'BMI': df['BMI'].dropna().tolist(),
        'heartRate': df['heartRate'].dropna().tolist(),
        'glucose': df['glucose'].dropna().tolist()
    }

    return jsonify({
        'distributions': distributions,
        'correlation': corr_matrix
    })

@app.route('/api/model-performance', methods=['GET'])
def get_model_performance():
    if global_state['model'] is None:
        return jsonify({'error': 'Model not trained.'}), 400

    return jsonify({
        'metrics': global_state['metrics'],
        'confusion_matrix': global_state['confusion_matrix'],
        'roc_curve': global_state['roc_curve']
    })

@app.route('/api/feature-importance', methods=['GET'])
def get_feature_importance():
    if global_state['model'] is None:
        return jsonify({'error': 'Model not trained.'}), 400

    return jsonify({
        'feature_importances': global_state['feature_importances']
    })

@app.route('/api/predict', methods=['POST'])
def predict_risk():
    if global_state['model'] is None:
        return jsonify({'error': 'Model not trained. Please upload a dataset first.'}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'No input data provided.'}), 400

    try:
        missing = [column for column in FEATURE_COLUMNS if column not in data]
        if missing:
            return jsonify({'error': f"Missing required patient inputs: {', '.join(missing)}."}), 400
        try:
            patient_data = {column: float(data[column]) for column in FEATURE_COLUMNS}
        except (TypeError, ValueError):
            return jsonify({'error': 'All patient inputs must be numeric.'}), 400
        if not np.isfinite(list(patient_data.values())).all():
            return jsonify({'error': 'All patient inputs must be finite numbers.'}), 400

        ranges = {
            'age': (20, 100, 'Age must be between 20 and 100.'),
            'cigsPerDay': (0, 100, 'Cigarettes per day must be between 0 and 100.'),
            'totChol': (100, 600, 'Total cholesterol must be between 100 and 600 mg/dL.'),
            'sysBP': (70, 250, 'Systolic blood pressure must be between 70 and 250 mmHg.'),
            'diaBP': (40, 150, 'Diastolic blood pressure must be between 40 and 150 mmHg.'),
            'BMI': (10, 60, 'BMI must be between 10 and 60.'),
            'heartRate': (30, 220, 'Heart rate must be between 30 and 220 bpm.'),
            'glucose': (40, 500, 'Glucose must be between 40 and 500 mg/dL.')
        }
        for column, (minimum, maximum, error) in ranges.items():
            if not minimum <= patient_data[column] <= maximum:
                return jsonify({'error': error}), 400

        categorical_values = {
            'male': {0, 1},
            'education': {1, 2, 3, 4},
            'currentSmoker': {0, 1},
            'BPMeds': {0, 1},
            'prevalentStroke': {0, 1},
            'prevalentHyp': {0, 1},
            'diabetes': {0, 1}
        }
        for column, allowed_values in categorical_values.items():
            if patient_data[column] not in allowed_values:
                return jsonify({'error': f"Invalid value for {column}."}), 400

        # If user is a non-smoker, smoking must not add any extra risk
        if patient_data['currentSmoker'] == 0:
            patient_data['cigsPerDay'] = 0.0

        input_df = pd.DataFrame([patient_data])[FEATURE_COLUMNS]

        # Impute missing values if any
        num_imputed = global_state['num_imputer'].transform(input_df[NUMERICAL_COLUMNS])
        cat_imputed = global_state['cat_imputer'].transform(input_df[CATEGORICAL_COLUMNS])

        processed_input = pd.DataFrame(index=input_df.index)
        for idx, col in enumerate(NUMERICAL_COLUMNS):
            processed_input[col] = num_imputed[:, idx]
        for idx, col in enumerate(CATEGORICAL_COLUMNS):
            processed_input[col] = cat_imputed[:, idx]

        processed_input = processed_input[FEATURE_COLUMNS]

        # Scale input
        scaled_input = global_state['scaler'].transform(processed_input)

        # Predict probability of 10-year CHD
        proba = global_state['model'].predict_proba(scaled_input)[0][1]
        percentage = round(proba * 100, 1)

        # Risk Classification Level
        if percentage < 15.0:
            risk_level = "Low Risk"
            risk_color = "success"
        elif percentage < 30.0:
            risk_level = "Medium Risk"
            risk_color = "warning"
        else:
            risk_level = "High Risk"
            risk_color = "danger"

        return jsonify({
            'success': True,
            'probability': proba,
            'percentage': f"{percentage}%",
            'percentage_val': percentage,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'model': 'Logistic Regression',
            'disclaimer': 'This prediction is generated by a machine learning model for educational and research purposes. It should not be used as a medical diagnosis.'
        })

    except Exception as e:
        return jsonify({'error': f"Prediction failed: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
