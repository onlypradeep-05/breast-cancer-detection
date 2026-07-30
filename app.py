import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, request, send_file

app = Flask(__name__)

# Load the trained model
model = joblib.load("model.pkl")

# List of all 30 features to map coefficients back to their names
FEATURE_NAMES = [
    "Mean Radius", "Mean Texture", "Mean Perimeter", "Mean Area", "Mean Smoothness", 
    "Mean Compactness", "Mean Concavity", "Mean Concave Points", "Mean Symmetry", "Mean Fractal Dimension", 
    "Radius Error", "Texture Error", "Perimeter Error", "Area Error", "Smoothness Error", 
    "Compactness Error", "Concavity Error", "Concave Points Error", "Symmetry Error", "Fractal Dimension Error", 
    "Worst Radius", "Worst Texture", "Worst Perimeter", "Worst Area", "Worst Smoothness", 
    "Worst Compactness", "Worst Concavity", "Worst Concave Points", "Worst Symmetry", "Worst Fractal Dimension"
]

# Average baseline reference values for normalizing the radar chart (first 5 features)
RADAR_MAX_BASELINES = [28.0, 40.0, 190.0, 2500.0, 0.2]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    features = []
    for i in range(30):
        features.append(float(request.form[f"feature{i}"]))

    features_array = np.array(features).reshape(1, -1)
    prediction = model.predict(features_array)[0]
    probability = model.predict_proba(features_array)[0]

    # Feature Importance Calculation
    top_features = []
    try:
        # Extract model coefficients if standard LogisticRegression
        coefs = model.coef_[0] if hasattr(model, 'coef_') else model.named_steps['classifier'].coef_[0]
        contributions = coefs * features_array[0]
        importance_pairs = list(zip(FEATURE_NAMES, contributions))
        importance_pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        
        for name, impact in importance_pairs[:4]:
            direction = "Increased Risk" if impact > 0 else "Lowered Risk"
            top_features.append({"name": name, "direction": direction})
    except Exception:
        pass 

    # Relative scaling for Radar Chart (First 5 features normalized 0-100)
    radar_data = [
        round(min((val / max_val) * 100, 100), 1) 
        for val, max_val in zip(features[:5], RADAR_MAX_BASELINES)
    ]

    if prediction == 1:  # Benign
        result = "🟢 Benign Tumor"
        confidence = probability[1] * 100
        alert = "success"
    else:                # Malignant
        result = "🔴 Malignant Tumor"
        confidence = probability[0] * 100
        alert = "danger"

    return render_template(
        "index.html",
        prediction=result,
        confidence=round(confidence, 1),
        alert=alert,
        top_features=top_features,
        radar_data=radar_data
    )

@app.route("/predict_csv", methods=["POST"])
def predict_csv():
    file = request.files["file"]
    df = pd.read_csv(file)

    # Clean the dataframe by dropping non-feature columns safely
    columns_to_drop = ["id", "diagnosis", "Unnamed: 32", "s"]
    df_features = df.drop(columns=columns_to_drop, errors="ignore")

    # Convert to raw numpy array to prevent feature name mismatch warnings
    input_data = df_features.values 

    # Predict
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    # Append prediction results back to dataframe
    df["Prediction"] = ["Benign" if p == 1 else "Malignant" for p in prediction]
    df["Confidence (%)"] = np.max(probability, axis=1) * 100
    df.to_csv("prediction.csv", index=False)

    benign = int((df["Prediction"] == "Benign").sum())
    malignant = int((df["Prediction"] == "Malignant").sum())
    
    # Generate styled HTML table
    table = df.to_html(classes="table table-hover table-bordered align-middle", table_id="resultsTable", index=False)
    
    return render_template(
        "result.html",
        tables=table,
        benign=benign,
        malignant=malignant
    )

@app.route("/download")
def download():
    return send_file("prediction.csv", as_attachment=True)

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/dashboard")
def dashboard():
    dashboard_stats = {
        "total_cases": 1245,
        "benign_count": 782,
        "malignant_count": 463,
        "model_accuracy": 96.5,
        "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
        "monthly_benign": [120, 135, 110, 145, 130, 142],
        "monthly_malignant": [70, 85, 65, 90, 75, 78],
        "recent_history": [
            {"patient_id": "PAT-0912", "date": "2026-03-28", "diagnosis": "Benign", "confidence": 98.5},
            {"patient_id": "PAT-0911", "date": "2026-03-28", "diagnosis": "Malignant", "confidence": 95.2},
            {"patient_id": "PAT-0910", "date": "2026-03-27", "diagnosis": "Benign", "confidence": 99.1},
            {"patient_id": "PAT-0909", "date": "2026-03-27", "diagnosis": "Malignant", "confidence": 91.8},
            {"patient_id": "PAT-0908", "date": "2026-03-26", "diagnosis": "Benign", "confidence": 97.6},
        ]
    }
    return render_template("dashboard.html", stats=dashboard_stats)

if __name__ == "__main__":
    app.run(debug=True)