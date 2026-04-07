# predict_risk.py
import pandas as pd
import joblib
import traceback

# === Load trained models once ===
try:
    ensemble_model = joblib.load("ensemble_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
except Exception as e:
    raise RuntimeError(f"Failed to load model files: {str(e)}")

# === Prediction function ===
def predict_risk(data: dict) -> dict:
    """
    Accepts a dict of user answers (keys should match feature columns or will be filled as 0)
    Returns a dict with 'riskLevel' and 'score'
    """
    try:
        # Build DataFrame safely
        df = pd.DataFrame([data])

        # Ensure all expected features exist
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0

        df = df[feature_cols]

        # Numeric columns
        num_cols = ['Age', 'Sexual Partners', 'First_Sexual_Activity_Age', 'Risk_Score']
        for col in num_cols:
            if col not in df.columns:
                df[col] = 0
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        # Scale numeric columns
        df[num_cols] = scaler.transform(df[num_cols])

        # Predict
        prob = ensemble_model.predict_proba(df)[:, 1][0]
        score = round(prob * 10)

        riskLevel = (
            "low" if score < 4
            else "medium" if score < 7
            else "high"
        )

        return {"riskLevel": riskLevel, "score": score}

    except Exception as e:
        # Return structured error
        return {
            "error": "Prediction failed",
            "details": str(e),
            "trace": traceback.format_exc()
        }
