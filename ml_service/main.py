# ml_service/main.py
from fastapi import FastAPI, HTTPException, Depends
from sqlalchemy.orm import Session
from advice import SessionLocal, engine
from models import Advice
from models import User
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib
import traceback

#Load models and scaler once at startup
try:
    ensemble_model = joblib.load("ensemble_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
except Exception as e:
    raise RuntimeError(f"Failed to load model files: {e}")

#FastAPI app
app = FastAPI(title="Cervical Cancer Risk Prediction API")

# Pydantic model for input validation
class RiskInput(BaseModel):
    Age: int
    Sexual_Partners: int
    First_Sexual_Activity_Age: int
    Smoker: str = "no"
    STDs_History: str = "no"
    Pap_Result_Positive: str = "no"
    HPV_Pap: str = "no"
    Cervical_Screening: str = "none"  # "hpv dna test", "pap smear", "none"

# Prediction endpoint 
@app.post("/predict-risk")
def predict_risk(input_data: RiskInput):
    try:
        # Convert to dict
        data = input_data.dict()

        # Fix column name for ML feature
        data['Sexual Partners'] = data.pop('Sexual_Partners')

        # Map yes/no strings to 0/1
        for key in ['Smoker', 'STDs_History', 'Pap_Result_Positive', 'HPV_Pap']:
            v = data.get(key, "no")
            data[key] = 1 if isinstance(v, str) and v.lower() == "yes" else 0

        # Map cervical screening to derived features
        cs = data.get("Cervical_Screening", "").lower()
        if "hpv" in cs:
            data['HPV_Pap'] = 1
            data['Pap_Result_Positive'] = 0
        elif "pap" in cs:
            data['Pap_Result_Positive'] = 1
            data['HPV_Pap'] = 0
        else:
            data['HPV_Pap'] = 0
            data['Pap_Result_Positive'] = 0

        # Derived features from ML model
        data['Age_Group'] = 0 if data['Age'] <= 20 else 1 if data['Age'] <= 30 else 2 if data['Age'] <= 40 else 3 if data['Age'] <= 50 else 4
        data['High_Sexual_Partners'] = 1 if data['Sexual Partners'] >= 3 else 0
        data['Early_Sexual_Activity'] = 1 if data['First_Sexual_Activity_Age'] < 16 else 0
        data['Risk_Score'] = data['High_Sexual_Partners'] + data['Early_Sexual_Activity'] + data['Smoker'] + data['STDs_History'] + data['Pap_Result_Positive']
        data['HighRisk_Combo'] = data['High_Sexual_Partners'] * data['Early_Sexual_Activity'] * data['Smoker']
        data['HighRisk_Sexual_Age'] = data['High_Sexual_Partners'] * data['Early_Sexual_Activity']
        data['Smoking_STDs'] = data['Smoker'] * data['STDs_History']

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Ensure all features exist
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[feature_cols]

        # Scale numeric features
        num_cols = ['Age', 'Sexual Partners', 'First_Sexual_Activity_Age', 'Risk_Score']
        df[num_cols] = scaler.transform(df[num_cols])

        # Predict
        prob = ensemble_model.predict_proba(df)[:, 1][0]
        score = round(prob * 10)
        riskLevel = "low" if score < 4 else "medium" if score < 7 else "high"

        return {"riskLevel": riskLevel, "score": score}

    except Exception as e:
        traceback_str = traceback.format_exc()
        raise HTTPException(status_code=500, detail={"error": str(e), "trace": traceback_str})
#Code for the SQL ADVICE database
# Allowing Flutter to call my backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
#add the DB dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
#Table existenceee
from advice import Base
Base.metadata.create_all(bind=engine)
#endpoint
@app.get("/api/advice")
def get_advice(category: str, db: Session = Depends(get_db)):
    advice_list = db.query(Advice).filter(Advice.Category == category).all()
    if not advice_list:
        raise HTTPException(status_code=404, detail="No advice found for this category")
    return [
        {"Topic": advice.Topic, "Information": advice.Information}
        for advice in advice_list
    ]
class UserCreate(BaseModel):
    name: str
    age: int
    location: str
from models import User

@app.post("/users")
def create_user(user: UserCreate, db: Session = Depends(get_db)):
    try:
        new_user = User(
            name=user.name,
            age=user.age,
            location=user.location
        )

        db.add(new_user)      # stage insert
        db.commit()           # save to DB
        db.refresh(new_user)  # get ID from DB

        return new_user

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
