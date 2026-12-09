import os
import sys
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.base import BaseEstimator, TransformerMixin

# --- 1. Define FeatureEngineer ---
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        
        # Strip column names and string cells
        df.columns = df.columns.str.strip()
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()

        # Encode categoricals
        if "education" in df.columns and df["education"].dtype == object:
            df["education"] = df["education"].map({"Graduate": 1, "Not Graduate": 0})
        if "self_employed" in df.columns and df["self_employed"].dtype == object:
            df["self_employed"] = df["self_employed"].map({"No": 0, "Yes": 1})

        # Drop non-feature columns
        df = df.drop(columns=[c for c in ["loan_id", "loan_status"] if c in df.columns])

        # Handle negative residential assets
        if "residential_assets_value" in df.columns:
            df.loc[df["residential_assets_value"] < 0, "residential_assets_value"] = np.nan

        # Ratio features
        df["total_assets"] = (
            df["residential_assets_value"]
            + df["commercial_assets_value"]
            + df["luxury_assets_value"]
            + df["bank_asset_value"]
        )
        df["loan_to_income"] = df["loan_amount"] / df["income_annum"]
        df["loan_to_assets"] = df["loan_amount"] / df["total_assets"]
        df["assets_to_income"] = df["total_assets"] / df["income_annum"]
        df["liquid_to_assets"] = df["bank_asset_value"] / df["total_assets"]
        df["loan_per_year"] = df["loan_amount"] / df["loan_term"]
        df["loan_per_year_to_income"] = df["loan_per_year"] / df["income_annum"]

        # Replace infinities
        df = df.replace([np.inf, -np.inf], np.nan)
        return df

# Register the class
sys.modules['__main__'].FeatureEngineer = FeatureEngineer

# --- 2. Load the model ---
app = FastAPI(title="Loan Approval API")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "loan_rf_pipeline.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# --- 3. Request Schema ---
class LoanRequest(BaseModel):
    no_of_dependents: int
    education: str 
    self_employed: str 
    income_annum: float
    loan_amount: float
    loan_term: int
    cibil_score: int
    residential_assets_value: float
    commercial_assets_value: float
    luxury_assets_value: float
    bank_asset_value: float

# --- 4. Endpoints ---
@app.get("/")
def read_root():
    return {"status": "healthy"}

@app.post("/predict")
def predict_loan(request: LoanRequest):
    try:
        # Manually map strings to numbers to guarantee no strings hit the model
        edu_mapped = 1 if request.education == "Graduate" else 0
        emp_mapped = 1 if request.self_employed == "Yes" else 0

        input_data = pd.DataFrame([{
            "no_of_dependents": request.no_of_dependents,
            "education": edu_mapped,
            "self_employed": emp_mapped,
            "income_annum": request.income_annum,
            "loan_amount": request.loan_amount,
            "loan_term": request.loan_term,
            "cibil_score": request.cibil_score,
            "residential_assets_value": request.residential_assets_value,
            "commercial_assets_value": request.commercial_assets_value,
            "luxury_assets_value": request.luxury_assets_value,
            "bank_asset_value": request.bank_asset_value
        }])

        # Predict
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        return {
            "prediction": int(prediction),
            "label": "Approved" if prediction == 1 else "Rejected",
            "confidence": float(prob)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))