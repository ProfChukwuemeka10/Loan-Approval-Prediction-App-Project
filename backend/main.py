import logging
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df.columns = df.columns.str.strip()

        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()

        if "education" in df.columns and df["education"].dtype == object:
            df["education"] = df["education"].map(
                {"Graduate": 1, "Not Graduate": 0}
            )

        if "self_employed" in df.columns and df["self_employed"].dtype == object:
            df["self_employed"] = df["self_employed"].map(
                {"No": 0, "Yes": 1}
            )

        df = df.drop(
            columns=[c for c in ["loan_id", "loan_status"] if c in df.columns]
        )

        if "residential_assets_value" in df.columns:
            df.loc[df["residential_assets_value"] < 0,
                   "residential_assets_value"] = np.nan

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
        df["loan_per_year_to_income"] = (
            df["loan_per_year"] / df["income_annum"]
        )

        return df.replace([np.inf, -np.inf], np.nan)



import sys
sys.modules["__main__"].FeatureEngineer = FeatureEngineer


app = FastAPI(
    title="Loan Approval Prediction API",
    description=(
        "Prediction API for a research/prototype loan approval classifier. "
        "Outputs should not be used as the sole basis for real credit decisions."
    ),
    version="1.0.0",
)

MODEL_PATH = Path(__file__).resolve().parent / "loan_rf_pipeline.pkl"
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            logger.error("Model file not found: %s", MODEL_PATH)
            raise RuntimeError("The trained model file is missing.")
        logger.info("Loading trained loan pipeline from %s", MODEL_PATH)
        _model = joblib.load(MODEL_PATH)
    return _model


class LoanRequest(BaseModel):
    no_of_dependents: int = Field(ge=0, le=20)
    education: Literal["Graduate", "Not Graduate"]
    self_employed: Literal["No", "Yes"]
    income_annum: float = Field(ge=0)
    loan_amount: float = Field(ge=0)
    loan_term: int = Field(gt=0, le=50)
    cibil_score: int = Field(ge=300, le=900)
    residential_assets_value: float = Field(ge=0)
    commercial_assets_value: float = Field(ge=0)
    luxury_assets_value: float = Field(ge=0)
    bank_asset_value: float = Field(ge=0)


@app.get("/")
def root():
    return {
        "status": "healthy",
        "service": "Loan Approval Prediction API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    # Lightweight platform health check; model is loaded on first prediction.
    return {"status": "ok"}


@app.post("/predict")
def predict_loan(request: LoanRequest):
    try:
        
        input_data = pd.DataFrame([request.model_dump()])
        model = get_model()

        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)
        if 1 not in classes:
            raise RuntimeError(
                "The saved model does not contain class 1 (Approved)."
            )
        approval_probability = float(probabilities[classes.index(1)])

        return {
            "prediction": prediction,
            "label": "Approved" if prediction == 1 else "Rejected",
            "confidence": approval_probability,
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Loan prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the backend logs for details.",
        )
