
import logging
import pickle
import sys
import traceback
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import sklearn

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from sklearn.base import BaseEstimator, TransformerMixin


# ============================================================
# 1. LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        df = X.copy()

        # Clean column names
        df.columns = df.columns.str.strip()

        # Remove leading and trailing spaces from object columns
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()

        # ----------------------------------------------------
        # Encode Education
        # ----------------------------------------------------

        education_map = {
            "Graduate": 1,
            "Not Graduate": 0
        }

        education_values = (
            df["education"]
            .astype("string")
            .str.strip()
        )

        education_encoded = education_values.map(education_map)

        if education_encoded.isna().any():
            invalid = education_values[
                education_encoded.isna()
            ].unique().tolist()

            raise ValueError(
                f"Unrecognised education values: {invalid}"
            )

        df["education"] = education_encoded.astype("int64")

        # ----------------------------------------------------
        # Encode Self-Employment
        # ----------------------------------------------------

        employment_map = {
            "No": 0,
            "Yes": 1
        }

        employment_values = (
            df["self_employed"]
            .astype("string")
            .str.strip()
        )

        employment_encoded = employment_values.map(employment_map)

        if employment_encoded.isna().any():
            invalid = employment_values[
                employment_encoded.isna()
            ].unique().tolist()

            raise ValueError(
                f"Unrecognised self_employed values: {invalid}"
            )

        df["self_employed"] = employment_encoded.astype("int64")

        # ----------------------------------------------------
        # Drop Unnecessary Columns
        # ----------------------------------------------------

        df = df.drop(
            columns=[
                col for col in ["loan_id", "loan_status"]
                if col in df.columns
            ]
        )

        # ----------------------------------------------------
        # Correct Negative Residential Asset Values
        # ----------------------------------------------------

        df.loc[
            df["residential_assets_value"] < 0,
            "residential_assets_value"
        ] = np.nan

        # ----------------------------------------------------
        # Feature Engineering
        # ----------------------------------------------------

        df["total_assets"] = (
            df["residential_assets_value"]
            + df["commercial_assets_value"]
            + df["luxury_assets_value"]
            + df["bank_asset_value"]
        )

        df["loan_to_income"] = (
            df["loan_amount"] / df["income_annum"]
        )

        df["loan_to_assets"] = (
            df["loan_amount"] / df["total_assets"]
        )

        df["assets_to_income"] = (
            df["total_assets"] / df["income_annum"]
        )

        df["liquid_to_assets"] = (
            df["bank_asset_value"] / df["total_assets"]
        )

        df["loan_per_year"] = (
            df["loan_amount"] / df["loan_term"]
        )

        df["loan_per_year_to_income"] = (
            df["loan_per_year"] / df["income_annum"]
        )

        # Replace infinite values with NaN
        df = df.replace([np.inf, -np.inf], np.nan)

        return df


# Preserve compatibility with the saved pickle artifact
sys.modules["__main__"].FeatureEngineer = FeatureEngineer


# ============================================================
# 3. MODEL CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "loan_rf_pipeline.pkl"


# ============================================================
# 4. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Loan Approval Prediction API",
    description=(
        "API for predicting loan approval "
        "using a trained Random Forest pipeline."
    ),
    version="1.0.0"
)


# ============================================================
# 5. CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ============================================================
# 6. LOAD TRAINED PIPELINE
# ============================================================

model = None


def load_model():

    global model

    if not MODEL_PATH.exists():

        logger.error(
            "Model file not found: %s",
            MODEL_PATH
        )

        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    with open(MODEL_PATH, "rb") as file:

        model = pickle.load(file)

    logger.info(
        "Model loaded successfully from %s",
        MODEL_PATH
    )

    return model


try:

    load_model()

except Exception:

    logger.exception(
        "Failed to load the trained model."
    )


# ============================================================
# 7. INPUT VALIDATION SCHEMA
# ============================================================

class LoanApplication(BaseModel):

    no_of_dependents: int = Field(ge=0)

    education: Literal["Graduate", "Not Graduate"]

    self_employed: Literal["Yes", "No"]

    income_annum: float = Field(gt=0)

    loan_amount: float = Field(gt=0)

    loan_term: float = Field(gt=0)

    cibil_score: float = Field(ge=0, le=900)

    residential_assets_value: float

    commercial_assets_value: float

    luxury_assets_value: float

    bank_asset_value: float


# ============================================================
# 8. ROOT ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Loan Approval Prediction API is running.",
        "model_loaded": model is not None
    }


# ============================================================
# 9. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": (
            "healthy" if model is not None
            else "unavailable"
        ),
        "model_file_exists": MODEL_PATH.exists(),
        "model_loaded": model is not None
    }


# ============================================================
# 10. DIAGNOSTIC ENDPOINT
# ============================================================

@app.get("/diagnose")
def diagnose():

    results = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "model_loaded": model is not None
    }

    if model is None:

        results["error"] = "Model is not loaded."

        return results

    results["pipeline_steps"] = [
        {
            "name": name,
            "class": type(step).__name__
        }
        for name, step in model.steps
    ]

    # Synthetic test application
    sample = pd.DataFrame([{
        "no_of_dependents": 0,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 5000000,
        "loan_amount": 15000000,
        "loan_term": 10,
        "cibil_score": 750,
        "residential_assets_value": 5000000,
        "commercial_assets_value": 2000000,
        "luxury_assets_value": 1000000,
        "bank_asset_value": 1000000
    }])

    results["original_input"] = (
        sample.to_dict(orient="records")
    )

    # Inspect each transformation stage
    X = sample.copy()

    results["stages"] = {}

    for name, step in model.steps[:-1]:

        try:

            X = step.transform(X)

            if isinstance(X, pd.DataFrame):

                results["stages"][name] = {
                    "success": True,
                    "shape": list(X.shape),
                    "columns": X.columns.tolist(),
                    "values": X.to_dict(orient="records"),
                    "dtypes": (
                        X.dtypes.astype(str).to_dict()
                    )
                }

            else:

                results["stages"][name] = {
                    "success": True,
                    "shape": list(X.shape),
                    "values": np.asarray(X).tolist(),
                    "dtype": str(X.dtype)
                }

        except Exception as error:

            results["stages"][name] = {
                "success": False,
                "error": str(error)
            }

            break

    # Test the complete trained pipeline
    try:

        prediction = int(
            model.predict(sample)[0]
        )

        probabilities = model.predict_proba(sample)[0]

        classes = list(model.classes_)

        approval_index = classes.index(1)

        results["prediction_test"] = prediction

        results["prediction_test_label"] = (
            "Approved" if prediction == 1
            else "Rejected"
        )

        results["prediction_test_confidence"] = round(
            float(probabilities[approval_index]),
            4
        )

        results["prediction_test_status"] = "success"

    except Exception as error:

        results["prediction_test_status"] = "failed"

        results["prediction_test_error"] = (
            f"{type(error).__name__}: {str(error)}"
        )

    return results


# ============================================================
# 11. LOAN PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict_loan(application: LoanApplication):

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    try:

        # Convert validated input into a dictionary
        input_dict = (
            application.model_dump()
            if hasattr(application, "model_dump")
            else application.dict()
        )

        # Create a one-row DataFrame
        input_data = pd.DataFrame([input_dict])

        # Generate prediction
        prediction = int(
            model.predict(input_data)[0]
        )

        # Obtain class probabilities
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        if 1 not in classes:

            raise ValueError(
                f"Expected approval class 1, "
                f"but found classes: {classes}"
            )

        approval_index = classes.index(1)

        confidence = float(
            probabilities[approval_index]
        )

        label = (
            "Approved" if prediction == 1
            else "Rejected"
        )

        return {
            "prediction": prediction,
            "label": label,
            "confidence": round(confidence, 4)
        }

    except Exception as error:

        logger.error(
            "Prediction failed:\n%s",
            traceback.format_exc()
        )

        raise HTTPException(
            status_code=500,
            detail=f"{type(error).__name__}: {str(error)}"
        )


# ============================================================
# 12. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
