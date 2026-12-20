
import pickle
import sys
import traceback
from pathlib import Path

import pandas as pd

from main import FeatureEngineer


# Register FeatureEngineer for pickle compatibility
sys.modules["__main__"].FeatureEngineer = FeatureEngineer

MODEL_PATH = Path(__file__).resolve().parent / "loan_rf_pipeline.pkl"

print("=" * 60)
print("LOAN MODEL DIAGNOSTIC")
print("=" * 60)

try:
    print("\n1. Checking model file...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("Model file found:", MODEL_PATH)

    print("\n2. Loading model...")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    print("Model loaded successfully.")
    print("Pipeline steps:", list(model.named_steps.keys()))

    sample = pd.DataFrame([{
        "no_of_dependents": 2,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 5000000,
        "loan_amount": 15000000,
        "loan_term": 10,
        "cibil_score": 750,
        "residential_assets_value": 5000000,
        "commercial_assets_value": 3000000,
        "luxury_assets_value": 2000000,
        "bank_asset_value": 1000000
    }])

    print("\n3. Testing feature engineering...")

    feature_engineer = model.named_steps["features"]
    transformed = feature_engineer.transform(sample)

    print(
        transformed[["education", "self_employed"]].to_string(
            index=False
        )
    )

    print("\n4. Testing preprocessing...")

    preprocessor = model.named_steps["preprocess"]
    processed = preprocessor.transform(transformed)

    print("Preprocessing successful.")
    print("Processed shape:", processed.shape)

    print("\n5. Testing complete pipeline...")

    prediction = model.predict(sample)
    probabilities = model.predict_proba(sample)

    print("Prediction:", prediction)
    print("Probabilities:", probabilities)
    print("\nALL TESTS PASSED.")

except Exception:
    print("\nDIAGNOSTIC FAILED.")
    traceback.print_exc()

print("\n" + "=" * 60)
