import logging
import sys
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

        
        for col in ("education", "self_employed"):
            if col in df.columns:
                df[col] = df[col].astype("string").str.strip()

        if "education" in df.columns:
            df["education"] = df["education"].map(
                {"Graduate": 1, "Not Graduate": 0}
            )

        if "self_employed" in df.columns:
            df["self_employed"] = df["self_employed"].map(
                {"No": 0, "Yes": 1}
            )

        # Fail clearly if an unexpected category slips past request validation.
        for col in ("education", "self_employed"):