# 🏦 Loan Approval Prediction System

An end-to-end, production-ready Machine Learning application that predicts whether a loan application will be **Approved** or **Rejected** based on the applicant's financial profile. 

This project demonstrates the complete data science lifecycle: from Exploratory Data Analysis (EDA) and advanced custom feature engineering in a Jupyter Notebook, to serving the model via a **FastAPI** backend hosted on **Vercel**, and delivering a clean user experience through a **Streamlit** frontend deployed on **Streamlit Cloud**.

## 🔗 Live Application Links

*   **🚀 Streamlit Frontend:** [https://loan-approval-prediction-app-project.streamlit.app/](https://loan-approval-prediction-app-project.streamlit.app/)
*   **⚙️ FastAPI Backend (Vercel):** [https://loan-approval-prediction-app-projec-gold.vercel.app/](https://loan-approval-prediction-app-projec-gold.vercel.app/)
    *   *Note: You can view the interactive API documentation by appending `/docs` to the Vercel link.*

---

## 📊 1. Data Exploration and Feature Engineering

The dataset (`loan_approval_dataset.csv`) contains over **4,269 records** with 13 initial columns. The EDA and preprocessing phase involved:

*   **Data Cleaning:** Stripping whitespace from column names and string values to prevent mapping errors (e.g., `" Graduate"` vs `"Graduate"`).
*   **Categorical Encoding:** Mapping `education` ("Graduate" = 1, "Not Graduate" = 0), `self_employed` ("Yes" = 1, "No" = 0), and the target `loan_status` ("Approved" = 1, "Rejected" = 0).
*   **Handling Outliers:** Replacing negative values in `residential_assets_value` with `NaN` for downstream imputation.
*   **Advanced Feature Engineering:** Loan approval is fundamentally about repayment capacity vs. requested amount. The raw columns don't express this, so we engineered new ratio-based features:
    *   **`total_assets`**: Sum of residential, commercial, luxury, and bank assets.
    *   **`loan_to_income`**: The ratio of the requested loan to annual income.
    *   **`loan_to_assets`**: The ratio of the requested loan to total assets.
    *   **`assets_to_income`**: A measure of wealth generation.
    *   **`liquid_to_assets`**: A liquidity check using bank assets.
    *   **`loan_per_year` & `loan_per_year_to_income`**: Per-term obligations.

## 🧠 2. Machine Learning Pipeline

To ensure no data leakage and perfect portability, the entire preprocessing and modeling steps were wrapped in a custom Scikit-Learn `Pipeline`:

*   **Custom Transformer (`FeatureEngineer`):** A custom `BaseEstimator` class that dynamically calculates the ratio features on the fly.
*   **Preprocessing:** 
    *   `SimpleImputer(strategy="median")` and `StandardScaler()` for numerical features.
    *   `SimpleImputer(strategy="most_frequent")` for binary features.
*   **Algorithm:** A `RandomForestClassifier` (300 estimators, `min_samples_leaf=2`, `class_weight="balanced"`) to handle the classification.

### Model Performance:
*   **Accuracy:** 99.77%
*   **Precision:** 99.62%
*   **Recall:** 100.00%
*   **F1 Score:** 99.81%

---

## 🏗️ 3. Production Architecture

The application is decoupled into two independent services to simulate a real-world production environment:

1.  **The Backend (`/backend`):**
    *   Built with **FastAPI**.
    *   Loads the `loan_rf_pipeline.pkl` on startup.
    *   Uses a `sys.modules` trick to ensure the custom `FeatureEngineer` class is available during unpickling, bypassing Vercel's `__main__` module limitations.
    *   Maps incoming JSON strings (e.g., "Graduate") to integers *before* passing them to the pipeline to guarantee no type errors.
    *   **Hosted on:** Vercel (Serverless).
2.  **The Frontend (`/frontend`):**
    *   Built with **Streamlit**.
    *   Utilizes a multi-column layout for clean data entry.
    *   Connects to the Vercel API and dynamically renders Success (Approved) or Error (Rejected) states with confidence scores.
    *   **Hosted on:** Streamlit Community Cloud.

---

## 📁 4. Project Directory Structure

```text
Loan-Approval-App/
│
├── frontend/
│   ├── app.py                 # Streamlit UI code
│   └── requirements.txt       # Frontend dependencies
│
├── backend/
│   ├── main.py                # FastAPI application
│   ├── loan_rf_pipeline.pkl   # Trained ML pipeline
│   ├── requirements.txt       # Backend dependencies
│   └── vercel.json            # Vercel routing configuration
│
├── Loan_Prediction_Model.ipynb # Jupyter Notebook for EDA and Training
└── README.md                  # Project documentation
