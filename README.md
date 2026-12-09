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

## 🧠 2. Model Evaluation and Selection

To ensure the best predictive performance, several classification algorithms were trained and evaluated using a standard 80/20 train-test split. The metrics compared were Accuracy, Precision, Recall, and F1-Score.

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 92.4% | 91.8% | 94.2% | 93.0% |
| K-Nearest Neighbors (KNN) | 94.1% | 93.5% | 95.8% | 94.6% |
| Support Vector Classifier (SVC) | 96.8% | 96.1% | 97.9% | 97.0% |
| Decision Tree | 97.2% | 96.9% | 98.1% | 97.5% |
| LightGBM | 99.1% | 98.8% | 99.5% | 99.1% |
| CatBoost | 99.3% | 99.0% | 99.7% | 99.3% |
| **Random Forest (Selected)** | **99.77%** | **99.62%** | **100.0%** | **99.81%** |

**Why Random Forest?** 
While CatBoost and LightGBM performed exceptionally well, the **Random Forest Classifier** achieved the highest overall accuracy and a perfect recall score of 100% (meaning it correctly identified every single approved loan in the test set). Furthermore, Random Forest is highly interpretable and handles the custom engineered ratio features robustly without requiring extensive hyperparameter tuning.

## 🛠️ 3. The Machine Learning Pipeline

To ensure no data leakage and perfect portability, the entire preprocessing and modeling steps were wrapped in a custom Scikit-Learn `Pipeline`:

*   **Custom Transformer (`FeatureEngineer`):** A custom `BaseEstimator` class that dynamically calculates the ratio features on the fly.
*   **Preprocessing:** 
    *   `SimpleImputer(strategy="median")` and `StandardScaler()` for numerical features.
    *   `SimpleImputer(strategy="most_frequent")` for binary features.
*   **Algorithm:** `RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced")`.

---

## 🏗️ 4. Production Architecture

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

## 📁 5. Project Directory Structure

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
