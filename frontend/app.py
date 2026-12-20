import os

import requests
import streamlit as st

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
)


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
PREDICT_URL = f"{API_URL}/predict"

st.title("🏦 Loan Approval Predictor")
st.caption(
    "Research/prototype application. This model output is not a credit "
    "decision or a substitute for a lender's independent assessment."
)
st.write(
    "Enter the applicant's financial details to obtain the model's "
    "predicted loan classification."
)

with st.form("loan_form"):
    st.subheader("Applicant Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        no_of_dependents = st.number_input(
            "Number of Dependents", min_value=0, max_value=20, value=0
        )
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed?", ["No", "Yes"])
        loan_term = st.number_input(
            "Loan Term (Years)", min_value=1, max_value=50, value=10
        )
        cibil_score = st.number_input(
            "CIBIL Score", min_value=300, max_value=900, value=750
        )

    with col2:
        income_annum = st.number_input(
            "Annual Income", min_value=0.0, value=5_000_000.0, step=100_000.0
        )
        loan_amount = st.number_input(
            "Loan Amount Requested", min_value=0.0,
            value=15_000_000.0, step=100_000.0
        )
        bank_asset_value = st.number_input(
            "Bank Asset Value", min_value=0.0,
            value=1_000_000.0, step=100_000.0
        )

    with col3:
        residential_assets_value = st.number_input(
            "Residential Asset Value", min_value=0.0,
            value=5_000_000.0, step=100_000.0
        )
        commercial_assets_value = st.number_input(
            "Commercial Asset Value", min_value=0.0,
            value=2_000_000.0, step=100_000.0
        )
        luxury_assets_value = st.number_input(
            "Luxury Asset Value", min_value=0.0,
            value=1_000_000.0, step=100_000.0
        )

    submitted = st.form_submit_button("Predict Loan Status", type="primary")

if submitted:
    payload = {
        "no_of_dependents": int(no_of_dependents),
        "education": education,
        "self_employed": self_employed,
        "income_annum": float(income_annum),
        "loan_amount": float(loan_amount),
        "loan_term": int(loan_term),
        "cibil_score": int(cibil_score),
        "residential_assets_value": float(residential_assets_value),
        "commercial_assets_value": float(commercial_assets_value),
        "luxury_assets_value": float(luxury_assets_value),
        "bank_asset_value": float(bank_asset_value),
    }

    with st.spinner("Sending applicant information to the prediction API..."):
        try:
            response = requests.post(
                PREDICT_URL, json=payload, timeout=60
            )
            response.raise_for_status()
            result = response.json()

            st.subheader("Prediction Result")
            if result["label"] == "Approved":
                st.success("Model prediction: LOAN APPROVED")
            else:
                st.error("Model prediction: LOAN REJECTED")

            st.metric(
                "Model-estimated approval probability",
                f"{result['confidence'] * 100:.2f}%",
            )
            st.caption(
                "This is the model's estimated probability for the Approved "
                "class, not a guarantee or an explanation of the decision."
            )

        except requests.exceptions.Timeout:
            st.error(
                "The API did not respond within 60 seconds. On a free hosting "
                "plan, the backend may be waking from inactivity. Please retry."
            )
        except requests.exceptions.ConnectionError:
            st.error(
                f"Could not connect to {API_URL}. Check the API_URL setting "
                "and confirm that the backend service is live."
            )
        except requests.exceptions.HTTPError as exc:
            st.error(f"API returned an error: {exc.response.text}")
        except Exception as exc:
            st.error(f"Unexpected application error: {exc}")
