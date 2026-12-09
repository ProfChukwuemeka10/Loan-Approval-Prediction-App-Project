import os
import requests
import streamlit as st

# --- 1. Page Config ---
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide"
)
API_URL = https://loan-approval-prediction-app-projec.vercel.app/

# Load API URL from environment variables (local) or Streamlit secrets (cloud)
API_URL = os.getenv("API_URL")

try:
    if "API_URL" in st.secrets:
        API_URL = st.secrets["API_URL"]
except Exception:
    pass

if not API_URL:
    st.error("API_URL is not configured. Please check your .env file or Streamlit secrets.")
    st.stop()

PREDICT_URL = f"{API_URL.rstrip('/')}/predict"

st.title("🏦 Loan Approval Predictor")
st.write("Enter the applicant's financial details below to predict if their loan will be **Approved** or **Rejected**.")

# --- 3. The Form (Using Columns for a clean layout) ---
with st.form("loan_form"):
    st.subheader("Applicant Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed?", ["No", "Yes"])
        loan_term = st.number_input("Loan Term (Years)", min_value=1, max_value=50, value=10)
        cibil_score = st.number_input("CIBIL Score", min_value=300, max_value=900, value=750)

    with col2:
        income_annum = st.number_input("Annual Income ($)", min_value=0.0, value=5000000.0, step=100000.0)
        loan_amount = st.number_input("Loan Amount Requested ($)", min_value=0.0, value=15000000.0, step=100000.0)
        bank_asset_value = st.number_input("Bank Asset Value ($)", min_value=0.0, value=1000000.0, step=100000.0)

    with col3:
        residential_assets_value = st.number_input("Residential Asset Value ($)", min_value=0.0, value=5000000.0, step=100000.0)
        commercial_assets_value = st.number_input("Commercial Asset Value ($)", min_value=0.0, value=2000000.0, step=100000.0)
        luxury_assets_value = st.number_input("Luxury Asset Value ($)", min_value=0.0, value=1000000.0, step=100000.0)

    submitted = st.form_submit_button("Predict Loan Status")

# --- 4. Handle Submission ---
if submitted:
    with st.spinner("Analyzing financial profile..."):
        payload = {
            "no_of_dependents": no_of_dependents,
            "education": education,
            "self_employed": self_employed,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets_value,
            "commercial_assets_value": commercial_assets_value,
            "luxury_assets_value": luxury_assets_value,
            "bank_asset_value": bank_asset_value
        }

        try:
            response = requests.post(PREDICT_URL, json=payload, timeout=15)
            response.raise_for_status()
            result = response.json()
            
            st.subheader("Prediction Result")
            st.divider()
            
            if result["label"] == "Approved":
                st.success(f"✅ **LOAN APPROVED**")
                st.write(f"The model predicts this loan will be approved with **{result['confidence'] * 100:.2f}%** confidence.")
            else:
                st.error(f"❌ **LOAN REJECTED**")
                st.write(f"The model predicts this loan will be rejected with **{(1 - result['confidence']) * 100:.2f}%** confidence.")
                
        except requests.exceptions.ConnectionError:
            st.error(f"Could not connect to the backend API at {PREDICT_URL}. Is it running?")
        except requests.exceptions.HTTPError as e:
            st.error(f"API Error: {e.response.text}")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")