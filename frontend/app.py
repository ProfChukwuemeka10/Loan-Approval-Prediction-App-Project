
import os
import requests
import streamlit as st


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
)

# Internal backend configuration.
# This is deliberately not displayed in the application.
API_URL = os.getenv(
    "API_URL",
    "https://loan-approval-prediction-app-project.onrender.com"
).rstrip("/")

PREDICT_URL = f"{API_URL}/predict"
HEALTH_URL = f"{API_URL}/health"

REQUEST_TIMEOUT = 60


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def check_backend_health():
    """
    Check whether the FastAPI backend is accessible
    and whether the trained model is loaded.
    """

    try:
        response = requests.get(
            HEALTH_URL,
            timeout=10
        )

        response.raise_for_status()
        health_data = response.json()

        # Support either health-response format:
        # {"status": "ok", "model_loaded": true}
        # {"model_loaded": true, ...}

        model_loaded = health_data.get("model_loaded", False)
        status_ok = health_data.get("status") == "ok"

        if status_ok or model_loaded is True:
            return True, "Backend connected. Model loaded."

        return False, "Backend is responding, but model status is unconfirmed."

    except requests.exceptions.Timeout:
        return False, "Backend health check timed out."

    except requests.exceptions.ConnectionError:
        return False, "Backend connection unavailable."

    except requests.exceptions.HTTPError:
        return False, "Backend returned an HTTP error."

    except (requests.exceptions.RequestException, ValueError):
        return False, "Unable to verify backend status."


def validate_prediction_response(result):
    """
    Validate the response received from FastAPI.
    """

    if not isinstance(result, dict):
        raise ValueError(
            "The backend returned an invalid response format."
        )

    required_fields = ["prediction", "label", "confidence"]

    missing_fields = [
        field for field in required_fields
        if field not in result
    ]

    if missing_fields:
        raise ValueError(
            f"Missing response fields: {', '.join(missing_fields)}"
        )

    label = result["label"]

    if label not in ["Approved", "Rejected"]:
        raise ValueError(
            "The backend returned an unexpected prediction label."
        )

    confidence = float(result["confidence"])

    if not 0 <= confidence <= 1:
        raise ValueError(
            "The returned confidence value is outside the expected range."
        )

    prediction = int(result["prediction"])

    if prediction not in [0, 1]:
        raise ValueError(
            "The returned prediction class is invalid."
        )

    return prediction, label, confidence


# ============================================================
# 3. APPLICATION HEADER
# ============================================================

st.title("🏦 Loan Approval Predictor")

st.caption(
    "Research/prototype application. This model output is not a "
    "credit decision or a substitute for a lender's independent assessment."
)

st.write(
    "Enter the applicant's financial details to obtain the model's "
    "predicted loan classification."
)


# ============================================================
# 4. BACKEND CONNECTION STATUS
# ============================================================

with st.sidebar:

    st.subheader("System Status")

    backend_connected, health_message = check_backend_health()

    if backend_connected:
        st.success(health_message)
    else:
        st.error(health_message)

    if st.button("Refresh Connection Status", use_container_width=True):
        st.rerun()


# ============================================================
# 5. APPLICANT INFORMATION FORM
# ============================================================

with st.form("loan_form"):

    st.subheader("Applicant Information")

    col1, col2, col3 = st.columns(3)

    # --------------------------------------------------------
    # COLUMN 1
    # --------------------------------------------------------

    with col1:

        no_of_dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=20,
            value=0,
            step=1,
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"],
        )

        self_employed = st.selectbox(
            "Self Employed?",
            ["No", "Yes"],
        )

        loan_term = st.number_input(
            "Loan Term (Years)",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
        )

        cibil_score = st.number_input(
            "CIBIL Score",
            min_value=300,
            max_value=900,
            value=750,
            step=1,
        )

    # --------------------------------------------------------
    # COLUMN 2
    # --------------------------------------------------------

    with col2:

        income_annum = st.number_input(
            "Annual Income",
            min_value=0.0,
            value=5_000_000.0,
            step=100_000.0,
            format="%.2f",
        )

        loan_amount = st.number_input(
            "Loan Amount Requested",
            min_value=0.0,
            value=15_000_000.0,
            step=100_000.0,
            format="%.2f",
        )

        bank_asset_value = st.number_input(
            "Bank Asset Value",
            min_value=0.0,
            value=1_000_000.0,
            step=100_000.0,
            format="%.2f",
        )

    # --------------------------------------------------------
    # COLUMN 3
    # --------------------------------------------------------

    with col3:

        residential_assets_value = st.number_input(
            "Residential Asset Value",
            min_value=0.0,
            value=5_000_000.0,
            step=100_000.0,
            format="%.2f",
        )

        commercial_assets_value = st.number_input(
            "Commercial Asset Value",
            min_value=0.0,
            value=2_000_000.0,
            step=100_000.0,
            format="%.2f",
        )

        luxury_assets_value = st.number_input(
            "Luxury Asset Value",
            min_value=0.0,
            value=1_000_000.0,
            step=100_000.0,
            format="%.2f",
        )

    submitted = st.form_submit_button(
        "Predict Loan Status",
        type="primary",
        use_container_width=True,
    )


# ============================================================
# 6. PREPARE INPUT AND CALL THE FASTAPI BACKEND
# ============================================================

if submitted:

    # --------------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------------

    if income_annum <= 0:

        st.error(
            "Annual income must be greater than zero "
            "to generate a valid prediction."
        )

    elif (
        residential_assets_value
        + commercial_assets_value
        + luxury_assets_value
        + bank_asset_value
    ) <= 0:

        st.error(
            "The combined asset value must be greater than zero "
            "to generate a valid prediction."
        )

    else:

        # ----------------------------------------------------
        # CONSTRUCT API PAYLOAD
        # ----------------------------------------------------

        payload = {
            "no_of_dependents": int(no_of_dependents),
            "education": education,
            "self_employed": self_employed,
            "income_annum": float(income_annum),
            "loan_amount": float(loan_amount),
            "loan_term": int(loan_term),
            "cibil_score": int(cibil_score),
            "residential_assets_value": float(
                residential_assets_value
            ),
            "commercial_assets_value": float(
                commercial_assets_value
            ),
            "luxury_assets_value": float(
                luxury_assets_value
            ),
            "bank_asset_value": float(bank_asset_value),
        }

        # ----------------------------------------------------
        # SEND REQUEST TO FASTAPI
        # ----------------------------------------------------

        with st.spinner(
            "Sending applicant information to the prediction API..."
        ):

            try:

                response = requests.post(
                    PREDICT_URL,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )

                response.raise_for_status()

                result = response.json()

                prediction, label, confidence = (
                    validate_prediction_response(result)
                )

                # ------------------------------------------------
                # DISPLAY PREDICTION
                # ------------------------------------------------

                st.divider()

                st.subheader("Prediction Result")

                if label == "Approved":

                    st.success(
                        "Model prediction: LOAN APPROVED"
                    )

                else:

                    st.error(
                        "Model prediction: LOAN REJECTED"
                    )

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        "Predicted Classification",
                        label,
                    )

                with result_col2:

                    st.metric(
                        "Model Confidence",
                        f"{confidence * 100:.2f}%",
                    )

                st.progress(confidence)

                st.caption(
                    "Model confidence represents the probability "
                    "assigned to the predicted class. It is not "
                    "a guarantee of loan approval or rejection."
                )

            # ----------------------------------------------------
            # ERROR HANDLING
            # ----------------------------------------------------

            except requests.exceptions.Timeout:

                st.error(
                    "The API did not respond within 60 seconds. "
                    "Confirm that the backend is running and retry."
                )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Could not connect to the prediction API. "
                    "Confirm that the FastAPI backend is running."
                )

            except requests.exceptions.HTTPError as exc:

                try:

                    error_data = exc.response.json()

                    error_detail = error_data.get(
                        "detail",
                        "The backend returned an HTTP error."
                    )

                except (ValueError, AttributeError):

                    error_detail = exc.response.text

                st.error(
                    f"Prediction API error: {error_detail}"
                )

            except requests.exceptions.RequestException as exc:

                st.error(
                    f"Request failed: {str(exc)}"
                )

            except (ValueError, TypeError, KeyError) as exc:

                st.error(
                    f"Invalid prediction response: {str(exc)}"
                )

            except Exception as exc:

                st.error(
                    f"Unexpected application error: {str(exc)}"
                )


# ============================================================
# 7. APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "Loan Approval Prediction System | "
    "Machine Learning Research Prototype"
)
