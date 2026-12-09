import streamlit as st
import requests

# If running locally, use localhost. If on cloud, use Vercel URL.
try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = "https://loan-approval-prediction-app-projec.vercel.app"

PREDICT_URL = f"{API_URL.rstrip('/')}/predict"