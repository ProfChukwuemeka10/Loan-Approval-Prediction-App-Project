# Loan Approval Prediction — Render Deployment Pack

## Project layout

Keep the backend and frontend as separate services:

```text
loan-approval-project/
├── backend/
│   ├── main.py
│   ├── loan_rf_pipeline.pkl
│   └── requirements.txt
└── frontend/
    ├── app.py
    └── requirements.txt
```

The trained model file is not modified. Copy the original `loan_rf_pipeline.pkl`
into the `backend/` directory.

## Why the dependencies are separated

- Backend: FastAPI, Uvicorn, scikit-learn, joblib, NumPy and pandas.
- Frontend: Streamlit and requests only.

The Streamlit interface does not import or run scikit-learn, so it does not
need the model-serving dependencies. This avoids installing the heavier ML
stack in the frontend service.

The saved pipeline metadata identifies scikit-learn version `1.9.1`; therefore
the backend requirements preserve that exact version. Do not change this pin
without testing the serialized model in the new environment.

## Deploy the backend on Render

Create a new **Web Service** connected to the GitHub repository.

- Root Directory: `backend`
- Runtime: Python
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Health Check Path: `/health`

The backend directory must contain `loan_rf_pipeline.pkl`.

After deployment, test:
- `https://YOUR-BACKEND.onrender.com/`
- `https://YOUR-BACKEND.onrender.com/health`
- `https://YOUR-BACKEND.onrender.com/docs`

## Deploy the frontend on Render

Create a second **Web Service** from the same GitHub repository.

- Root Directory: `frontend`
- Runtime: Python
- Build Command: `pip install -r requirements.txt`
- Start Command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`

Add an environment variable:

- Key: `API_URL`
- Value: `https://YOUR-BACKEND.onrender.com`

Use the backend's base URL only; do not add `/predict`.

## Important implementation notes

1. The backend loads the model lazily on the first prediction.
2. The backend uses `joblib.load`; `joblib` is included in its requirements.
3. The endpoint now calls `get_model()` before prediction. The original uploaded
   backend referenced `model` without defining it in the endpoint.
4. The original backend imported `pickle` but called `joblib.load`, without
   importing `joblib`.
5. The saved pipeline contains a custom `FeatureEngineer` transformer. The
   class is defined in `main.py` and registered under `__main__` to support the
   existing pickle reference.
6. The frontend does not require scikit-learn.
7. If the Render service has a cold start, the first request can take longer.
8. The model is a prototype. Evaluate predictive performance, calibration,
   subgroup fairness, data leakage, explainability and applicable lending
   requirements before any real-world credit use.

## Local test

Backend terminal:

```bash
cd backend
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
uvicorn main:app --reload
```

Frontend terminal:

```bash
cd frontend
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
# Set API_URL to http://127.0.0.1:8000 before starting:
streamlit run app.py
```

## Important limitation

The original training notebook and the exact training environment were not
included in the supplied files. The serialized pipeline reports scikit-learn
`1.9.1`, but NumPy, pandas and Python versions used during training could not
be independently confirmed. Verify the new environment with an actual model
load and test prediction before treating deployment as complete.
