# 🏦 Loan Approval Prediction System

An end-to-end Machine Learning application that predicts loan approval outcomes using a trained Random Forest classification pipeline. The project combines data preprocessing, feature engineering, model development, REST API development, and cloud deployment to provide an interactive loan prediction application.

<p align="center">
  <a href="https://loan-approval-prediction-app-project.streamlit.app/">
    <strong>🚀 Launch the Live Application</strong>
  </a>
  |
  <a href="https://loan-approval-prediction-app-project.onrender.com/docs">
    <strong>📚 Explore the API Documentation</strong>
  </a>
</p>

---

## 📌 Project Overview

Loan approval is an important decision-making process in financial institutions. It involves evaluating applicants based on several financial, demographic, employment, and credit-related characteristics.

This project applies supervised machine learning to predict whether a loan application is likely to be approved or rejected based on historical loan application data.

The project follows an end-to-end machine learning workflow, beginning with data preparation and exploratory analysis, progressing through feature engineering and model development, and culminating in the deployment of the trained model as a web-based prediction service.

The application uses a **Random Forest Classifier** implemented within a Scikit-learn pipeline. A FastAPI backend handles prediction requests, while a Streamlit frontend provides an interactive interface for submitting loan application information and viewing prediction results.

### 🎯 Project Objectives

The major objectives are to:

- Develop a machine learning classification model for predicting loan approval outcomes.
- Perform data preprocessing and exploratory data analysis.
- Engineer additional features to capture relevant relationships among applicants' financial characteristics.
- Build a reproducible preprocessing and prediction pipeline.
- Integrate the trained model into a RESTful API using FastAPI.
- Develop an interactive web application using Streamlit.
- Deploy the backend and frontend independently using cloud hosting platforms.

---

## 🌐 Live Application and API

| Component | Platform | Link |
|---|---|---|
| Interactive frontend | Streamlit Community Cloud | [Open Application](https://loan-approval-prediction-app-project.streamlit.app/) |
| Backend API | Render | [Open API](https://loan-approval-prediction-app-project.onrender.com/) |
| API documentation | FastAPI / Swagger UI | [Explore API Documentation](https://loan-approval-prediction-app-project.onrender.com/docs) |
| API health check | Render | [Check API Health](https://loan-approval-prediction-app-project.onrender.com/health) |

---

## ✨ Key Features

### 1. Machine Learning and Predictive Analytics
- Random Forest classification model.
- Integrated feature engineering and preprocessing pipeline.
- Automated loan approval prediction.
- Prediction confidence score.
- Consistent preprocessing between model development and deployment.

### 2. Applicant Information Processing

The application accepts relevant information about loan applicants, including:

- Number of dependents.
- Educational qualification.
- Self-employment status.
- Annual income.
- Loan amount.
- Loan repayment term.
- CIBIL credit score.
- Residential asset value.
- Commercial asset value.
- Luxury asset value.
- Bank asset value.

### 3. Interactive Prediction Interface
- User-friendly Streamlit application.
- Structured input fields for loan application information.
- Input validation.
- Real-time communication with the backend API.
- Clear presentation of approved or rejected predictions.
- Display of the model's prediction confidence.

### 4. REST API Integration
- FastAPI-powered prediction service.
- JSON-based request and response handling.
- API health monitoring.
- Automatic interactive API documentation through Swagger UI.

---

## 🧠 Machine Learning Workflow

The project follows a structured machine learning development process.

```text
Historical Loan Application Dataset
              |
              v
       Data Understanding
              |
              v
 Exploratory Data Analysis (EDA)
              |
              v
       Data Preprocessing
              |
              v
       Feature Engineering
              |
              v
       Train-Test Preparation
              |
              v
     Machine Learning Pipeline
              |
              v
     Random Forest Classifier
              |
              v
       Model Evaluation
              |
              v
       Model Serialization
              |
              v
       FastAPI Backend
              |
              v
      Streamlit Frontend
              |
              v
       Cloud Deployment
```

### 1. Data Preprocessing

Data preprocessing prepares the dataset for machine learning by ensuring that the variables are appropriately represented and that missing or inconsistent observations are handled.

The preprocessing pipeline incorporates:

- Handling of missing numerical values.
- Numerical feature scaling using StandardScaler.
- Appropriate encoding of categorical variables.
- Treatment of invalid negative residential asset values.
- Consistent transformation of input features.

### 2. Feature Engineering

Feature engineering was incorporated to derive additional financial indicators from the original variables.

The custom `FeatureEngineer` transformer generates the following features:

| Engineered Feature | Description |
|---|---|
| `total_assets` | Sum of the applicant's asset values. |
| `loan_to_income` | Ratio of loan amount to annual income. |
| `loan_to_assets` | Ratio of loan amount to total assets. |
| `assets_to_income` | Ratio of total assets to annual income. |
| `liquid_to_assets` | Ratio of bank assets to total assets. |
| `loan_per_year` | Loan amount divided by the loan term. |
| `loan_per_year_to_income` | Annualized loan amount relative to annual income. |

These engineered variables provide additional representations of the applicant's financial position and loan obligations.

The feature engineering process is implemented as a custom Scikit-learn transformer, allowing the same transformations to be applied during both model development and production prediction.

### 3. Model Development

The project uses a Random Forest Classifier, an ensemble learning algorithm that combines predictions from multiple decision trees to perform classification.

The model is incorporated into a Scikit-learn Pipeline consisting of:

1. Custom feature engineering.
2. Column-based preprocessing.
3. Random Forest classification.

The principal classifier configuration includes:

| Parameter | Configuration |
|---|---:|
| Algorithm | Random Forest Classifier |
| Number of estimators | 300 |
| Minimum samples per leaf | 2 |
| Class weighting | Balanced |
| Random state | 42 |
| Parallel processing | All available cores (`n_jobs=-1`) |

The `class_weight="balanced"` configuration helps account for differences in the representation of the target classes during model training.

### 4. Model Serialization

After model development, the trained pipeline is serialized using Python's Pickle module.

The saved model artifact is:

```text
backend/loan_rf_pipeline.pkl
```

The complete pipeline is saved rather than only the classifier. This preserves the feature engineering and preprocessing transformations required to generate predictions from new applicant information.

---

## 🛠️ Technologies and Libraries

The project uses Python and several open-source libraries for data analysis, machine learning, API development, and application deployment.

| Technology / Library | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis and statistical visualization |
| Scikit-learn | Preprocessing, feature engineering, machine learning, and pipelines |
| Pickle | Model serialization |
| FastAPI | Backend API development |
| Uvicorn | ASGI server |
| Pydantic | Request validation and data schemas |
| Streamlit | Interactive frontend development |
| Requests | HTTP communication between frontend and backend |
| Git and GitHub | Version control and source-code management |
| Render | Backend cloud deployment |
| Streamlit Community Cloud | Frontend cloud deployment |

---

## 🏗️ System Architecture

The application adopts a decoupled frontend-backend architecture.

```text
        USER
          |
          v
  STREAMLIT FRONTEND
          |
          | HTTP POST /predict
          | JSON application data
          v
     FASTAPI BACKEND
          |
          v
   FEATURE ENGINEERING
          |
          v
     PREPROCESSING
          |
          v
 RANDOM FOREST PIPELINE
          |
          v
   PREDICTION OUTPUT
          |
          v
     JSON RESPONSE
          |
          v
  STREAMLIT FRONTEND
          |
          v
  DISPLAY PREDICTION
```

### Frontend: Streamlit

The frontend provides the interface through which users enter applicant information and submit prediction requests.

It communicates with the backend through HTTP requests and presents the returned prediction, approval status, and confidence score.

### Backend: FastAPI

The backend receives application data, validates the request, loads the trained machine learning pipeline, processes the input, and returns the prediction in JSON format.

This separation allows the frontend and backend to be maintained and deployed independently.

---

## 📂 Project Structure

```text
Loan-Approval-Prediction-App-Project/
│
├── backend/
│   ├── main.py
│   ├── loan_rf_pipeline.pkl
│   ├── requirements.txt
│   ├── diagnose.ipynb
│   └── diagnose_model.py
│
├── frontend/
│   ├── app.py
│   └── requirements.txt
│
├── .gitignore
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `backend/main.py` | FastAPI application, custom feature engineering transformer, request validation, and prediction endpoints. |
| `backend/loan_rf_pipeline.pkl` | Serialized trained Random Forest pipeline. |
| `backend/requirements.txt` | Backend Python dependencies. |
| `backend/diagnose.ipynb` | Backend/model diagnostic notebook. |
| `backend/diagnose_model.py` | Model diagnostic script. |
| `frontend/app.py` | Streamlit application and frontend-backend integration. |
| `frontend/requirements.txt` | Frontend Python dependencies. |
| `.gitignore` | Specifies files and directories excluded from Git tracking. |

---

## ⚙️ Local Installation and Setup

The following instructions explain how to run the application locally on a Windows computer.

### Prerequisites

Ensure that the following are installed:

- Python.
- Git.
- Visual Studio Code or another Python development environment.


## 🔮 Future Improvements

Potential areas for further development include:

- Additional model comparison and hyperparameter optimization.
- More extensive model evaluation using precision, recall, F1-score, ROC-AUC, and confusion matrices.
- Model explainability using SHAP or other interpretation techniques.
- Improved monitoring of prediction performance.
- Automated model retraining and version management.
- More extensive API testing and input validation.
- Model fairness assessment across relevant applicant groups.
- Containerization using Docker.
- Continuous integration and continuous deployment (CI/CD).

---

## ⚠️ Disclaimer

This application is an educational and machine learning demonstration project. Its predictions are generated from a trained model and should not be treated as actual financial approval decisions.

A real lending institution should combine predictive modelling with appropriate credit policies, regulatory requirements, fairness assessments, human oversight, and independent validation before using such a system in operational lending decisions.

---

## 👨‍💻 Author

**Kalu Chukwuemeka Arua**

Researcher | Data Scientist/ML Engineer | Python and R Programmer

**Areas of Interest:**
- Machine Learning and Artificial Intelligence
- Data Science and Predictive Analytics
- Statistical Modelling
- Financial Analytics
- Machine Learning Engineering

**GitHub:** [ProfChukwuemeka10](https://github.com/ProfChukwuemeka10)

**Project Repository:** [Loan Approval Prediction App](https://github.com/ProfChukwuemeka10/Loan-Approval-Prediction-App-Project)

---

## ⭐ Acknowledgement

This project demonstrates the practical integration of statistical learning, machine learning engineering, backend API development, frontend application development, and cloud deployment into a single end-to-end predictive application.

If you find this project useful, feel free to explore the repository and share your feedback.
