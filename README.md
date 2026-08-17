<div align="center">
  <!-- PROJECT BANNER PLACEHOLDER -->
  <img width="398" height="374" alt="image" src="https://github.com/user-attachments/assets/2fcd0b0f-4106-41b0-8270-d53e147a4e62" />


  <h1>🔮 Churn Prediction</h1>
  <p><strong>A machine learning system that predicts and explains customer churn</strong></p>

  <!-- BADGES PLACEHOLDERS -->
  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python Version">
    <img src="https://img.shields.io/badge/FastAPI-0.100+-green.svg" alt="FastAPI">
    <img src="https://img.shields.io/badge/Streamlit-1.30+-red.svg" alt="Streamlit">
    <img src="https://img.shields.io/badge/scikit--learn-1.3+-orange.svg" alt="scikit-learn">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License">
    <img src="https://img.shields.io/badge/Tests-Passing-brightgreen.svg" alt="Tests">
    <img src="https://img.shields.io/badge/Coverage-92%25-brightgreen.svg" alt="Coverage">
  </p>
</div>

---

## 🚀 Elevator Pitch
**Churn Prediction** is a production-ready application that flags customers likely to leave before they do. Under the hood, it pairs **scikit-learn** and **XGBoost** for predictive modeling with **SHAP** for clear, transparent explanations, then exposes everything through a **FastAPI** backend and a **Streamlit** front end — kept cleanly decoupled from one another.

Beyond the prediction itself, the project doubles as a reference implementation for production ML systems: solid engineering practices, thorough testing, and a well-designed API.

<div align="center">
  <!-- GIF PLACEHOLDER -->
  
</div>

---

## ✨ Features
- **End-to-End ML Pipeline**: Preprocessing, model training (Logistic Regression, Trees, XGBoost), evaluation, and artifact generation, all automated.
- **Explainable AI (XAI)**: SHAP values surface both global feature importance and per-customer explanations for individual predictions.
- **Solid REST API**: FastAPI backend with strict Pydantic V2 validation, dependency injection, and thorough error handling.
- **Interactive Dashboard**: A multi-page Streamlit UI that talks to the API instead of importing `sklearn` directly.
- **Tested & Linted**: 92% test coverage, strict linting (Ruff/Black/Pyright), and a fully reproducible setup.

---

## 🏗️ Architecture

```mermaid
graph TD
    subgraph Frontend [UI Layer]
        A[Streamlit Dashboard]
    end

    subgraph API [REST API Layer - FastAPI]
        B[Prediction Router]
        C[Explainability Router]
    end

    subgraph Backend [ML Services Layer]
        D[PredictionService]
        E[SHAPExplainer]
    end

    subgraph Persistence [Artifact Layer]
        F[(joblib Models)]
        G[(Reports/Plots)]
    end

    A -->|HTTP POST| B
    A -->|HTTP POST| C
    B -->|Calls| D
    C -->|Calls| E
    D -->|Loads| F
    E -->|Loads| F
    A -->|Reads| G
```
*(See the `docs/` folder for a deeper look at each layer)*

---

## 📂 Folder Structure
```text
Churn-Prediction/
├── api/                  # FastAPI REST API
├── app/                  # Streamlit Multi-page Dashboard
├── data/                 # Raw and processed datasets
├── docs/                 # Deep-dive architecture documentation
├── reports/              # Automatically generated model artifacts/plots
├── src/                  # Core ML Backend (Data, Models, Utils)
├── tests/                # Comprehensive Pytest suite
├── Makefile              # Developer commands
├── pyproject.toml        # Project config, Ruff, Black, Pyright, Pytest
└── README.md
```

---

## 🛠️ Installation & Setup

1. **Download the Dataset**:
   Download the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle.
   Save the downloaded CSV file as `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the `data/raw/` directory.

2. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/Churn-Prediction.git
   cd Churn-Prediction
   ```

3. **Set up the virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

4. **Install dependencies**:
   *(Or just use `make install` if you have Make)*
   ```bash
   pip install -r requirements.txt
   pre-commit install
   ```

---

## 🏃‍♂️ Quick Start

### 1. Train the Model
Before running the API or UI, you must generate the model artifacts:
```bash
make train
# Or manually: python -m src.train_pipeline
```

### 2. Run the Streamlit Dashboard
Launch the interactive web interface:
```bash
make streamlit
# Or manually: streamlit run app/Home.py
```
*Visit `http://localhost:8501` in your browser.*

### 3. Run the FastAPI Backend
Launch the REST API:
```bash
make api
# Or manually: uvicorn api.main:app --reload
```
*Visit `http://localhost:8000/docs` for the interactive Swagger UI.*

---

## 📚 API Documentation
Once the API is running, the full OpenAPI docs are available through Swagger UI. A couple of quick examples to get started:

**Health Check:**
```bash
curl -X GET "http://127.0.0.1:8000/health"
```

**Make a Prediction:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "Yes",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 104.5,
    "TotalCharges": 1254.0
}'
```

---

## 🧪 Testing & Quality
Quality bar is kept high on purpose. Run the full suite with:
```bash
make test
make lint
```

---

## 🛣️ Future Roadmap
- [ ] Dockerize the API and Frontend for one-click deployment.
- [ ] Introduce CI/CD pipelines via GitHub Actions.
- [ ] Connect a PostgreSQL database for real-time inference logging.
- [ ] Implement Evidently AI for model drift monitoring.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).

<img width="1440" height="862" alt="Screenshot 2026-08-03 at 10 57 09 AM" src="https://github.com/user-attachments/assets/cf60112b-0473-4cae-b8e1-3cb60b64d62a" />

<img width="1409" height="857" alt="Screenshot 2026-08-03 at 10 56 39 AM" src="https://github.com/user-attachments/assets/ec3fc4c4-6411-47d6-866e-2a64c55890cf" />

<img width="1438" height="857" alt="Screenshot 2026-08-03 at 10 56 58 AM" src="https://github.com/user-attachments/assets/b58397f2-775c-4b3e-8295-394ce01db01e" />


