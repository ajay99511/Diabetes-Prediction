# 🩺 Top 1% Diabetes Prediction & Explainable AI (XAI) API

An advanced, production-grade Machine Learning pipeline for diabetes diagnosis prediction using the PIMA Indians Diabetes Dataset. This project leverages state-of-the-art Gradient Boosting (XGBoost), Bayesian Optimization (Optuna), and Model Explainability (SHAP) to provide transparent, high-recall medical diagnoses.

---

## 🚀 Project Highlights (April 2026)

*   **Model Performance:** **83%+ ROC-AUC** and **77%+ Recall**. In medical diagnosis, maximizing Recall is crucial to minimize dangerous False Negatives.
*   **Explainable AI (XAI):** Every prediction is accompanied by medical reasoning. The API uses **SHAP (SHapley Additive exPlanations)** to identify the top 3 physiological factors driving each diagnosis.
*   **Advanced Data Pipeline:**
    *   **Biological Imputation:** Intelligent **KNNImputer** handles physiologically impossible `0` values (e.g., BMI, Blood Pressure) by predicting them based on similar patient profiles.
    *   **Feature Engineering:** Includes medical indicators like `Insulin_to_Glucose_Ratio` and WHO-standardized `BMI_Category`.
    *   **SMOTE (Synthetic Minority Over-sampling):** Corrects class imbalance to ensure the model doesn't overlook diabetic cases.
*   **Hyperparameter Tuning:** Automated Bayesian search using **Optuna** over 20-100 trials to find the mathematically optimal XGBoost parameters.
*   **API Layer:** A modern, high-performance **FastAPI** interface with full **Pydantic** data validation.

---

## 🛠️ Tech Stack

*   **Machine Learning:** XGBoost, Scikit-Learn, Imbalanced-Learn
*   **Optimization:** Optuna (Bayesian Optimization)
*   **Explainability:** SHAP (TreeExplainer)
*   **Backend:** FastAPI, Uvicorn, Pydantic
*   **Data Handling:** Pandas, NumPy, KNNImputer, StandardScaler

---

## 📁 Project Structure

```text
Db_pred/
├── main.py                # Production FastAPI Application (Inference + SHAP)
├── train.py               # Advanced Training Pipeline (Optuna + Pipeline Export)
├── diabetes_model.pkl      # Serialized Production Pipeline & Explainer
├── diabetes-dataset.csv   # PIMA Indians Diabetes Dataset
├── requirements.txt       # Production Dependencies
└── Dockerfile             # Containerization for Cloud Deployment
```

---

## 🚀 Quick Start

### 1. Environment Setup
```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Retrain the Advanced Model
```powershell
python train.py
```

### 3. Start the Medical API
```powershell
python main.py
```
Open **`http://localhost:8000/docs`** to access the interactive Swagger UI and test predictions.

---

## 🐳 Docker Deployment

Package and deploy this medical API to any cloud provider in seconds:

```bash
# Build the image
docker build -t diabetes-prediction-xai .

# Run the container
docker run -p 8000:8000 diabetes-prediction-xai
```

---

## 🧪 Example API Response (With Medical Reasoning)

```json
{
  "prediction": "Diabetic",
  "confidence": "89.42%",
  "medical_analysis": {
    "risk_probability": "89.42%",
    "health_status": "Diabetic",
    "primary_drivers": [
      "Glucose (increased the risk probability)",
      "BMI (increased the risk probability)",
      "Age (increased the risk probability)"
    ]
  }
}
```

---

## 📈 Roadmap (Phase 5+)
- [ ] Integrate **MLflow** for experiment tracking.
- [ ] Build a **Streamlit** interactive dashboard for clinical use.
- [ ] Implement **MIMIC-IV** dataset integration for cross-domain validation.

---
*Developed for Excellence in Medical ML Infrastructure.*
