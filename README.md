# Professional Diabetes Prediction System

This project transforms a basic Jupyter notebook into a production-ready Machine Learning system. It features a modular structure, automated training, and a RESTful API for real-time predictions.

## Key Enhancements
- **Production Architecture:** Logic separated into training (`train.py`) and serving (`main.py`) scripts.
- **REST API:** Built with **FastAPI**, featuring automatic documentation and data validation using **Pydantic**.
- **Model Persistence:** Uses `joblib` for versioning models and preprocessing scalers.
- **Dependency Management:** standardized with `requirements.txt`.

## Project Structure
```text
Diabetis prediction/
├── main.py                # FastAPI Serving Script
├── train.py               # Model Training & Serialization
├── requirements.txt       # Project Dependencies
├── diabetes-dataset.csv   # PIMA Indians Dataset
├── diabetes_model.pkl     # Trained Model (generated)
└── scaler.pkl             # Fitted Scaler (generated)
```

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
This will process the data, train a Random Forest classifier, and save the model artifacts.
```bash
python train.py
```

### 3. Run the API
```bash
uvicorn main:app --reload
```
The API will be available at `http://localhost:8000`. You can access the interactive Swagger documentation at `http://localhost:8000/docs`.

## API Usage Example
**Endpoint:** `POST /predict`

**Payload:**
```json
{
  "Pregnancies": 6,
  "Glucose": 148,
  "BloodPressure": 72,
  "SkinThickness": 35,
  "Insulin": 0,
  "BMI": 33.6,
  "DiabetesPedigreeFunction": 0.627,
  "Age": 50
}
```

**Response:**
```json
{
  "prediction": "Diabetic",
  "confidence": "89.00%",
  "probabilities": {
    "Non-Diabetic": "11.00%",
    "Diabetic": "89.00%"
  }
}
```
