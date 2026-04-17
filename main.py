from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

# Define the prediction input schema
class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

app = FastAPI(title="Diabetes Prediction API", description="A professional ML API for diabetes diagnosis prediction")

# Load model and scaler at startup
model_path = 'diabetes_model.pkl'
scaler_path = 'scaler.pkl'

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    raise RuntimeError("Model files not found. Please run 'train.py' first.")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

@app.get("/")
def home():
    return {"message": "Welcome to the Diabetes Prediction API. Use /docs for documentation."}

@app.post("/predict")
def predict(input_data: DiabetesInput):
    try:
        # Convert input data to array
        data = np.array([[
            input_data.Pregnancies,
            input_data.Glucose,
            input_data.BloodPressure,
            input_data.SkinThickness,
            input_data.Insulin,
            input_data.BMI,
            input_data.DiabetesPedigreeFunction,
            input_data.Age
        ]])

        # Scale data
        data_scaled = scaler.transform(data)

        # Make prediction
        prediction = model.predict(data_scaled)[0]
        probability = model.predict_proba(data_scaled)[0].tolist()

        return {
            "prediction": "Diabetic" if int(prediction) == 1 else "Non-Diabetic",
            "confidence": f"{max(probability) * 100:.2f}%",
            "probabilities": {
                "Non-Diabetic": f"{probability[0] * 100:.2f}%",
                "Diabetic": f"{probability[1] * 100:.2f}%"
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
