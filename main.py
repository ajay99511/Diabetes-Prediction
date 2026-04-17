from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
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

app = FastAPI(title="Top 1% Diabetes Prediction API", description="Advanced medical ML API with feature engineering and ensemble modeling")

# Load the production pipeline at startup
model_path = 'diabetes_model.pkl'

if not os.path.exists(model_path):
    raise RuntimeError("Model pipeline not found. Please run 'train.py' first.")

# This pipeline now includes Imputer, Scaler, and the XGBoost Model
pipeline = joblib.load(model_path)

def feature_engineering_single(data_dict):
    """Replicates the training feature engineering for a single API request."""
    # Convert to DataFrame
    df = pd.DataFrame([data_dict])
    
    # Handle missing physiological values (zeros to NaN)
    # The pipeline's imputer expects NaNs
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_with_zeros:
        if df[col][0] == 0:
            df[col] = np.nan
            
    # Biological ratios
    df['Insulin_Glucose_Ratio'] = df['Insulin'] / (df['Glucose'] + 1e-5)
    df['BMI_Age_Product'] = df['BMI'] * df['Age']
    
    # WHO BMI Categories
    df['Is_Obese'] = (df['BMI'] >= 30).astype(int)
    
    # Blood Pressure Category
    df['High_BP'] = (df['BloodPressure'] >= 80).astype(int)
    
    return df

@app.get("/")
def home():
    return {"message": "Welcome to the Advanced Diabetes Prediction API. Use /docs for documentation."}

@app.post("/predict")
def predict(input_data: DiabetesInput):
    try:
        # Convert input to dictionary
        data_dict = input_data.dict()
        
        # Apply Feature Engineering
        features_df = feature_engineering_single(data_dict)

        # Make prediction using the pipeline (handles Imputation, Scaling, and XGBoost)
        prediction = pipeline.predict(features_df)[0]
        probability = pipeline.predict_proba(features_df)[0].tolist()

        return {
            "prediction": "Diabetic" if int(prediction) == 1 else "Non-Diabetic",
            "confidence": f"{max(probability) * 100:.2f}%",
            "medical_analysis": {
                "risk_probability": f"{probability[1] * 100:.2f}%",
                "health_status": "Non-Diabetic" if int(prediction) == 0 else "Diabetic"
            },
            "features_analyzed": features_df.to_dict(orient='records')[0]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Using uvicorn to run the server
    uvicorn.run(app, host="0.0.0.0", port=8000)
