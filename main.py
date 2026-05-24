from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
import shap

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

app = FastAPI(title="Top 1% Diabetes API (with XAI)", description="Advanced medical ML API with explainable AI (SHAP) for transparent diagnosis")

# Load the production data at startup
model_path = 'diabetes_model.pkl'

if not os.path.exists(model_path):
    raise RuntimeError("Model pipeline not found. Please run 'train.py' first.")

# Load the model dictionary
model_data = joblib.load(model_path)
pipeline = model_data['pipeline']
explainer = model_data['explainer']
feature_names = model_data['feature_names']

def feature_engineering_single(data_dict):
    """Replicates the training feature engineering for a single API request."""
    df = pd.DataFrame([data_dict])
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_with_zeros:
        if df[col][0] == 0:
            df[col] = np.nan
    
    df['Insulin_Glucose_Ratio'] = df['Insulin'] / (df['Glucose'] + 1e-5)
    df['BMI_Age_Product'] = df['BMI'] * df['Age']
    df['Is_Obese'] = (df['BMI'] >= 30).astype(int)
    df['High_BP'] = (df['BloodPressure'] >= 80).astype(int)
    
    return df

@app.get("/")
def home():
    return {"message": "Welcome to the Explainable Diabetes API. Use /docs for documentation."}

@app.post("/predict")
def predict(input_data: DiabetesInput):
    try:
        # 1. Feature Engineering
        data_dict = input_data.dict()
        features_df = feature_engineering_single(data_dict)

        # 2. Pipeline Processing (Transformation + Prediction)
        # Transform for SHAP: Imputer + Scaler
        transformed_df = features_df.copy()
        for step_name in ['imputer', 'scaler']:
            transformed_df = pipeline.named_steps[step_name].transform(transformed_df)

        prediction = pipeline.predict(features_df)[0]
        probability = pipeline.predict_proba(features_df)[0].tolist()

        # 3. Explainable AI: SHAP Calculation
        shap_values = explainer.shap_values(transformed_df)
        
        # Determine top risk/protective factors
        # shap_values[0] for binary classification gives the contribution to the '1' (Diabetic) class
        feature_impact = dict(zip(feature_names, shap_values[0]))
        
        # Sort factors by absolute impact
        sorted_factors = sorted(feature_impact.items(), key=lambda x: abs(x[1]), reverse=True)
        top_factors = sorted_factors[:3] # Get top 3 factors

        # Create human-readable reasoning
        reasoning = []
        for factor, impact in top_factors:
            direction = "increased" if impact > 0 else "decreased"
            reasoning.append(f"{factor} ({direction} the risk probability)")

        return {
            "prediction": "Diabetic" if int(prediction) == 1 else "Non-Diabetic",
            "confidence": f"{max(probability) * 100:.2f}%",
            "medical_analysis": {
                "risk_probability": f"{probability[1] * 100:.2f}%",
                "health_status": "Non-Diabetic" if int(prediction) == 0 else "Diabetic",
                "primary_drivers": reasoning
            },
            "features_analyzed": features_df.to_dict(orient='records')[0]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
