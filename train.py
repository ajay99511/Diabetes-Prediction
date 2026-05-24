import pandas as pd
import numpy as np
import joblib
import os
import optuna
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, recall_score, f1_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

def feature_engineering(df):
    """Adds medical-domain features to improve predictive power."""
    # Biological ratios
    df['Insulin_Glucose_Ratio'] = df['Insulin'] / (df['Glucose'] + 1e-5)
    df['BMI_Age_Product'] = df['BMI'] * df['Age']
    
    # WHO BMI Categories
    df['Is_Obese'] = (df['BMI'] >= 30).astype(int)
    
    # Blood Pressure Category (Simplified)
    df['High_BP'] = (df['BloodPressure'] >= 80).astype(int)
    
    return df

def train_model():
    print("🚀 Starting Top 1% Training Pipeline with XAI...")
    
    # 1. Load Dataset
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    data_path = 'diabetes-dataset.csv'
    
    if not os.path.exists(data_path):
        print("❌ Data file not found!")
        return

    df = pd.read_csv(data_path, names=columns)

    # 2. Data Cleaning
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_with_zeros:
        df[col] = df[col].replace(0, np.nan)

    # 3. Feature Engineering
    df = feature_engineering(df)

    # Separate features and target
    X = df.drop(columns='Outcome')
    y = df['Outcome']

    # 4. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # 5. Optuna Optimization (Simplified for demonstration, but keeping the logic)
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 7),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'random_state': 42
        }
        
        pipeline = ImbPipeline([
            ('imputer', KNNImputer(n_neighbors=5)),
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=42)),
            ('model', XGBClassifier(**params))
        ])
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        score = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc').mean()
        return score

    print("🔍 Optimizing Hyperparameters...")
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=20)
    
    best_params = study.best_params

    # 6. Final Model Training
    print("🏗️ Building final production model with SHAP integration...")
    final_pipeline = ImbPipeline([
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('model', XGBClassifier(**best_params, use_label_encoder=False, eval_metric='logloss', random_state=42))
    ])

    final_pipeline.fit(X_train, y_train)

    # 7. SHAP Explainer Creation
    # We extract the trained model and the transformed training data to initialize SHAP
    trained_model = final_pipeline.named_steps['model']
    # Pre-process X_train through the first 3 steps of the pipeline to get the exact features seen by XGBoost
    X_train_transformed = X_train.copy()
    for step_name in ['imputer', 'scaler']:
        X_train_transformed = final_pipeline.named_steps[step_name].transform(X_train_transformed)
    
    # Create the TreeExplainer
    explainer = shap.TreeExplainer(trained_model)
    
    # 8. Evaluation
    y_pred = final_pipeline.predict(X_test)
    print(f"\n✅ Training Complete. Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    # 9. Save Everything
    # We save as a dictionary to include both the pipeline and the SHAP explainer
    model_data = {
        'pipeline': final_pipeline,
        'explainer': explainer,
        'feature_names': list(X_train.columns)
    }
    joblib.dump(model_data, 'diabetes_model.pkl')
    print("✅ Advanced Pipeline and SHAP Explainer saved!")

if __name__ == "__main__":
    train_model()
