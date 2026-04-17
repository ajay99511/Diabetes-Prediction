import pandas as pd
import numpy as np
import joblib
import os
import optuna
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
    print("🚀 Starting Top 1% Training Pipeline...")
    
    # 1. Load Dataset
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    data_path = 'diabetes-dataset.csv'
    
    if not os.path.exists(data_path):
        print("❌ Data file not found!")
        return

    df = pd.read_csv(data_path, names=columns)

    # 2. Data Cleaning: Fix Biological Impossibilities
    # 0 is impossible for these physiological markers; they are actually missing values (NaN)
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_with_zeros:
        df[col] = df[col].replace(0, np.nan)

    # 3. Feature Engineering
    df = feature_engineering(df)

    # Separate features and target
    X = df.drop(columns='Outcome')
    y = df['Outcome']

    # 4. Train-Test Split (Stratified to maintain class balance)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # 5. Hyperparameter Optimization with Optuna
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True),
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'random_state': 42
        }
        
        # Create a pipeline within the cross-validation to prevent data leakage
        pipeline = ImbPipeline([
            ('imputer', KNNImputer(n_neighbors=5)),
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=42)),
            ('model', XGBClassifier(**params))
        ])
        
        # We optimize for ROC-AUC as it's better for clinical decision thresholding
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        score = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc').mean()
        return score

    print("🔍 Optimizing Hyperparameters (Optuna)...")
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    
    print(f"✅ Best ROC-AUC: {study.best_value:.4f}")
    best_params = study.best_params

    # 6. Final Model Training (Using best parameters)
    print("🏗️ Building final production model...")
    final_pipeline = ImbPipeline([
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('model', XGBClassifier(**best_params, use_label_encoder=False, eval_metric='logloss', random_state=42))
    ])

    final_pipeline.fit(X_train, y_train)

    # 7. Comprehensive Evaluation
    y_pred = final_pipeline.predict(X_test)
    y_probs = final_pipeline.predict_proba(X_test)[:, 1]

    print("\n--- Model Performance Report ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f} (Crucial for medical diagnosis!)")
    print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_probs):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 8. Save Model and Metadata
    # We save the entire pipeline so the API doesn't have to handle imputation or scaling manually
    joblib.dump(final_pipeline, 'diabetes_model.pkl')
    print("\n✅ Advanced Pipeline saved to 'diabetes_model.pkl'")

if __name__ == "__main__":
    train_model()
