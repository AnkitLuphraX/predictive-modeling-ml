"""
Model Training - Customer Churn Prediction
============================================
Author: Ankit
Date: May 2026

Trains three ML models and compares their performance:
  1. Logistic Regression
  2. Decision Tree Classifier
  3. Random Forest Classifier

Each model is evaluated using accuracy, precision, recall, 
F1 score, confusion matrix, and classification report.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Load processed data
# ============================================================

print("=" * 60)
print("Loading Processed Data")
print("=" * 60)

X_train = pd.read_csv('processed_data/X_train.csv')
X_test = pd.read_csv('processed_data/X_test.csv')
y_train = pd.read_csv('processed_data/y_train.csv').values.ravel()
y_test = pd.read_csv('processed_data/y_test.csv').values.ravel()

print(f"Training: {X_train.shape[0]} samples, {X_train.shape[1]} features")
print(f"Testing:  {X_test.shape[0]} samples")

# make sure models directory exists
if not os.path.exists('models'):
    os.makedirs('models')

# ============================================================
# Helper function to evaluate and print results
# ============================================================

def evaluate_model(model, model_name, X_test, y_test, y_pred):
    """Prints evaluation metrics for a trained model"""
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\n{'-' * 50}")
    print(f"  {model_name}")
    print(f"{'-' * 50}")
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    
    return {'Model': model_name, 'Accuracy': acc, 'Precision': prec, 
            'Recall': rec, 'F1 Score': f1}

results = []

# ============================================================
# MODEL 1: Logistic Regression
# ============================================================

print("\n" + "=" * 60)
print("MODEL 1: Logistic Regression")
print("=" * 60)

lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

lr_metrics = evaluate_model(lr_model, "Logistic Regression", X_test, y_test, lr_pred)
results.append(lr_metrics)

# save model
joblib.dump(lr_model, 'models/logistic_regression.pkl')
print("  Model saved: models/logistic_regression.pkl")

# ============================================================
# MODEL 2: Decision Tree
# ============================================================

print("\n" + "=" * 60)
print("MODEL 2: Decision Tree Classifier")
print("=" * 60)

# using max_depth to prevent overfitting
dt_model = DecisionTreeClassifier(random_state=42, max_depth=8, min_samples_split=10)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

dt_metrics = evaluate_model(dt_model, "Decision Tree", X_test, y_test, dt_pred)
results.append(dt_metrics)

joblib.dump(dt_model, 'models/decision_tree.pkl')
print("  Model saved: models/decision_tree.pkl")

# ============================================================
# MODEL 3: Random Forest
# ============================================================

print("\n" + "=" * 60)
print("MODEL 3: Random Forest Classifier")
print("=" * 60)

rf_model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42, 
    max_depth=10,
    min_samples_split=5,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

rf_metrics = evaluate_model(rf_model, "Random Forest", X_test, y_test, rf_pred)
results.append(rf_metrics)

joblib.dump(rf_model, 'models/random_forest.pkl')
print("  Model saved: models/random_forest.pkl")

# ============================================================
# COMPARISON TABLE
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

comparison_df = pd.DataFrame(results)
comparison_df = comparison_df.sort_values('F1 Score', ascending=False)
print(f"\n{comparison_df.to_string(index=False)}")

# find best model
best = comparison_df.iloc[0]
print(f"\n>> Best Model: {best['Model']} (F1 Score: {best['F1 Score']:.4f})")

# save comparison results
comparison_df.to_csv('model_comparison.csv', index=False)
print("\nComparison saved to model_comparison.csv")

print("\n[DONE] All models trained and saved!")
