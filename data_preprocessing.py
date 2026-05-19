"""
Data Preprocessing - Customer Churn Prediction
================================================
Author: Ankit
Date: May 2026

Prepares the raw customer data for machine learning:
  1. Load and explore
  2. Handle missing values
  3. Encode categorical features
  4. Feature scaling
  5. Train-test split
  6. Save processed data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: Load and Explore
# ============================================================

print("=" * 60)
print("STEP 1: Loading Dataset")
print("=" * 60)

df = pd.read_csv('customer_churn_raw.csv')

print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nData types:")
print(df.dtypes)

print(f"\nBasic statistics:")
print(df.describe())

print(f"\nTarget variable distribution:")
print(df['churn'].value_counts())
print(f"Churn rate: {df['churn'].mean()*100:.1f}%")

# ============================================================
# STEP 2: Handle Missing Values
# ============================================================

print("\n" + "=" * 60)
print("STEP 2: Handling Missing Values")
print("=" * 60)

missing = df.isnull().sum()
print(f"\nMissing values:\n{missing[missing > 0]}")

# fill total_charges with median
df['total_charges'] = df['total_charges'].fillna(df['total_charges'].median())
print("-> Filled total_charges with median")

# fill avg_monthly_usage_gb with mean
df['avg_monthly_usage_gb'] = df['avg_monthly_usage_gb'].fillna(df['avg_monthly_usage_gb'].mean())
print("-> Filled avg_monthly_usage_gb with mean")

# fill num_support_tickets with median (integer values)
df['num_support_tickets'] = df['num_support_tickets'].fillna(df['num_support_tickets'].median())
print("-> Filled num_support_tickets with median")

print(f"\nRemaining missing: {df.isnull().sum().sum()}")

# ============================================================
# STEP 3: Encode Categorical Variables
# ============================================================

print("\n" + "=" * 60)
print("STEP 3: Encoding Categorical Variables")
print("=" * 60)

# drop customer_id - not useful for prediction
df = df.drop('customer_id', axis=1)

# identify categorical columns
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns: {cat_cols}")

# use label encoding for binary columns
binary_cols = ['gender', 'online_security', 'tech_support']
le = LabelEncoder()
for col in binary_cols:
    df[col] = le.fit_transform(df[col])
    print(f"  Label encoded: {col}")

# use one-hot encoding for multi-category columns
multi_cols = ['contract_type', 'internet_service', 'payment_method']
df = pd.get_dummies(df, columns=multi_cols, drop_first=True)
print(f"  One-hot encoded: {multi_cols}")

print(f"\nDataset shape after encoding: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ============================================================
# STEP 4: Feature Scaling
# ============================================================

print("\n" + "=" * 60)
print("STEP 4: Feature Scaling")
print("=" * 60)

# separate features and target
X = df.drop('churn', axis=1)
y = df['churn']

# columns that need scaling (numerical ones)
num_cols = ['age', 'tenure_months', 'monthly_charges', 'total_charges', 
            'num_support_tickets', 'avg_monthly_usage_gb']

scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])
print(f"Scaled numerical columns: {num_cols}")

# save scaler for later use
if not os.path.exists('models'):
    os.makedirs('models')
joblib.dump(scaler, 'models/scaler.pkl')
print("Saved scaler to models/scaler.pkl")

# ============================================================
# STEP 5: Train-Test Split
# ============================================================

print("\n" + "=" * 60)
print("STEP 5: Train-Test Split")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")
print(f"\nTraining churn rate: {y_train.mean()*100:.1f}%")
print(f"Testing churn rate:  {y_test.mean()*100:.1f}%")

# ============================================================
# STEP 6: Save Processed Data
# ============================================================

print("\n" + "=" * 60)
print("STEP 6: Saving Processed Data")
print("=" * 60)

# save processed data
if not os.path.exists('processed_data'):
    os.makedirs('processed_data')

X_train.to_csv('processed_data/X_train.csv', index=False)
X_test.to_csv('processed_data/X_test.csv', index=False)
y_train.to_csv('processed_data/y_train.csv', index=False)
y_test.to_csv('processed_data/y_test.csv', index=False)

# also save the feature names for later
feature_names = list(X.columns)
pd.Series(feature_names).to_csv('processed_data/feature_names.csv', index=False)

print("Saved to processed_data/ folder:")
print("  - X_train.csv, X_test.csv")
print("  - y_train.csv, y_test.csv")
print("  - feature_names.csv")

# save cleaned full dataset too
df.to_csv('customer_churn_processed.csv', index=False)
print("\nAlso saved full processed dataset: customer_churn_processed.csv")

print("\n[DONE] Preprocessing complete!")
