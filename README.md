# Predictive Modeling Using Machine Learning

A machine learning project that builds and compares classification models to predict customer churn for a telecom company.

## About

This project demonstrates the complete ML pipeline — from raw data to trained models and visual evaluation. Using a customer churn dataset with **2000 records** and **13 features**, I trained three different algorithms and compared their performance to identify the best predictor.

## Problem Statement

Customer churn is a major concern for subscription-based businesses. The goal is to predict whether a customer will leave (churn) based on their usage patterns, demographics, and service details.

## Tech Stack

- **Python 3.x**
- **Pandas & NumPy** – data processing
- **Scikit-learn** – ML algorithms, preprocessing, evaluation
- **Matplotlib & Seaborn** – visualizations
- **Joblib** – model serialization

## Project Structure

```
predictive-modeling-ml/
├── generate_dataset.py         # creates synthetic churn dataset
├── data_preprocessing.py       # cleaning, encoding, scaling, splitting
├── model_training.py           # trains 3 models and compares metrics
├── model_evaluation.py         # generates evaluation charts & dashboard
├── customer_churn_raw.csv      # raw dataset
├── customer_churn_processed.csv # processed dataset
├── processed_data/             # train/test splits
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   ├── y_test.csv
│   └── feature_names.csv
├── models/                     # saved trained models
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── scaler.pkl
├── visualizations/             # all evaluation charts
│   ├── 01_confusion_matrices.png
│   ├── 02_roc_curves.png
│   ├── 03_feature_importance.png
│   ├── 04_performance_comparison.png
│   ├── 05_precision_recall.png
│   ├── 06_prediction_distribution.png
│   └── dashboard_evaluation.png
├── model_comparison.csv
├── requirements.txt
└── README.md
```

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/predictive-modeling-ml.git
   cd predictive-modeling-ml
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate the dataset**
   ```bash
   python generate_dataset.py
   ```

4. **Run preprocessing**
   ```bash
   python data_preprocessing.py
   ```

5. **Train models**
   ```bash
   python model_training.py
   ```

6. **Generate evaluation visualizations**
   ```bash
   python model_evaluation.py
   ```

## Models Used

| # | Algorithm | Description |
|---|-----------|-------------|
| 1 | **Logistic Regression** | Linear model, good baseline for binary classification |
| 2 | **Decision Tree** | Non-linear model that splits data based on feature thresholds |
| 3 | **Random Forest** | Ensemble of decision trees for better generalization |

## Data Preprocessing Steps

- Handled **40 missing values** across 3 columns (median/mean imputation)
- Label encoded binary features (gender, online_security, tech_support)
- One-hot encoded multi-category features (contract_type, internet_service, payment_method)
- Applied **StandardScaler** to normalize numerical features
- 80/20 train-test split with stratification

## Evaluation Metrics

| Metric | What it tells us |
|--------|-----------------|
| **Accuracy** | Overall correct predictions |
| **Precision** | Of predicted churns, how many actually churned? |
| **Recall** | Of actual churns, how many did we catch? |
| **F1 Score** | Harmonic mean of precision and recall |
| **ROC-AUC** | Model's ability to distinguish between classes |

## Visualizations

- **Confusion Matrices** — side-by-side comparison of all 3 models
- **ROC Curves** — AUC comparison showing discrimination ability
- **Feature Importance** — which features matter most (from Random Forest)
- **Performance Bars** — grouped bar chart of all metrics
- **Precision-Recall Curves** — trade-off analysis
- **Prediction Distribution** — probability histograms by actual class
- **Combined Dashboard** — all key visuals in one image

## Key Findings

- Random Forest generally performs best with the highest F1 score
- `tenure_months`, `monthly_charges`, and `contract_type` are the strongest predictors
- Month-to-month contracts have significantly higher churn rates
- Customers with tech support and online security are less likely to churn
- The models achieve decent recall, meaning they catch most potential churners

## What I Learned

- How to build a complete ML pipeline from scratch
- Importance of data preprocessing (encoding, scaling) for model performance
- How to choose between models using multiple evaluation metrics
- Why accuracy alone isn't enough (especially for imbalanced datasets)
- How to interpret ROC curves and confusion matrices
- Feature importance helps explain what drives predictions

## License

This project is for educational purposes as part of my internship coursework.
