"""
Model Evaluation & Visualization - Customer Churn Prediction
==============================================================
Author: Ankit
Date: May 2026

Creates detailed visual evaluation charts:
  1. Confusion Matrix heatmaps (all 3 models)
  2. ROC Curves comparison
  3. Feature Importance (Random Forest)
  4. Model Performance comparison bar chart
  5. Precision-Recall trade-off
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, roc_curve, auc, 
                             precision_recall_curve, accuracy_score,
                             precision_score, recall_score, f1_score)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# setup
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

if not os.path.exists('visualizations'):
    os.makedirs('visualizations')

# ============================================================
# Load data and models
# ============================================================

X_train = pd.read_csv('processed_data/X_train.csv')
X_test = pd.read_csv('processed_data/X_test.csv')
y_train = pd.read_csv('processed_data/y_train.csv').values.ravel()
y_test = pd.read_csv('processed_data/y_test.csv').values.ravel()
feature_names = pd.read_csv('processed_data/feature_names.csv').values.ravel()

# load trained models
lr_model = joblib.load('models/logistic_regression.pkl')
dt_model = joblib.load('models/decision_tree.pkl')
rf_model = joblib.load('models/random_forest.pkl')

models = {
    'Logistic Regression': lr_model,
    'Decision Tree': dt_model,
    'Random Forest': rf_model
}

print("Loaded models and data successfully!")
print("Generating visualizations...\n")

# ============================================================
# CHART 1: Confusion Matrices (side by side)
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Confusion Matrices - Model Comparison', fontsize=16, fontweight='bold')

for idx, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'],
                cbar=False)
    axes[idx].set_title(name, fontsize=13, fontweight='bold')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('visualizations/01_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Chart 1: Confusion Matrices")

# ============================================================
# CHART 2: ROC Curves
# ============================================================

fig, ax = plt.subplots(figsize=(10, 8))

colors = ['#2196F3', '#FF5722', '#4CAF50']
for idx, (name, model) in enumerate(models.items()):
    # get probability scores
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.predict(X_test)
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    ax.plot(fpr, tpr, color=colors[idx], linewidth=2.5,
            label=f'{name} (AUC = {roc_auc:.3f})')

# diagonal reference line
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random (AUC = 0.500)')

ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve Comparison', fontsize=16, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])

plt.tight_layout()
plt.savefig('visualizations/02_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Chart 2: ROC Curves")

# ============================================================
# CHART 3: Feature Importance (Random Forest)
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=True)

# use gradient colors
colors_bar = plt.cm.viridis(np.linspace(0.2, 0.8, len(feat_imp)))
feat_imp.plot(kind='barh', ax=ax, color=colors_bar)

ax.set_title('Feature Importance (Random Forest)', fontsize=16, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.set_ylabel('')

# add value labels
for i, v in enumerate(feat_imp.values):
    ax.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('visualizations/03_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Chart 3: Feature Importance")

# ============================================================
# CHART 4: Model Performance Comparison
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

metrics_data = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    metrics_data.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred)
    })

metrics_df = pd.DataFrame(metrics_data)

# grouped bar chart
x = np.arange(len(metrics_df))
width = 0.2
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
colors_metrics = ['#1976D2', '#388E3C', '#F57C00', '#D32F2F']

for i, metric in enumerate(metric_names):
    bars = ax.bar(x + i*width, metrics_df[metric], width, label=metric, 
                  color=colors_metrics[i], alpha=0.85)
    # value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(metrics_df['Model'])
ax.legend()
ax.set_ylim(0, 1.1)

plt.tight_layout()
plt.savefig('visualizations/04_performance_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Chart 4: Performance Comparison")

# ============================================================
# CHART 5: Precision-Recall Curves
# ============================================================

fig, ax = plt.subplots(figsize=(10, 7))

for idx, (name, model) in enumerate(models.items()):
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.predict(X_test)
    
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ax.plot(recall, precision, color=colors[idx], linewidth=2, label=name)

ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curve', fontsize=16, fontweight='bold')
ax.legend(loc='best', fontsize=11)

plt.tight_layout()
plt.savefig('visualizations/05_precision_recall.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Chart 5: Precision-Recall Curves")

# ============================================================
# CHART 6: Prediction Distribution
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Prediction Probability Distribution', fontsize=16, fontweight='bold')

for idx, (name, model) in enumerate(models.items()):
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.predict(X_test).astype(float)
    
    # separate by actual class
    prob_no_churn = y_prob[y_test == 0]
    prob_churn = y_prob[y_test == 1]
    
    axes[idx].hist(prob_no_churn, bins=30, alpha=0.6, color='#4CAF50', label='No Churn', density=True)
    axes[idx].hist(prob_churn, bins=30, alpha=0.6, color='#F44336', label='Churn', density=True)
    axes[idx].set_title(name, fontweight='bold')
    axes[idx].set_xlabel('Predicted Probability')
    axes[idx].set_ylabel('Density')
    axes[idx].legend()
    axes[idx].axvline(x=0.5, color='black', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('visualizations/06_prediction_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Chart 6: Prediction Distribution")

# ============================================================
# CHART 7: Combined Dashboard
# ============================================================

fig = plt.figure(figsize=(20, 12))
fig.suptitle('Customer Churn Prediction - Model Evaluation Dashboard', 
             fontsize=20, fontweight='bold', y=0.98)
fig.patch.set_facecolor('#f5f5f5')

# --- Confusion Matrix (best model - Random Forest) ---
ax1 = fig.add_subplot(2, 3, 1)
rf_pred = rf_model.predict(X_test)
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
ax1.set_title('Confusion Matrix\n(Random Forest)', fontweight='bold')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Actual')

# --- ROC Curves ---
ax2 = fig.add_subplot(2, 3, 2)
for idx, (name, model) in enumerate(models.items()):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, color=colors[idx], linewidth=2, label=f'{name}\n(AUC={roc_auc:.3f})')
ax2.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.4)
ax2.set_title('ROC Curves', fontweight='bold')
ax2.set_xlabel('FPR')
ax2.set_ylabel('TPR')
ax2.legend(fontsize=8, loc='lower right')

# --- Feature Importance ---
ax3 = fig.add_subplot(2, 3, 3)
top_features = feat_imp.tail(8)
top_features.plot(kind='barh', ax=ax3, color=plt.cm.viridis(np.linspace(0.3, 0.8, len(top_features))))
ax3.set_title('Top Features\n(Random Forest)', fontweight='bold')
ax3.set_xlabel('Importance')

# --- Performance Comparison ---
ax4 = fig.add_subplot(2, 3, 4)
x = np.arange(len(metrics_df))
width = 0.2
for i, metric in enumerate(metric_names):
    ax4.bar(x + i*width, metrics_df[metric], width, label=metric, 
            color=colors_metrics[i], alpha=0.85)
ax4.set_xticks(x + width * 1.5)
ax4.set_xticklabels(metrics_df['Model'], fontsize=9)
ax4.set_title('Performance Comparison', fontweight='bold')
ax4.set_ylabel('Score')
ax4.legend(fontsize=8)
ax4.set_ylim(0, 1.1)

# --- Precision-Recall ---
ax5 = fig.add_subplot(2, 3, 5)
for idx, (name, model) in enumerate(models.items()):
    y_prob = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ax5.plot(recall, precision, color=colors[idx], linewidth=2, label=name)
ax5.set_title('Precision-Recall Curve', fontweight='bold')
ax5.set_xlabel('Recall')
ax5.set_ylabel('Precision')
ax5.legend(fontsize=8)

# --- Key Metrics Text Box ---
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')
best_model = metrics_df.loc[metrics_df['F1 Score'].idxmax()]
text = f"""
     KEY RESULTS
{'_' * 30}

Best Model: {best_model['Model']}

Accuracy:   {best_model['Accuracy']:.4f}
Precision:  {best_model['Precision']:.4f}
Recall:     {best_model['Recall']:.4f}
F1 Score:   {best_model['F1 Score']:.4f}

Total Test Samples: {len(y_test)}
Churn Cases: {sum(y_test)}
Non-Churn:   {len(y_test) - sum(y_test)}
"""
ax6.text(0.1, 0.5, text, fontsize=12, fontfamily='monospace',
         verticalalignment='center',
         bbox=dict(boxstyle='round,pad=1', facecolor='lightblue', alpha=0.3))

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('visualizations/dashboard_evaluation.png', dpi=200, bbox_inches='tight', facecolor='#f5f5f5')
plt.close()
print("[OK] Chart 7: Evaluation Dashboard")

print("\n" + "=" * 60)
print("All visualizations saved in 'visualizations/' folder!")
print("=" * 60)
