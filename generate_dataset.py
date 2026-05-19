# generate_dataset.py
# Creates a synthetic customer churn dataset for the ML project
# Run this once to generate the CSV

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

num_records = 2000

# --- generate features ---
data = {
    'customer_id': [f'C{str(i).zfill(4)}' for i in range(1, num_records + 1)],
    'age': np.random.randint(18, 70, num_records),
    'gender': np.random.choice(['Male', 'Female'], num_records),
    'tenure_months': np.random.randint(1, 72, num_records),
    'monthly_charges': np.round(np.random.uniform(20, 120, num_records), 2),
    'total_charges': np.zeros(num_records),  # will calculate below
    'contract_type': np.random.choice(['Month-to-Month', 'One Year', 'Two Year'], num_records, p=[0.5, 0.3, 0.2]),
    'internet_service': np.random.choice(['Fiber Optic', 'DSL', 'No'], num_records, p=[0.45, 0.35, 0.2]),
    'online_security': np.random.choice(['Yes', 'No'], num_records),
    'tech_support': np.random.choice(['Yes', 'No'], num_records),
    'payment_method': np.random.choice(['Credit Card', 'Bank Transfer', 'Electronic Check', 'Mailed Check'], num_records),
    'num_support_tickets': np.random.randint(0, 10, num_records),
    'avg_monthly_usage_gb': np.round(np.random.uniform(5, 500, num_records), 1),
}

df = pd.DataFrame(data)

# total charges depends on tenure and monthly charges (with some noise)
df['total_charges'] = np.round(df['tenure_months'] * df['monthly_charges'] * np.random.uniform(0.85, 1.15, num_records), 2)

# --- create churn label based on realistic rules ---
# higher churn probability for:
#   - month-to-month contracts
#   - high monthly charges
#   - low tenure
#   - no online security / tech support
#   - more support tickets

churn_prob = np.zeros(num_records)

# base probability
churn_prob += 0.15

# contract type influence
churn_prob += np.where(df['contract_type'] == 'Month-to-Month', 0.25, 0)
churn_prob += np.where(df['contract_type'] == 'Two Year', -0.10, 0)

# tenure influence (new customers churn more)
churn_prob += np.where(df['tenure_months'] < 12, 0.15, 0)
churn_prob += np.where(df['tenure_months'] > 48, -0.10, 0)

# monthly charges
churn_prob += np.where(df['monthly_charges'] > 80, 0.10, 0)

# support
churn_prob += np.where(df['online_security'] == 'No', 0.05, -0.05)
churn_prob += np.where(df['tech_support'] == 'No', 0.05, -0.05)

# support tickets (more tickets = more frustrated)
churn_prob += df['num_support_tickets'] * 0.02

# clamp between 0 and 1
churn_prob = np.clip(churn_prob, 0.05, 0.90)

# generate churn labels
df['churn'] = np.random.binomial(1, churn_prob)

# add some noise / missing values to make it realistic
missing_idx = np.random.choice(df.index, size=40, replace=False)
df.loc[missing_idx[:15], 'total_charges'] = np.nan
df.loc[missing_idx[15:30], 'avg_monthly_usage_gb'] = np.nan
df.loc[missing_idx[30:], 'num_support_tickets'] = np.nan

# save
df.to_csv('customer_churn_raw.csv', index=False)
print(f"Dataset created! Shape: {df.shape}")
print(f"Churn distribution:\n{df['churn'].value_counts()}")
print(f"\nSaved as 'customer_churn_raw.csv'")
