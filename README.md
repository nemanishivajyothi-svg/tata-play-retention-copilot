# Tata Play Subscriber Retention & Support Copilot

## Project Overview

This project develops an AI-powered subscriber retention and support copilot for Tata Play using synthetic subscriber, recharge, and support ticket data.

The goal is to identify subscribers at risk of churn, understand customer behaviour, estimate revenue at risk, and provide helpful retention recommendations.

## Part A – Data Foundation

### 1. Data Generation

Generated synthetic datasets using the supplied `generate_data.py` script.

Datasets include:
- Subscribers
- Plans
- Recharges
- Support tickets
- Few-shot examples
- Policy evaluation data

### 2. Data Auditing

Audited the raw datasets to identify:
- Missing values
- Duplicate records
- Invalid age values
- Inconsistent city names
- Inconsistent payment modes and recharge statuses

### 3. Data Cleaning

Performed the following operations:
- Removed duplicate records.
- Standardized city names.
- Standardized auto-renew values.
- Converted recharge amounts into numeric values.
- Standardized recharge statuses.
- Replaced invalid and missing ages using median imputation.
- Replaced missing payment modes with `Unknown`.
- Preserved missing next-cycle recharge amounts for churned subscribers.

### 4. Database Creation

Created an SQLite database containing:
- `subscribers` table
- `recharges` table

### 5. SQL Analysis Results

| Metric | Result |
|---|---:|
| Total subscribers | 2,400 |
| Active subscribers | 1,886 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |
| Total recharges | 12,995 |
| Successful recharges | 11,452 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Average recharge amount | ₹563.76 |

### 6. Reproducibility

Run the following commands from the project root:

```bash
python generate_data.py
python src/audit_data.py
python src/clean_data.py
python src/create_database.py
python src/query_database.py
```

## Project Status

- Part A: Data Foundation – Implementation completed.
- Part B: Churn Prediction – Pending.
- Part C: Segments, Spend Model and Revenue at Risk – Pending.
- Part D: Support Copilot – Pending.