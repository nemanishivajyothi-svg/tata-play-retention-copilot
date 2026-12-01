# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end machine learning and AI project built using synthetic Tata Play subscriber, recharge, and customer support data.

The project aims to:

- Identify subscribers who are likely to churn.
- Predict customer churn using machine learning.
- Segment subscribers based on their behaviour.
- Estimate future recharge amounts and revenue at risk.
- Classify and extract information from customer support tickets.
- Retrieve relevant company policies using RAG.
- Generate personalized retention recommendations.

**Technologies:** Python, Pandas, NumPy, SQL, SQLite, Scikit-learn, Matplotlib, Seaborn, LangChain, ChromaDB, Pydantic, and Git.

**GitHub Repository:** https://github.com/nemanishivajyothi-svg/tata-play-retention-copilot

---

## Reproduce

Run the following commands from the project root directory.

### 1. Create and activate the virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate and prepare the data

```bash
python generate_data.py
python src/audit_data.py
python src/clean_data.py
python src/create_database.py
python src/query_database.py
```

### 4. Run Part B: Churn Prediction

```bash
python src/features.py
python src/preprocessing.py
python src/model_comparison.py
python src/tree_depth_comparison.py
python src/leakage_demo.py
python src/model_tuning.py
python src/threshold_analysis.py
python src/train_model.py
python src/final_model_evaluation.py
```

### 5. Run Part C: Analysis and Segmentation

```bash
python src/correlation_analysis.py
python src/regression_analysis.py
python src/regression_stability.py
python src/customer_segmentation.py
python src/revenue_at_risk.py
```

### 6. Run Part D: Support Copilot

```bash
python ticket_classification.py
python ticket_extraction.py
python rag_policy_assistant.py
python rag_experiments.py
python copilot.py
```

The scripts generate cleaned datasets, model files, evaluation reports, and retention recommendations in the project directories.

---

## Part A – Data Foundation

### 1. Data Generation

Generated synthetic datasets using the supplied `generate_data.py` script.

The datasets include:

- Subscriber information
- Recharge transactions
- Subscription plans
- Customer support tickets
- Few-shot classification examples
- Policy evaluation questions

### 2. Data Auditing

Audited the datasets to identify missing values, duplicate records, invalid age values, inconsistent city names, and inconsistent payment modes and recharge statuses.

### 3. Data Cleaning

Performed the following operations:

- Removed duplicate records.
- Standardized city names.
- Standardized auto-renew values.
- Converted recharge amounts into numeric values.
- Standardized recharge statuses.
- Rebuilt valid recharge amounts where required.
- Preserved missing subscriber information rather than filling it with invented values.
- Preserved missing next-cycle recharge amounts for churned subscribers.

### 4. Database Creation

Created an SQLite database at `data/tataplay.db`.

The database contains three tables:

- `subscribers`
- `recharges`
- `plans`

### 5. Data Summary

| Metric | Result |
|---|---:|
| Total subscribers | 2,400 |
| Total recharge records | 12,985 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Successful recharge revenue | ₹6,457,573 |

### 6. SQL Analysis

Created four SQL queries to analyse:

1. Revenue by subscription plan.
2. Subscribers who never successfully recharged.
3. City-wise rankings using RANK, DENSE_RANK, and ROW_NUMBER.
4. Running recharge totals for individual subscribers.

Key findings:

- 76 subscribers had never successfully recharged.
- 68 of those subscribers had zero tenure months.
- The running successful recharge total for subscriber `TP00010` was ₹2,490 across five successful recharges.

---

## Part B – Churn Prediction

### 1. Feature Engineering

Created customer features using a six-month observation window ending on March 31, 2026.

Important features include:

- Successful recharge count.
- Failed recharge count.
- Recharge recency.
- Subscriber tenure.
- Viewing behaviour.
- Recharge information.
- Customer support activity.

The resulting feature dataset contains 2,400 subscribers and 20 columns.

### 2. Data Splitting

Used stratified train, validation, and test splitting.

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Testing | 480 |

### 3. Preprocessing

Applied:

- Median imputation and StandardScaler for numerical features.
- Most-frequent imputation and OneHotEncoder for categorical features.
- Fit preprocessing transformations using training data only.

The processed datasets contain 31 features with no remaining missing values.

### 4. Model Comparison

Compared baseline, Logistic Regression, Decision Tree, and Random Forest models.

| Model | Validation F1 Score |
|---|---:|
| Baseline | 0.000 |
| Logistic Regression | 0.560 |
| Decision Tree | 0.459 |
| Random Forest | 0.514 |
| Decision Tree (depth 6) | 0.545 |

### 5. Data Leakage Demonstration

Compared model performance with and without leakage features.

| Experiment | Accuracy | F1 Score |
|---|---:|---:|
| Without leakage | 0.823 | 0.514 |
| With leakage | 0.983 | 0.961 |

Excluded `closure_request_logged` and `next_cycle_recharge_inr` from the final churn model because they could introduce data leakage.

### 6. Model Tuning and Threshold Selection

- Logistic Regression best regularization parameter: C = 100.
- Random Forest tuning used cross-validation.
- Cost-based threshold selection considered ₹1,200 for a false negative and ₹300 for a false positive.
- Selected Random Forest threshold: 0.30.

### 7. Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.800 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1 Score | 0.607 |
| True Negatives | 310 |
| False Positives | 67 |
| False Negatives | 29 |
| True Positives | 74 |

Cost comparison:

| Strategy | Estimated Cost |
|---|---:|
| Model-based decisions | ₹54,900 |
| No retention action | ₹123,600 |
| Offer everyone | ₹113,100 |

The tuned Random Forest model reduced the estimated decision cost compared with the two alternative strategies.

---

## Part C – Customer Segmentation, Spend Prediction and Revenue at Risk

### 1. Correlation Analysis

Analysed relationships between customer viewing behaviour and subscription features.

Important correlations:

| Feature Pair | Correlation |
|---|---:|
| Viewing hours and HD hours | 0.979 |
| Viewing hours and sports hours | 0.947 |
| Viewing hours and channels watched | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels watched | 0.921 |
| Sports hours and channels watched | 0.891 |

### 2. Customer Segmentation

Used K-Means clustering with StandardScaler.

Selected features:

- Tenure months
- Hours watched per week
- Monthly recharge amount

Evaluated cluster counts from K = 2 to K = 8 and selected K = 4.

Final customer segments:

| Segment | Subscribers | Average Tenure | Average Weekly Viewing Hours | Average Recharge | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Low Engagement | 593 | 23.58 | 7.08 | ₹301.33 | 22.4% |
| Regular Viewers | 543 | 34.16 | 22.24 | ₹559.73 | 13.4% |
| Premium | 480 | 34.20 | 33.64 | ₹942.32 | 10.6% |
| At-Risk | 784 | 6.32 | 14.85 | ₹513.51 | 32.8% |

The final segmentation contains 2,400 subscribers.

A new subscriber with four months of tenure, 15 weekly viewing hours, and ₹520 monthly recharge was assigned to the At-Risk segment.

### 3. Recharge Prediction

Trained and compared:

- Linear Regression
- Ridge Regression
- Lasso Regression

Used only non-churned subscribers to predict next-cycle recharge amounts.

| Model | Test R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | ₹20.16 | ₹24.70 |
| Ridge Regression | 0.993 | ₹20.16 | ₹24.70 |
| Lasso Regression | 0.993 | ₹20.11 | ₹24.65 |

Lasso achieved the lowest test MAE and RMSE among the three models.

Ridge Regression showed better coefficient stability than ordinary Linear Regression when features were highly correlated.

### 4. Revenue at Risk

Combined churn probabilities with predicted next recharge amounts to estimate revenue at risk.

Generated a priority list of the top 15 subscribers.

Key results:

| Metric | Result |
|---|---:|
| Priority subscribers | 15 |
| Total estimated revenue at risk | ₹8,716.53 |
| Subscribers who actually churned | 12 |

The priority list includes subscriber ID, churn probability, predicted next recharge, revenue at risk, customer segment, and actual churn status.

---

## Part D – AI Support and Retention Copilot

### 1. Reliable LLM Client

Created `llm_client.py` to communicate with the supplied mock LLM.

Implemented:

- Mock and optional live API modes.
- Automatic retry for HTTP 429 rate-limit responses.
- Exponential backoff.
- API error handling.
- Response truncation warnings.

The mock LLM was tested with 30 consecutive calls successfully.

### 2. Ticket Classification

Used LangChain prompt templates to classify support tickets into four categories:

- Billing
- Signal
- Plan Change
- Cancellation

Compared weak prompting, zero-shot prompting, and few-shot prompting.

The few-shot classifier achieved:

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Readable tickets | 146 |
| Correct predictions | 142 |
| Incorrect predictions | 4 |
| Few-shot accuracy | 97.26% |

The four incorrect predictions involved tickets containing overlapping customer intents.

### 3. Structured Ticket Extraction

Used Pydantic to validate extracted ticket information.

The `TicketRecord` schema includes:

- Subscriber ID
- Ticket category
- Urgency
- Refund requirement

Validation enforced urgency values between 1 and 5 and restricted categories to the allowed labels.

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after retry | 28 |
| Manual review required | 4 |
| Total valid records | 146 |
| Tickets requesting refunds | 31 |
| Null subscriber IDs | 75 |

Saved structured ticket records to `outputs/ticket_extractions.jsonl`.

### 4. RAG Policy Assistant

Created a Retrieval-Augmented Generation assistant using ChromaDB and company policy documents.

The knowledge base contains five policy files:

- Cancellation policy
- Plan change policy
- Recharge and refund policy
- Retention offers policy
- Technical support policy

Implemented text chunking, vector retrieval, similarity scoring, and fallback responses for unsupported questions.

Evaluation results:

| Metric | Result |
|---|---:|
| Policy files | 5 |
| Total chunks | 13 |
| Evaluation questions | 16 |
| Answerable questions | 12 |
| Top-1 retrieval accuracy | 12/12 |
| Top-3 retrieval accuracy | 12/12 |
| Correct fallback responses | 4/4 |

ChromaDB used its default ONNX embedding model because the `sentence_transformers` package was not installed.

### 5. RAG Experiments

Compared keyword retrieval with smaller-chunk retrieval.

| Experiment | Result |
|---|---:|
| Keyword baseline retrieval | 10/12 |
| Smaller chunk count | 25 |
| Smaller-chunk Top-3 retrieval | 12/12 |
| Smaller-chunk grounded answers | 11/12 |
| Correct unanswerable fallbacks | 3/4 |

The experiments showed that chunk size and retrieval quality can affect answer grounding.

### 6. Retention Copilot

Created `copilot.py` to combine subscriber information, churn predictions, customer segments, and retrieved policy information.

The copilot:

1. Reads the top 15 priority subscribers.
2. Retrieves relevant subscriber information from SQLite.
3. Calculates churn risk bands.
4. Retrieves relevant retention policy information.
5. Generates personalized retention recommendations.
6. Validates responses using Pydantic.
7. Saves the final retention briefs as JSONL records.

Risk classification:

- High: churn probability ≥ 0.40
- Medium: churn probability ≥ 0.20 and < 0.40
- Low: churn probability < 0.20

Final retention brief results:

| Metric | Result |
|---|---:|
| Total retention briefs | 15 |
| Unique subscribers | 15 |
| High risk | 14 |
| Medium risk | 1 |
| Low risk | 0 |
| Missing required values | 0 |
| Valid policy sources | 15 |

The copilot generated recommendations such as:

- Free add-on pack for two months.
- Auto-renew setup call and seven-day grace extension.
- Loyalty discount on upcoming recharges.
- Monitoring for subscribers without an applicable offer.

Saved the final results to `outputs/retention_briefs.jsonl`.

---

## Limitations and Next Steps

### Limitations

1. **Synthetic data:** The project uses generated data and may not represent actual Tata Play customer behaviour.
2. **Single observation window:** Churn and recharge analysis uses a fixed observation period ending March 31, 2026.
3. **Mock LLM:** The main copilot uses a deterministic mock model rather than a production LLM.
4. **Test-based priority list:** Revenue-at-risk recommendations are generated from the available test dataset and should not be treated as a live customer list.
5. **Retrieval threshold:** The similarity scores for some answerable and unanswerable questions are close, so retrieval thresholds need further evaluation.

### Future Improvements

- Integrate real subscriber and recharge data.
- Evaluate the churn model on newer time periods.
- Improve ticket classification for multiple customer intents.
- Test the copilot with a production LLM.
- Improve RAG retrieval using more policy documents and evaluation questions.
- Deploy the copilot through a web application.
- Monitor retention outcomes and actual revenue saved.

---

## Project Status

| Part | Description | Status |
|---|---|---|
| Part A | Data Foundation | Completed |
| Part B | Churn Prediction | Completed |
| Part C | Segmentation, Spend Prediction and Revenue at Risk | Completed |
| Part D | AI Support and Retention Copilot | Completed |

**Final Outcome:** An end-to-end subscriber analytics, churn prediction, support automation, and retention recommendation project built using Python and AI technologies.