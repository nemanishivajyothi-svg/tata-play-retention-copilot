import pandas as pd
import joblib

# 1. Load test dataset
test_df = pd.read_csv("outputs/splits/test.csv")

print("TEST DATASET:", test_df.shape)

# 2. Load trained models
churn_model = joblib.load("outputs/churn_model.joblib")
ridge_model = joblib.load("outputs/best_ridge_model.joblib")

# 3. Load K-means segments
segments = pd.read_csv("outputs/segments.csv")

# 4. Prepare churn prediction features
X_churn = test_df.drop(columns=["subscriber_id", "churned"])

# 5. Calculate churn probabilities
churn_probabilities = churn_model.predict_proba(X_churn)[:, 1]

# 6. Prepare recharge prediction features
regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X_regression = test_df[regression_features]

# 7. Predict next-cycle recharge
predicted_recharge = ridge_model.predict(X_regression)

# 8. Calculate revenue at risk
results = pd.DataFrame({
    "subscriber_id": test_df["subscriber_id"],
    "churn_probability": churn_probabilities,
    "predicted_next_recharge_inr": predicted_recharge,
    "revenue_at_risk_inr": churn_probabilities * predicted_recharge,
    "churned": test_df["churned"]
})

# 9. Sort by revenue at risk
results = results.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
)

# 10. Select top 15 subscribers
top_15 = results.head(15).copy()

# 11. Add actual segment names
top_15 = top_15.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

# Check that every subscriber has a segment
assert top_15["segment_name"].notna().all(), \
    "Some subscribers are missing segment names!"

# 12. Arrange required columns
top_15 = top_15[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# 13. Save results
top_15.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

# 14. Display results
print("\nTOP 15 RETENTION PRIORITIES")
print("=" * 70)
print(top_15.to_string(index=False))

print("\nREVENUE AT RISK SUMMARY")
print("=" * 70)

print(
    "Total Revenue at Risk:",
    round(top_15["revenue_at_risk_inr"].sum(), 2)
)

print(
    "Number Actually Churned:",
    int(top_15["churned"].sum())
)

print("\nSEGMENT DISTRIBUTION")
print(top_15["segment_name"].value_counts())

print("\nRetention priority file saved successfully!")