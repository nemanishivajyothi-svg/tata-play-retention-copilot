import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

# Load dataset
df = pd.read_csv("outputs/features.csv")

# Use non-churned subscribers
df = df[df["churned"] == 0].copy()

# Select features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = df[features]
y = df["next_cycle_recharge_inr"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# --------------------------------
# PART 1: LASSO FEATURE SELECTION
# --------------------------------

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(alpha=0.1, max_iter=10000))
])

lasso_pipeline.fit(X_train, y_train)

lasso_coefficients = lasso_pipeline.named_steps["model"].coef_

print("\nLASSO FEATURE COEFFICIENTS")
print("=" * 60)

for feature, coefficient in zip(features, lasso_coefficients):
    print(f"{feature}: {coefficient:.6f}")

zero_features = [
    feature
    for feature, coefficient in zip(features, lasso_coefficients)
    if abs(coefficient) < 1e-8
]

print("\nFEATURES REMOVED BY LASSO:")
print(zero_features)

# --------------------------------
# PART 2: COEFFICIENT STABILITY
# --------------------------------

linear_coefficients = []
ridge_coefficients = []

for k in range(5):

    # Select 80% training sample
    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_pipeline.fit(X_sample, y_sample)

    linear_coefficient = linear_pipeline.named_steps[
        "model"
    ].coef_[features.index("hours_watched_per_week")]

    linear_coefficients.append(linear_coefficient)

    # Ridge Regression with alpha 30
    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_pipeline.fit(X_sample, y_sample)

    ridge_coefficient = ridge_pipeline.named_steps[
        "model"
    ].coef_[features.index("hours_watched_per_week")]

    ridge_coefficients.append(ridge_coefficient)

# Calculate population standard deviation
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nCOEFFICIENT STABILITY ANALYSIS")
print("=" * 60)

print("Linear Regression coefficients:", linear_coefficients)
print("Ridge Regression coefficients:", ridge_coefficients)

print("\nLinear Regression coefficient STD:", round(linear_std, 4))
print("Ridge Regression coefficient STD:", round(ridge_std, 4))

# Save results
stability_results = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge Regression"],
    "Coefficient_STD": [linear_std, ridge_std]
})

stability_results.to_csv(
    "outputs/regression_stability_results.csv",
    index=False
)

print("\nStability results saved successfully!")