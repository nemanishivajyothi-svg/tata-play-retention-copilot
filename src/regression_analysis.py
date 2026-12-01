import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load feature dataset
df = pd.read_csv("outputs/features.csv")

# Use only subscribers who did not churn
df = df[df["churned"] == 0].copy()

# Select input features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# Prepare X and y
X = df[features]
y = df[target]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("TRAINING SHAPE:", X_train.shape)
print("TESTING SHAPE:", X_test.shape)

# Define models
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ]),

    "Lasso Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(max_iter=10000))
    ])
}

# Alpha values for tuning
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

results = []
best_ridge_model = None

for name, pipeline in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    if name == "Linear Regression":
        pipeline.fit(X_train, y_train)
        best_model = pipeline

    else:
        grid = GridSearchCV(
            pipeline,
            {"model__alpha": alpha_values},
            cv=5,
            scoring="r2",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        print("Best Alpha:", grid.best_params_["model__alpha"])
        print("Best CV R2:", round(grid.best_score_, 4))

    # Predictions
    predictions = best_model.predict(X_test)

    # Evaluation
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("Test R2:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    results.append({
        "Model": name,
        "Test_R2": r2,
        "MAE": mae,
        "RMSE": rmse
    })

    if name == "Ridge Regression":
        best_ridge_model = best_model

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv("outputs/regression_results.csv", index=False)

# Save best Ridge model for revenue-at-risk analysis
joblib.dump(best_ridge_model, "outputs/best_ridge_model.joblib")

print("\nREGRESSION RESULTS")
print(results_df.round(4))

print("\nRegression analysis completed successfully!")