import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from preprocessing import build_preprocessor
from preprocessing import numeric_features, categorical_features


# Load datasets
train_df = pd.read_csv("outputs/splits/train.csv")
validation_df = pd.read_csv("outputs/splits/validation.csv")

feature_columns = numeric_features + categorical_features

X_train = train_df[feature_columns]
y_train = train_df["churned"]

X_validation = validation_df[feature_columns]
y_validation = validation_df["churned"]


# Define tuned models
models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(
            C=100,
            max_iter=1000
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            max_features=5,
            random_state=42
        ))
    ])
}


results = []

# Train and calculate threshold costs
for model_name, model in models.items():

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_validation)[:, 1]

    for threshold in [round(x * 0.05, 2) for x in range(2, 19)]:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        results.append({
            "model": model_name,
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "total_cost": cost
        })


results_df = pd.DataFrame(results)

print("\nTHRESHOLD COST ANALYSIS")
print("=" * 75)
print(results_df.to_string(index=False))

# Find cheapest threshold for each model
print("\nBEST THRESHOLD FOR EACH MODEL")

best_results = results_df.loc[
    results_df.groupby("model")["total_cost"].idxmin()
]

print(best_results.to_string(index=False))

# Save results
results_df.to_csv(
    "outputs/threshold_analysis.csv",
    index=False
)

print("\nThreshold results saved successfully!")
