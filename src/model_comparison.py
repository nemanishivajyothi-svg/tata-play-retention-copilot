import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import build_preprocessor
from preprocessing import numeric_features, categorical_features


def evaluate_model(model, X, y):
    """Calculate classification evaluation metrics."""
    predictions = model.predict(X)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0)
    }


# Load datasets
train_df = pd.read_csv("outputs/splits/train.csv")
validation_df = pd.read_csv("outputs/splits/validation.csv")

feature_columns = numeric_features + categorical_features

X_train = train_df[feature_columns]
y_train = train_df["churned"]

X_validation = validation_df[feature_columns]
y_validation = validation_df["churned"]


# Define models
models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", DecisionTreeClassifier(random_state=42))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])
}


# Train and evaluate models
results = []

for model_name, model in models.items():

    model.fit(X_train, y_train)

    train_metrics = evaluate_model(model, X_train, y_train)
    validation_metrics = evaluate_model(
        model, X_validation, y_validation
    )

    for split_name, metrics in [
        ("Train", train_metrics),
        ("Validation", validation_metrics)
    ]:

        results.append({
            "model": model_name,
            "split": split_name,
            **metrics
        })


# Display results
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON RESULTS")
print("=" * 75)
print(results_df.round(3).to_string(index=False))


# Save results
results_df.to_csv("outputs/model_comparison.csv", index=False)

print("\nModel comparison saved to outputs/model_comparison.csv")
