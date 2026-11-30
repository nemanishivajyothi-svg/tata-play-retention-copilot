import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import build_preprocessor
from preprocessing import numeric_features, categorical_features


# Load datasets
train_df = pd.read_csv("outputs/splits/train.csv")
test_df = pd.read_csv("outputs/splits/test.csv")

feature_columns = numeric_features + categorical_features

X_train = train_df[feature_columns]
y_train = train_df["churned"]

X_test = test_df[feature_columns]
y_test = test_df["churned"]


# Selected model and threshold
threshold = 0.30

model = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        max_features=5,
        random_state=42
    ))
])


# Train selected model
model.fit(X_train, y_train)

# Predict test probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
predictions = (probabilities >= threshold).astype(int)


# Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

# Calculate metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

# Business cost
total_cost = (1200 * fn) + (300 * fp)

# Alternative strategies
no_action_cost = 1200 * int(y_test.sum())
offer_all_cost = 300 * int((y_test == 0).sum())


# Display results
print("\nFINAL TEST RESULTS")
print("=" * 50)

print("Selected Model: Random Forest")
print("Selected Threshold:", threshold)

print("\nConfusion Matrix:")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("\nPerformance Metrics:")
print("Accuracy:", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))

print("\nBusiness Cost:")
print("Model Cost: ₹", total_cost)
print("No Action Cost: ₹", no_action_cost)
print("Offer Everyone Cost: ₹", offer_all_cost)


# Save trained model
joblib.dump(model, "outputs/churn_model.joblib")

# Save test results
test_results = pd.DataFrame([{
    "model": "Random Forest",
    "threshold": threshold,
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp,
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "total_cost": total_cost
}])

test_results.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("\nModel saved: outputs/churn_model.joblib")
print("Test scores saved: outputs/test_scores.csv")
