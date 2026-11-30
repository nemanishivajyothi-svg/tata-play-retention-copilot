import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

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


results = []

# Test tree depths from 1 to 10
for depth in range(1, 11):

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    validation_predictions = model.predict(X_validation)

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    validation_f1 = f1_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    results.append({
        "max_depth": depth,
        "train_accuracy": train_accuracy,
        "validation_f1": validation_f1
    })


results_df = pd.DataFrame(results)

print("\nDECISION TREE DEPTH COMPARISON")
print("=" * 55)
print(results_df.round(3).to_string(index=False))

best_row = results_df.loc[results_df["validation_f1"].idxmax()]

print("\nBest tree depth:", int(best_row["max_depth"]))
print("Best validation F1:", round(best_row["validation_f1"], 3))

results_df.to_csv(
    "outputs/tree_depth_comparison.csv",
    index=False
)

print("\nResults saved successfully!")
