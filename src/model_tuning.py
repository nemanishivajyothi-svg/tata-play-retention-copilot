import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from preprocessing import build_preprocessor
from preprocessing import numeric_features, categorical_features


# Load training data
train_df = pd.read_csv("outputs/splits/train.csv")

feature_columns = numeric_features + categorical_features

X_train = train_df[feature_columns]
y_train = train_df["churned"]


# Cross-validation setup
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Logistic Regression Pipeline
lr_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", LogisticRegression(max_iter=1000))
])

lr_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\nTuning Logistic Regression...")
lr_search.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION RESULTS")
print("Best Parameters:", lr_search.best_params_)
print("Best CV F1:", round(lr_search.best_score_, 3))


# Random Forest Pipeline
rf_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", RandomForestClassifier(random_state=42))
])

rf_parameters = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\nTuning Random Forest...")
rf_search.fit(X_train, y_train)

print("\nRANDOM FOREST RESULTS")
print("Best Parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))


# Save results
results = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "best_parameters": str(lr_search.best_params_),
        "best_cv_f1": lr_search.best_score_
    },
    {
        "model": "Random Forest",
        "best_parameters": str(rf_search.best_params_),
        "best_cv_f1": rf_search.best_score_
    }
])

results.to_csv("outputs/model_tuning_results.csv", index=False)

print("\nTuning results saved successfully!")
