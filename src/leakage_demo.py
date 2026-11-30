import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import numeric_features, categorical_features


# Load datasets
train_df = pd.read_csv("outputs/splits/train.csv")
validation_df = pd.read_csv("outputs/splits/validation.csv")
features_df = pd.read_csv("outputs/features.csv")

target = "churned"

# Recover leakage columns
leakage_columns = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

train_df = train_df.merge(
    features_df[["subscriber_id"] + leakage_columns],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

validation_df = validation_df.merge(
    features_df[["subscriber_id"] + leakage_columns],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)


def run_experiment(
    numeric_cols,
    categorical_cols,
    experiment_name
):
    """Train and evaluate a Random Forest model."""

    all_features = numeric_cols + categorical_cols

    X_train = train_df[all_features]
    y_train = train_df[target]

    X_validation = validation_df[all_features]
    y_validation = validation_df[target]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)
    f1 = f1_score(y_validation, predictions, zero_division=0)

    print(f"\n{experiment_name}")
    print("-" * 40)
    print("Validation Accuracy:", round(accuracy, 3))
    print("Validation F1:", round(f1, 3))


# Experiment 1: Without leakage
run_experiment(
    numeric_features,
    categorical_features,
    "WITHOUT DATA LEAKAGE"
)

# Experiment 2: With leakage
run_experiment(
    numeric_features + ["next_cycle_recharge_inr"],
    categorical_features + ["closure_request_logged"],
    "WITH DATA LEAKAGE"
)
