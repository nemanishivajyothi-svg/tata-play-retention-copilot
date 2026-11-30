import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ==========================================
# STEP 1: DEFINE FEATURE COLUMNS
# ==========================================

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


# ==========================================
# STEP 2: CREATE PREPROCESSING PIPELINE
# ==========================================

def build_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# ==========================================
# STEP 3: TEST PREPROCESSING PIPELINE
# ==========================================

if __name__ == "__main__":

    train = pd.read_csv("outputs/splits/train.csv")
    validation = pd.read_csv("outputs/splits/validation.csv")
    test = pd.read_csv("outputs/splits/test.csv")

    X_train = train[numeric_features + categorical_features]
    X_validation = validation[numeric_features + categorical_features]
    X_test = test[numeric_features + categorical_features]

    preprocessor = build_preprocessor()

    # Fit ONLY on training data
    X_train_transformed = preprocessor.fit_transform(X_train)

    # Transform validation and test without fitting
    X_validation_transformed = preprocessor.transform(X_validation)
    X_test_transformed = preprocessor.transform(X_test)

    print("\n========== PREPROCESSING RESULTS ==========")

    print("\nTraining transformed shape:")
    print(X_train_transformed.shape)

    print("\nValidation transformed shape:")
    print(X_validation_transformed.shape)

    print("\nTesting transformed shape:")
    print(X_test_transformed.shape)

    print("\nLearned median age:")
    print(
        preprocessor.named_transformers_["numeric"]
        .named_steps["imputer"]
        .statistics_[1]
    )

    print("\nScaler mean for tenure_months:")
    print(
        preprocessor.named_transformers_["numeric"]
        .named_steps["scaler"]
        .mean_[0]
    )

    print("\nMissing values after preprocessing:")
    print(pd.isna(X_train_transformed).sum())

    print("\nPreprocessing pipeline completed successfully!")
