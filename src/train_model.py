import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# STEP 1: LOAD FEATURE DATASET
# ==========================================

df = pd.read_csv("outputs/features.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ==========================================
# STEP 2: DEFINE FEATURES AND TARGET
# ==========================================

# Target column
y = df["churned"]

# Remove target and leakage columns
X = df.drop(
    columns=[
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]
)

# ==========================================
# STEP 3: FIRST SPLIT - TRAIN+VALIDATION / TEST
# ==========================================

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# ==========================================
# STEP 4: SECOND SPLIT - TRAIN / VALIDATION
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

# ==========================================
# STEP 5: DISPLAY SPLIT RESULTS
# ==========================================

print("\n========== DATA SPLIT RESULTS ==========")

print("\nTraining set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)

print("\nChurners in training:", y_train.sum())
print("Churners in validation:", y_val.sum())
print("Churners in testing:", y_test.sum())

# ==========================================
# STEP 6: SAVE SPLIT DATASETS
# ==========================================

Path("outputs/splits").mkdir(
    parents=True,
    exist_ok=True
)

X_train.assign(churned=y_train).to_csv(
    "outputs/splits/train.csv",
    index=False
)

X_val.assign(churned=y_val).to_csv(
    "outputs/splits/validation.csv",
    index=False
)

X_test.assign(churned=y_test).to_csv(
    "outputs/splits/test.csv",
    index=False
)

print("\nAll three datasets saved successfully!")

# ==========================================
# STEP 7: VERIFY DATA SPLIT
# ==========================================

print("\n========== CLASS DISTRIBUTION ==========")

print("\nTraining:")
print(y_train.value_counts())

print("\nValidation:")
print(y_val.value_counts())

print("\nTesting:")
print(y_test.value_counts())

print("\nData splitting completed successfully!")