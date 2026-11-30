import pandas as pd
from pathlib import Path
import shutil

# ==========================================
# STEP 1: CREATE OUTPUT FOLDER
# ==========================================

Path("data/clean").mkdir(parents=True, exist_ok=True)

# ==========================================
# STEP 2: LOAD RAW DATA
# ==========================================

sub = pd.read_csv("data/raw/subscribers.csv")
rec = pd.read_csv("data/raw/recharges.csv")

print("Raw data loaded successfully.")

# ==========================================
# STEP 3: REMOVE EXACT DUPLICATES
# ==========================================

sub = sub.drop_duplicates().copy()
rec = rec.drop_duplicates().copy()

# ==========================================
# STEP 4: CLEAN CITY NAMES
# ==========================================

city_map = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

sub["city"] = (
    sub["city"]
    .str.strip()
    .str.lower()
    .map(city_map)
)

# ==========================================
# STEP 5: CLEAN AUTO RENEW VALUES
# ==========================================

sub["auto_renew"] = (
    sub["auto_renew"]
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# ==========================================
# STEP 6: HANDLE INVALID AGES
# ==========================================

sub.loc[
    (sub["age"] < 10) | (sub["age"] > 100),
    "age"
] = pd.NA

# Do not fill missing age or payment_mode values.
# Imputation will be performed in Part B.

# ==========================================
# STEP 7: REMOVE UNKNOWN SUBSCRIBERS
# ==========================================

rec = rec[
    rec["subscriber_id"].isin(sub["subscriber_id"])
].copy()

# ==========================================
# STEP 8: CLEAN RECHARGE STATUS
# ==========================================

rec["status"] = (
    rec["status"]
    .str.strip()
    .str.lower()
)

# ==========================================
# STEP 9: IDENTIFY NON-PLAIN-NUMBER AMOUNTS
# ==========================================

# Preserve original recharge amount values
amount_text = rec["amount_inr"].astype(str).str.strip()

# Only accept values containing plain numbers
valid_amount = amount_text.str.fullmatch(
    r"\d+(\.\d+)?"
)

# Convert non-plain-number values to missing
rec["amount_inr"] = pd.to_numeric(
    amount_text.where(valid_amount),
    errors="coerce"
)

# ==========================================
# STEP 10: REBUILD INVALID AMOUNTS
# ==========================================

monthly_amounts = pd.to_numeric(
    sub.set_index("subscriber_id")["monthly_recharge_inr"],
    errors="coerce"
)

invalid_amounts = rec["amount_inr"].isna()

rebuilt_count = invalid_amounts.sum()

rec["amount_inr"] = rec["amount_inr"].fillna(
    rec["subscriber_id"].map(monthly_amounts)
)

# ==========================================
# STEP 11: CONVERT RECHARGE DATES
# ==========================================

rec["recharge_date"] = pd.to_datetime(
    rec["recharge_date"],
    errors="coerce"
)

# ==========================================
# STEP 12: SAVE CLEANED DATA
# ==========================================

sub.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

rec.to_csv(
    "data/clean/recharges.csv",
    index=False
)

shutil.copy(
    "data/raw/plans.csv",
    "data/clean/plans.csv"
)

# ==========================================
# STEP 13: DISPLAY CLEANING RESULTS
# ==========================================

print("\n========== CLEANING RESULTS ==========")

print("\nSubscribers shape:", sub.shape)
print("Recharges shape:", rec.shape)

print("\nAmounts rebuilt:", rebuilt_count)

print("\nMissing subscriber values:")
print(sub.isna().sum())

print("\nMissing recharge amounts:")
print(rec["amount_inr"].isna().sum())

print("\nCity counts:")
print(sub["city"].value_counts())

print("\nAuto-renew counts:")
print(sub["auto_renew"].value_counts())

print("\nRecharge status counts:")
print(rec["status"].value_counts())

print("\nSuccessful recharge total:")
print(
    rec.loc[
        rec["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nCleaned files saved successfully.")
