import pandas as pd
from pathlib import Path

Path("data/processed").mkdir(parents=True, exist_ok=True)

# Load raw data
sub = pd.read_csv("data/raw/subscribers.csv")
rec = pd.read_csv("data/raw/recharges.csv")

# Remove exact duplicate rows
sub = sub.drop_duplicates()

sub.loc[
    (sub["age"] < 10) | (sub["age"] > 100),
    "age"
] = pd.NA

sub["payment_mode"] = sub["payment_mode"].fillna("Unknown")
sub["age"] = sub["age"].fillna(sub["age"].median())

rec = rec.drop_duplicates()

# Clean city names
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

sub["city"] = sub["city"].str.strip().str.lower().map(city_map)

# Clean auto renew
sub["auto_renew"] = (
    sub["auto_renew"]
    .str.strip()
    .str.lower()
    .map({"yes": "Yes", "y": "Yes", "no": "No", "n": "No"})
)

# Clean recharge status
rec["status"] = rec["status"].str.strip().str.lower()

# Clean recharge amount
rec["amount_inr"] = (
    rec["amount_inr"]
    .str.replace("INR", "", regex=False)
    .str.strip()
)

rec["amount_inr"] = pd.to_numeric(
    rec["amount_inr"], errors="coerce"
)

# Save cleaned data
sub.to_csv("data/processed/subscribers_clean.csv", index=False)
rec.to_csv("data/processed/recharges_clean.csv", index=False)

print("Subscribers cleaned:", sub.shape)
print("Recharges cleaned:", rec.shape)

print("\nRemaining missing values:")
print(sub.isnull().sum())

print("\nRecharge amount missing:")
print(rec["amount_inr"].isna().sum())

print("\nCity values:")
print(sub["city"].value_counts())

print("\nAuto renew values:")
print(sub["auto_renew"].value_counts())

print("\nRecharge status values:")
print(rec["status"].value_counts())