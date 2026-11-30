import pandas as pd

sub = pd.read_csv("data/raw/subscribers.csv")
rec = pd.read_csv("data/raw/recharges.csv")

print("\n--- CITY VALUES ---")
print(sub["city"].value_counts().to_string())

print("\n--- AUTO RENEW VALUES ---")
print(sub["auto_renew"].value_counts().to_string())

print("\n--- PAYMENT MODE VALUES ---")
print(sub["payment_mode"].value_counts(dropna=False).to_string())

print("\n--- CLOSURE REQUEST VALUES ---")
print(sub["closure_request_logged"].value_counts().to_string())

print("\n--- RECHARGE STATUS VALUES ---")
print(rec["status"].value_counts().to_string())

print("\n--- RECHARGE AMOUNT EXAMPLES ---")
print(rec["amount_inr"].value_counts().head(30).to_string())

print("\n--- RECHARGE CHANNEL VALUES ---")
print(rec["channel"].value_counts().to_string())