import pandas as pd

files = {
    "subscribers": "data/raw/subscribers.csv",
    "recharges": "data/raw/recharges.csv"
}

for name, path in files.items():
    df = pd.read_csv(path)

    print("\n" + "=" * 50)
    print(f"{name.upper()} DATA AUDIT")
    print("=" * 50)

    print("\nShape:")
    print(df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().sum() / len(df) * 100).round(2)
    })
    print(missing)

    print("\nExact Duplicate Rows:")
    print(df.duplicated().sum())

    print("\nDistinct Subscriber IDs:")
    print(df["subscriber_id"].nunique())

    if name == "subscribers":
        print("\nInvalid Ages:")
        print(((df["age"] < 10) | (df["age"] > 100)).sum())

        print("\nDistinct City Spellings:")
        print(df["city"].nunique())

        print("\nDistinct Auto Renew Spellings:")
        print(df["auto_renew"].nunique())

    if name == "recharges":
        print("\nNon-numeric Recharge Amounts:")
        amounts = pd.to_numeric(df["amount_inr"], errors="coerce")
        print(amounts.isna().sum())

        print("\nDistinct Status Spellings:")
        print(df["status"].nunique())