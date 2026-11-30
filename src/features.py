import pandas as pd
from pathlib import Path


def build_features(subscribers, recharges, as_of_date="2026-03-31"):

    # Set analysis date
    cutoff_date = pd.Timestamp(as_of_date)
    start_date = cutoff_date - pd.DateOffset(months=6)

    # Copy input data
    sub = subscribers.copy()
    rec = recharges.copy()

    # Convert recharge dates
    rec["recharge_date"] = pd.to_datetime(
        rec["recharge_date"],
        errors="coerce"
    )

    # Keep recharge records from the last six months
    rec_6m = rec[
        (rec["recharge_date"] > start_date) &
        (rec["recharge_date"] <= cutoff_date)
    ].copy()

    # Count successful recharges
    success_counts = (
        rec_6m[rec_6m["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # Count failed recharges
    failed_counts = (
        rec_6m[rec_6m["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Find last successful recharge date
    last_success = (
        rec_6m[rec_6m["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    # Merge features with subscriber data
    features = sub.merge(
        success_counts,
        on="subscriber_id",
        how="left"
    )

    features = features.merge(
        failed_counts,
        on="subscriber_id",
        how="left"
    )

    features = features.merge(
        last_success,
        on="subscriber_id",
        how="left"
    )

    # Subscribers without recharges get zero counts
    features["n_success_6m"] = (
        features["n_success_6m"].fillna(0).astype(int)
    )

    features["n_failed_6m"] = (
        features["n_failed_6m"].fillna(0).astype(int)
    )

    # Calculate recency in days
    features["recency_days"] = (
        cutoff_date - features["last_success_date"]
    ).dt.days

    # Remove temporary column
    features.drop(
        columns=["last_success_date"],
        inplace=True
    )

    return features


if __name__ == "__main__":

    # Load cleaned datasets
    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    recharges = pd.read_csv(
        "data/clean/recharges.csv"
    )

    # Generate features
    features = build_features(
        subscribers,
        recharges
    )

    # Create output folder
    Path("outputs").mkdir(
        parents=True,
        exist_ok=True
    )

    # Save feature dataset
    features.to_csv(
        "outputs/features.csv",
        index=False
    )

    print("\n========== FEATURE ENGINEERING RESULTS ==========")

    print("\nDataset shape:")
    print(features.shape)

    print("\nNew features:")
    print(
        features[
            [
                "n_success_6m",
                "n_failed_6m",
                "recency_days"
            ]
        ].head()
    )

    print("\nMissing recency values:")
    print(features["recency_days"].isna().sum())

    print("\nFeature dataset saved successfully!")