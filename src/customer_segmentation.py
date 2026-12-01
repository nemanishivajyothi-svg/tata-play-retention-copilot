import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# Create outputs folder
Path("outputs").mkdir(exist_ok=True)

# Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Features used for clustering
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# --------------------------------
# 1. Evaluate K from 2 to 8
# --------------------------------

results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    results.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette_score(X_scaled, labels)
    })


evaluation = pd.DataFrame(results)

evaluation.to_csv(
    "outputs/kmeans_evaluation.csv",
    index=False
)

print("\nK-MEANS EVALUATION")
print(evaluation.round(3).to_string(index=False))


# --------------------------------
# 2. Choose final K = 4
# --------------------------------

final_k = 4

kmeans = KMeans(
    n_clusters=final_k,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)


# --------------------------------
# 3. Create cluster profiles
# --------------------------------

profile = df.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).round(3)

profile["churn_rate"] = profile["churn_rate"] * 100

print("\nFINAL K=4 SEGMENT PROFILES")
print(profile)


# --------------------------------
# 4. Assign business names
# --------------------------------

# Highest churn segment = At-Risk
at_risk_id = profile["churn_rate"].idxmax()

# Highest recharge segment = Premium
premium_id = profile["mean_recharge"].idxmax()

# Remaining segments
other_ids = [
    segment_id
    for segment_id in profile.index
    if segment_id not in [at_risk_id, premium_id]
]

# Name remaining segments by weekly viewing hours
other_ids = sorted(
    other_ids,
    key=lambda segment_id: profile.loc[segment_id, "mean_hours"]
)

segment_names = {
    at_risk_id: "At-Risk",
    premium_id: "Premium",
    other_ids[0]: "Low Engagement",
    other_ids[1]: "Regular Viewers"
}

df["segment_name"] = df["segment_id"].map(segment_names)

profile["segment_name"] = profile.index.map(segment_names)

print("\nNAMED SEGMENTS")
print(profile)


# --------------------------------
# 5. Recommended actions
# --------------------------------

actions = {
    "At-Risk": "Contact subscribers and offer suitable retention support.",
    "Premium": "Provide loyalty benefits and premium plan offers.",
    "Low Engagement": "Encourage viewing through relevant content offers.",
    "Regular Viewers": "Maintain engagement with personalized recommendations."
}

print("\nSEGMENT RECOMMENDATIONS")

for segment_id, row in profile.iterrows():

    name = row["segment_name"]

    print(f"\n{name}:")
    print(actions[name])


# --------------------------------
# 6. Save segments.csv
# --------------------------------

segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv(
    "outputs/segments.csv",
    index=False
)

print("\nsegments.csv saved successfully!")

print("Total subscribers:", len(segments))


# --------------------------------
# 7. Assign a new subscriber manually
# --------------------------------

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale using the same fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate distances to every centroid
distances = kmeans.transform(new_scaled)[0]

print("\nNEW SUBSCRIBER CENTROID DISTANCES")

for cluster_id, distance in enumerate(distances):

    print(
        f"Cluster {cluster_id} "
        f"({segment_names[cluster_id]}): "
        f"{distance:.4f}"
    )

# Find nearest centroid manually
nearest_cluster = int(np.argmin(distances))

# Confirm using predict
predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("\nMANUAL ASSIGNMENT")
print("Nearest cluster:", nearest_cluster)
print("Segment name:", segment_names[nearest_cluster])
print("Nearest distance:", round(distances[nearest_cluster], 4))

print("\nKMEANS PREDICTION")
print("Predicted cluster:", predicted_cluster)

print(
    "Manual assignment agrees with predict:",
    nearest_cluster == predicted_cluster
)