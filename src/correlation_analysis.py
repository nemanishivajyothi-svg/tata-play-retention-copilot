import pandas as pd

# Load feature dataset
df = pd.read_csv("outputs/features.csv")

# Select required columns
columns = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# Calculate correlation matrix
correlation_matrix = df[columns].corr()

print("\nCORRELATION MATRIX")
print("=" * 60)
print(correlation_matrix.round(3))

# Find highly correlated feature pairs
print("\nHIGHLY CORRELATED FEATURES (Absolute correlation > 0.9)")
print("=" * 60)

for i in range(len(columns)):
    for j in range(i + 1, len(columns)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                f"{columns[i]} and {columns[j]}: "
                f"{correlation:.3f}"
            )

# Save correlation matrix
correlation_matrix.to_csv("outputs/correlation_matrix.csv")

print("\nCorrelation matrix saved successfully!")