import pandas as pd
import sqlite3
from pathlib import Path

# Create database folder
Path("data/processed").mkdir(parents=True, exist_ok=True)

# Load cleaned CSV files
subscribers = pd.read_csv("data/processed/subscribers_clean.csv")
recharges = pd.read_csv("data/processed/recharges_clean.csv")

# Connect to SQLite database
conn = sqlite3.connect("data/processed/tata_play.db")

# Store data in database tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)

# Verify tables
cursor = conn.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
print("Database tables:", cursor.fetchall())

conn.close()

print("Database created successfully!")