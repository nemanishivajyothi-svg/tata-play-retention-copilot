import sqlite3
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: CREATE DATABASE FOLDER
# ==========================================

Path("data").mkdir(parents=True, exist_ok=True)

# ==========================================
# STEP 2: LOAD CLEANED CSV FILES
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

print("Cleaned CSV files loaded successfully.")

# ==========================================
# STEP 3: CREATE SQLITE DATABASE
# ==========================================

database_path = "data/tataplay.db"

connection = sqlite3.connect(database_path)

# ==========================================
# STEP 4: CREATE DATABASE TABLES
# ==========================================

subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)

# ==========================================
# STEP 5: VERIFY DATABASE TABLES
# ==========================================

cursor = connection.cursor()

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type='table'
""")

tables = cursor.fetchall()

print("\nDatabase tables created:")

for table in tables:
    print("-", table[0])

# ==========================================
# STEP 6: CHECK TABLE ROW COUNTS
# ==========================================

print("\n========== DATABASE SUMMARY ==========")

for table_name in ["subscribers", "recharges", "plans"]:

    cursor.execute(
        f"SELECT COUNT(*) FROM {table_name}"
    )

    count = cursor.fetchone()[0]

    print(f"{table_name}: {count} rows")

# ==========================================
# STEP 7: CLOSE CONNECTION
# ==========================================

connection.close()

print("\nSQLite database created successfully!")
print("Database location:", database_path)
