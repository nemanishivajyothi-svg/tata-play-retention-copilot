import sqlite3
import pandas as pd

# Connect to database
conn = sqlite3.connect("data/processed/tata_play.db")

# Query 1: Total subscribers
query1 = "SELECT COUNT(*) AS total_subscribers FROM subscribers"
print("\n1. Total Subscribers:")
print(pd.read_sql_query(query1, conn))

# Query 2: Churn distribution
query2 = """
SELECT churned, COUNT(*) AS subscriber_count
FROM subscribers
GROUP BY churned
"""
print("\n2. Churn Distribution:")
print(pd.read_sql_query(query2, conn))

# Query 3: Subscribers by city
query3 = """
SELECT city, COUNT(*) AS total_subscribers
FROM subscribers
GROUP BY city
ORDER BY total_subscribers DESC
"""
print("\n3. Subscribers by City:")
print(pd.read_sql_query(query3, conn))

# Query 4: Recharge status
query4 = """
SELECT status, COUNT(*) AS total_recharges
FROM recharges
GROUP BY status
"""
print("\n4. Recharge Status:")
print(pd.read_sql_query(query4, conn))

# Query 5: Average recharge amount
query5 = """
SELECT ROUND(AVG(amount_inr), 2) AS average_recharge
FROM recharges
"""
print("\n5. Average Recharge Amount:")
print(pd.read_sql_query(query5, conn))

conn.close()