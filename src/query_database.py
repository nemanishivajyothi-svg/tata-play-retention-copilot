import sqlite3
import pandas as pd

# ==========================================
# STEP 1: CONNECT TO DATABASE
# ==========================================

connection = sqlite3.connect("data/tataplay.db")

print("Connected to Tata Play database successfully!")

# ==========================================
# STEP 2: READ SQL QUERIES
# ==========================================

with open("sql/queries.sql", "r") as file:
    sql_content = file.read()

queries = [
    query.strip()
    for query in sql_content.split(";")
    if query.strip()
]

print("\nTotal SQL queries found:", len(queries))

# ==========================================
# STEP 3: EXECUTE QUERY 1
# ==========================================

print("\n========== QUERY 1: REVENUE BY PLAN ==========")

q1 = pd.read_sql_query(queries[0], connection)

print(q1.to_string(index=False))

# ==========================================
# STEP 4: EXECUTE QUERY 2
# ==========================================

print("\n========== QUERY 2: NEVER RECHARGED ==========")

q2 = pd.read_sql_query(queries[1], connection)

print(q2.to_string(index=False))

print("\nTotal subscribers who never successfully recharged:", len(q2))

print(
    "Subscribers with zero tenure:",
    (q2["tenure_months"] == 0).sum()
)

# ==========================================
# STEP 5: EXECUTE QUERY 3
# ==========================================

print("\n========== QUERY 3: CITY-WISE RANKING ==========")

q3 = pd.read_sql_query(queries[2], connection)

print(q3.to_string(index=False))

print("\nNumber of top-ranked subscribers in each city:")

print(
    q3[q3["revenue_rank"] == 1]
    .groupby("city")
    .size()
)

print("\nNumber of ROW_NUMBER winners in each city:")

print(
    q3[q3["row_number_rank"] == 1]
    .groupby("city")
    .size()
)

# ==========================================
# STEP 6: EXECUTE QUERY 4
# ==========================================

print("\n========== QUERY 4: RUNNING REVENUE TOTAL ==========")

q4 = pd.read_sql_query(queries[3], connection)

print(q4.to_string(index=False))

if not q4.empty:
    print("\nFinal running total:", q4["running_total"].iloc[-1])

# ==========================================
# STEP 7: CLOSE DATABASE
# ==========================================

connection.close()

print("\nAll four SQL queries executed successfully!")