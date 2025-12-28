import pandas as pd
import random
from datetime import datetime, timedelta

# Column names from UCI Adult dataset
columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income"
]

# Load raw data (no header)
df = pd.read_csv("data/adult.csv", header=None, names=columns)

# Add timestamp column (last 30 days)
start_date = datetime.now() - timedelta(days=30)
df["timestamp"] = [
    start_date + timedelta(days=random.randint(0, 30))
    for _ in range(len(df))
]

# Save processed dataset
df.to_csv("data/adult_with_timestamp.csv", index=False)

print("✅ adult_with_timestamp.csv created successfully")
