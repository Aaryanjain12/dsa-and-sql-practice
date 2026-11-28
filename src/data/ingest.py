import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, types
from ucimlrepo import fetch_ucirepo

# 1. Load database credentials from .env
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing. Check your .env file.")

# Clean column names matching the UCI dataset schema
COLUMN_NAMES = [
    "limit_bal", "sex", "education", "marriage", "age",
    "pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6",
    "bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6",
    "pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6",
    "default_next_month"
]

def run_ingestion():
    print("1. Fetching Default of Credit Card Clients dataset from UCI...")
    dataset = fetch_ucirepo(id=350)
    
    # Combine features and target into one DataFrame
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    df.columns = COLUMN_NAMES

    # 2. Save untouched raw snapshot locally
    os.makedirs("data/raw", exist_ok=True)
    raw_path = "data/raw/credit_default_raw.csv"
    df.to_csv(raw_path, index=False)
    print(f"2. Saved raw backup ({len(df)} rows) to {raw_path}")

    # 3. Define strict PostgreSQL column data types
    money_cols = (
        ["limit_bal"]
        + [f"bill_amt{i}" for i in range(1, 7)]
        + [f"pay_amt{i}" for i in range(1, 7)]
    )
    int_cols = [col for col in COLUMN_NAMES if col not in money_cols]

    dtype_mapping = {col: types.Numeric(12, 2) for col in money_cols}
    dtype_mapping.update({col: types.SmallInteger() for col in int_cols})

    # 4. Load into PostgreSQL
    print("3. Connecting to PostgreSQL and loading table 'credit_applications'...")
    engine = create_engine(DATABASE_URL)
    df.to_sql(
        name="credit_applications",
        con=engine,
        if_exists="replace",
        index=True,
        index_label="client_id",
        dtype=dtype_mapping,
        chunksize=5000
    )
    print("4. Success! Loaded 30,000 rows into PostgreSQL table 'credit_applications'.")

if __name__ == "__main__":
    run_ingestion()