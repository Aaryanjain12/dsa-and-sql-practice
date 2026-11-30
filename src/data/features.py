import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

def extract_features() -> pd.DataFrame:
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing. Check your .env file.")
    
    engine = create_engine(DATABASE_URL)
    query = "SELECT * FROM vw_credit_features ORDER BY client_id;"
    
    print("Querying vw_credit_features from PostgreSQL...")
    df = pd.read_sql(query, engine)
    
    os.makedirs("data/processed", exist_ok=True)
    output_path = "data/processed/credit_features.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {df.shape[0]} rows and {df.shape[1]} columns to {output_path}")
    return df

if __name__ == "__main__":
    extract_features()