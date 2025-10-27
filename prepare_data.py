# prepare_data.py
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def load_and_merge(x_train_path="X_train.csv", x_test_path="X_test.csv",
                   y_train_path="y_train.csv", y_test_path="y_test.csv"):
    # Load files without headers
    X_train = pd.read_csv(x_train_path, header=None, names=["message"], encoding='utf-8', dtype=str)
    X_test  = pd.read_csv(x_test_path,  header=None, names=["message"], encoding='utf-8', dtype=str)
    y_train = pd.read_csv(y_train_path, header=None, names=["category"], encoding='utf-8', dtype=str)
    y_test  = pd.read_csv(y_test_path,  header=None, names=["category"], encoding='utf-8', dtype=str)

    # concat
    train = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    test  = pd.concat([X_test.reset_index(drop=True),  y_test.reset_index(drop=True)], axis=1)
    df = pd.concat([train, test], ignore_index=True)
    return df

def augment_metadata(df, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    df = df.copy()
    # clean
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ticket ids
    df["ticket_id"] = ["TKT-" + str(1000 + i) for i in range(len(df))]

    # synthetic departments (these are demo assignment; final department will be predicted by zero-shot too)
    departments = ["IT Support", "Network", "HR", "Finance", "Operations", "Security", "Admin"]
    df["department"] = np.random.choice(departments, size=len(df))

    # priority distribution (skewed realistic)
    df["priority"] = np.random.choice(["Low", "Medium", "High", "Critical"], size=len(df), p=[0.45,0.30,0.20,0.05])

    # status
    df["status"] = np.random.choice(["Open", "In Progress", "Resolved", "Closed"], size=len(df), p=[0.2,0.35,0.3,0.15])

    # created_at random dates in last 365 days
    start_date = datetime.now() - timedelta(days=365)
    df["created_at"] = [ (start_date + timedelta(days=random.randint(0,365))).strftime("%Y-%m-%d") for _ in range(len(df)) ]

    # reorder
    cols = ["ticket_id", "message", "category", "department", "priority", "status", "created_at"]
    df = df[cols]
    return df

if __name__ == "__main__":
    print("Loading and merging raw files...")
    df = load_and_merge("X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv")
    print(f"Raw merged rows (before clean): {len(df)}")

    df = augment_metadata(df)
    print(f"Rows after cleaning & augmentation: {len(df)}")
    out_file = "workflow_data.csv"
    df.to_csv(out_file, index=False, encoding='utf-8')
    print(f"Saved augmented dataset to '{out_file}'")
