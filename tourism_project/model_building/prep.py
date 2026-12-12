"""Step 2 - Data preparation.

Loads the dataset from the repo, cleans it, drops unnecessary columns, performs a
stratified train/test split and saves Xtrain/Xtest/ytrain/ytest CSVs in the repo root.
The workflow uploads these four files as an artifact for the training job.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "tourism_project" / "data" / "tourism.csv"
TARGET = "ProdTaken"
DROP_COLS = ["Unnamed: 0", "CustomerID"]  # row index + identifier: no predictive value


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=DROP_COLS).drop_duplicates().copy()

    # Fix inconsistent category labels so they match the data dictionary
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
    df["TypeofContact"] = df["TypeofContact"].replace({"Self Enquiry": "Self Inquiry"})
    df["Occupation"] = df["Occupation"].replace({"Free Lancer": "Freelancer"})

    # Strip stray whitespace in text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    return df


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print("Loaded:", df.shape)

    df = clean(df)
    print("After cleaning:", df.shape)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    Xtrain.to_csv(ROOT / "Xtrain.csv", index=False)
    Xtest.to_csv(ROOT / "Xtest.csv", index=False)
    ytrain.to_csv(ROOT / "ytrain.csv", index=False)
    ytest.to_csv(ROOT / "ytest.csv", index=False)

    print(f"Train: {Xtrain.shape}, positive rate {ytrain.mean():.3f}")
    print(f"Test : {Xtest.shape}, positive rate {ytest.mean():.3f}")
    print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")


if __name__ == "__main__":
    main()
