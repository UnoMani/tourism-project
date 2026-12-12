"""Step 1 - Data registration.

Reads tourism.csv from the repository data folder, validates that every expected
column is present, and prints a short summary. Exits with an error if validation fails,
which stops the GitHub Actions pipeline before any later job runs.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "tourism_project" / "data" / "tourism.csv"

EXPECTED_COLUMNS = [
    "Unnamed: 0", "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"ERROR: dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        sys.exit(f"ERROR: missing expected columns: {missing}")
    if not set(df["ProdTaken"].unique()) <= {0, 1}:
        sys.exit("ERROR: target column ProdTaken must contain only 0/1")

    print("Dataset registered successfully")
    print(f"  Path          : {DATA_PATH.relative_to(ROOT)}")
    print(f"  Rows, columns : {df.shape}")
    print(f"  Extra columns : {extra if extra else 'none'}")
    print(f"  Missing values: {int(df.isna().sum().sum())}")
    print(f"  Duplicate rows: {int(df.duplicated().sum())}")
    print("\nTarget distribution (ProdTaken):")
    print(df["ProdTaken"].value_counts().to_string())
    print("\nColumn types:")
    print(df.dtypes.to_string())


if __name__ == "__main__":
    main()
