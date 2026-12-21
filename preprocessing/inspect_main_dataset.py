import pandas as pd
from pathlib import Path

# ==========================================
# SMARTLIVESTOCK - MAIN DATASET INSPECTION
# ==========================================

print("\nSMARTLIVESTOCK - MAIN DATASET ANALYSIS")
print("=" * 50)

# Get project root directory
project_root = Path(__file__).resolve().parents[1]

# Dataset location
file_path = project_root / "datasets" / "original" / "SmartLivestock_Livestock_Disease_Dataset.csv"

# Check file existence
if not file_path.exists():
    print("\nERROR: Dataset file not found!")
    print("Expected location:", file_path)
    raise SystemExit

# Load dataset
df = pd.read_csv(file_path)

print("\n1. DATASET OVERVIEW")
print("-" * 30)

print("Total records:", df.shape[0])
print("Total columns:", df.shape[1])

# Display first records
print("\n2. FIRST 10 RECORDS")
print("-" * 30)

print(df.head(10).to_string(index=False))

# Column information
print("\n3. COLUMN INFORMATION")
print("-" * 30)

print(df.dtypes)

# Missing values
print("\n4. MISSING VALUES")
print("-" * 30)

print(df.isnull().sum())

# Duplicate records
print("\n5. DUPLICATE RECORDS")
print("-" * 30)

print("Total duplicates:", df.duplicated().sum())

# Animal distribution
print("\n6. ANIMAL DISTRIBUTION")
print("-" * 30)

print(df["Animal"].value_counts().to_string())

# Disease distribution
print("\n7. DISEASE DISTRIBUTION")
print("-" * 30)

print(df["Disease"].value_counts().to_string())

# Numerical summary
print("\n8. NUMERICAL DATA SUMMARY")
print("-" * 30)

print(df[["Age", "Temperature"]].describe())

# Unique values
print("\n9. UNIQUE VALUES")
print("-" * 30)

for column in df.columns:
    print(column, ":", df[column].nunique())

# Final summary
print("\n10. FINAL SUMMARY")
print("-" * 30)

print("Total records:", len(df))
print("Total animals:", df["Animal"].nunique())
print("Total diseases:", df["Disease"].nunique())

print("\nDATASET INSPECTION COMPLETED")
print("=" * 50)