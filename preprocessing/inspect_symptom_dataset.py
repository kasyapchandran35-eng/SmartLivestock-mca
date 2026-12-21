import pandas as pd
import re

# Load dataset
file_path = "datasets/original/train-00000-of-00001.parquet"

df = pd.read_parquet(file_path)

print("\nSMARTLIVESTOCK - DETAILED DATASET ANALYSIS")
print("=" * 50)

# 1. Check duplicate records
print("\n1. DUPLICATE RECORDS")
print("-" * 30)

duplicates = df[df.duplicated(keep=False)]

if duplicates.empty:
    print("No duplicate records found.")
else:
    print(duplicates.to_string(index=False))

# 2. Extract animal species from symptoms
print("\n2. ANIMAL SPECIES DISTRIBUTION")
print("-" * 30)

def extract_species(text):
    match = re.match(r"^\s*([a-zA-Z]+)\s*:", str(text))
    return match.group(1).lower() if match else "unknown"

df["Animal"] = df["Symptoms"].apply(extract_species)

print(df["Animal"].value_counts())

# 3. Disease distribution
print("\n3. DISEASE DISTRIBUTION")
print("-" * 30)

print(df["Disease Name"].value_counts().to_string())

# 4. Records per disease
print("\n4. DISEASE RECORD SUMMARY")
print("-" * 30)

counts = df["Disease Name"].value_counts()

print("Diseases with only 1 record:", (counts == 1).sum())
print("Diseases with 2-5 records:", ((counts >= 2) & (counts <= 5)).sum())
print("Diseases with more than 5 records:", (counts > 5).sum())

# 5. Final summary
print("\n5. SPECIES AND DISEASE SUMMARY")
print("-" * 30)

print("Total records:", len(df))
print("Unique diseases:", df["Disease Name"].nunique())
print("Unique species:", df["Animal"].nunique())

print("\nANALYSIS COMPLETED")