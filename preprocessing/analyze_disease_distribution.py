import pandas as pd
from pathlib import Path

# Load dataset
project_root = Path(__file__).resolve().parents[1]

file_path = (
    project_root
    / "datasets"
    / "original"
    / "SmartLivestock_Livestock_Disease_Dataset.csv"
)

df = pd.read_csv(file_path)

print("\nSMARTLIVESTOCK - DISEASE DISTRIBUTION ANALYSIS")
print("=" * 55)

# 1. Disease distribution by animal
print("\n1. DISEASE DISTRIBUTION BY ANIMAL")
print("-" * 45)

distribution = pd.crosstab(
    df["Animal"],
    df["Disease"]
)

print(distribution)

# 2. Disease percentages by animal
print("\n2. DISEASE PERCENTAGES BY ANIMAL")
print("-" * 45)

percentage = pd.crosstab(
    df["Animal"],
    df["Disease"],
    normalize="index"
) * 100

print(percentage.round(2))

# 3. Missing animal-disease combinations
print("\n3. MISSING DISEASE COMBINATIONS")
print("-" * 45)

for animal in df["Animal"].unique():

    animal_diseases = df[df["Animal"] == animal]["Disease"].unique()

    missing = set(df["Disease"].unique()) - set(animal_diseases)

    if missing:
        print(animal, ":", missing)
    else:
        print(animal, ": All diseases represented")

# 4. Final summary
print("\n4. FINAL SUMMARY")
print("-" * 45)

print("Total animal species:", df["Animal"].nunique())
print("Total diseases:", df["Disease"].nunique())

print("\nANALYSIS COMPLETED")
print("=" * 55)