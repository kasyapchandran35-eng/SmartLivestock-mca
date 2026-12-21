import pandas as pd
from pathlib import Path

# Locate project folder
project_root = Path(__file__).resolve().parents[1]

file_path = (
    project_root
    / "datasets"
    / "original"
    / "SmartLivestock_Livestock_Disease_Dataset.csv"
)

df = pd.read_csv(file_path)

print("\nSMARTLIVESTOCK - SYMPTOM PATTERN ANALYSIS")
print("=" * 55)

# Columns used to identify symptom combinations
symptom_columns = [
    "Animal",
    "Symptom 1",
    "Symptom 2",
    "Symptom 3"
]

# 1. Check repeated symptom combinations
print("\n1. REPEATED SYMPTOM COMBINATIONS")

pattern_counts = (
    df.groupby(symptom_columns)
    .size()
    .reset_index(name="Count")
)

repeated = pattern_counts[pattern_counts["Count"] > 1]

print("Total unique combinations:", len(pattern_counts))
print("Repeated combinations:", len(repeated))

# 2. Check whether identical combinations have different diseases
print("\n2. SYMPTOM COMBINATIONS WITH DIFFERENT DISEASES")

disease_variations = (
    df.groupby(symptom_columns)["Disease"]
    .nunique()
    .reset_index(name="Disease_Count")
)

conflicts = disease_variations[
    disease_variations["Disease_Count"] > 1
]

print("Conflicting combinations:", len(conflicts))

if len(conflicts) > 0:
    print("\nExamples:")
    print(
        df.merge(
            conflicts[symptom_columns],
            on=symptom_columns,
            how="inner"
        ).head(20).to_string(index=False)
    )
else:
    print("No conflicting symptom combinations found.")

# 3. Display sample records
print("\n3. RANDOM SAMPLE RECORDS")

print(df.sample(10, random_state=42).to_string(index=False))

print("\nANALYSIS COMPLETED")
print("=" * 55)