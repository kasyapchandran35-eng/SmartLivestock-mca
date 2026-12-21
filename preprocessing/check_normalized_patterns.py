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

print("\nSMARTLIVESTOCK - NORMALIZED SYMPTOM ANALYSIS")
print("=" * 60)

symptom_columns = [
    "Symptom 1",
    "Symptom 2",
    "Symptom 3"
]

# Normalize symptoms by sorting them alphabetically
# This makes symptom order irrelevant.

df["Symptom_Pattern"] = df[symptom_columns].apply(
    lambda row: " | ".join(
        sorted(str(value).strip().lower() for value in row)
    ),
    axis=1
)

# 1. Count unique combinations
print("\n1. NORMALIZED SYMPTOM COMBINATIONS")

unique_patterns = df.groupby(
    ["Animal", "Symptom_Pattern"]
).ngroups

print("Total normalized combinations:", unique_patterns)

# 2. Find patterns associated with multiple diseases
print("\n2. CONFLICTING DISEASE LABELS")

disease_counts = (
    df.groupby(["Animal", "Symptom_Pattern"])["Disease"]
    .nunique()
    .reset_index(name="Disease_Count")
)

conflicts = disease_counts[
    disease_counts["Disease_Count"] > 1
]

print("Conflicting combinations:", len(conflicts))

# 3. Display conflicting examples
if len(conflicts) > 0:

    examples = df.merge(
        conflicts[["Animal", "Symptom_Pattern"]],
        on=["Animal", "Symptom_Pattern"],
        how="inner"
    )

    print("\nCONFLICTING RECORD EXAMPLES:")

    print(
        examples[
            [
                "Animal",
                "Age",
                "Temperature",
                "Symptom_Pattern",
                "Disease"
            ]
        ].head(30).to_string(index=False)
    )

else:
    print("No conflicting combinations found.")

# 4. Final summary
print("\n4. SUMMARY")

print("Total records:", len(df))
print("Unique normalized combinations:", unique_patterns)
print("Conflicting combinations:", len(conflicts))

print("\nANALYSIS COMPLETED")
print("=" * 60)