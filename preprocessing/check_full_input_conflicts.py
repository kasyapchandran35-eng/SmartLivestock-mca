import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

file_path = (
    project_root
    / "datasets"
    / "original"
    / "SmartLivestock_Livestock_Disease_Dataset.csv"
)

df = pd.read_csv(file_path)

symptoms = ["Symptom 1", "Symptom 2", "Symptom 3"]

# Normalize symptom order
df["Symptom_Pattern"] = df[symptoms].apply(
    lambda row: " | ".join(
        sorted(str(x).strip().lower() for x in row)
    ),
    axis=1
)

inputs = [
    "Animal",
    "Age",
    "Temperature",
    "Symptom_Pattern"
]

# Find conflicting complete inputs
conflicts = (
    df.groupby(inputs)["Disease"]
    .nunique()
)

conflicts = conflicts[conflicts > 1]

# Calculate repeated inputs
input_counts = df.groupby(inputs).size()

print("\nSMARTLIVESTOCK - INPUT CONFLICT SUMMARY")
print("=" * 45)

print("Total records:", len(df))
print("Unique complete inputs:", len(input_counts))
print("Repeated complete inputs:", (input_counts > 1).sum())
print("Conflicting complete inputs:", len(conflicts))

print("\nRESULT:")

if len(conflicts) == 0:
    print("No identical complete inputs have different disease labels.")
else:
    print("Some identical complete inputs have different disease labels.")

print("\nANALYSIS COMPLETED")
print("=" * 45)