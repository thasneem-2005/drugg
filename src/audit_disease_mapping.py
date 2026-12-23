import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROCESSED_DIR

nodes = pd.read_csv(PROCESSED_DIR / "nodes.csv")

diseases = nodes[nodes["kind"] == "Disease"].copy()

print("Total disease nodes:", len(diseases))

# ID breakdown
print("\nDisease ID breakdown:")

print(
    diseases["id"].str.startswith("Disease::").sum(),
    "Hetionet DOID-style nodes"
)

print(
    diseases["id"].str.startswith("MONDO:").sum(),
    "MONDO nodes"
)

# Duplicate disease names
duplicates = diseases[
    diseases["name"].str.lower().duplicated(keep=False)
]

print("\nDuplicate disease names:", len(duplicates))

if not duplicates.empty:
    print(duplicates.sort_values("name").to_string(index=False))

# Alzheimer verification
print("\nAlzheimer disease verification:")

alzheimer = diseases[
    diseases["name"].str.contains("alzheimer", case=False, na=False)
]

print(
    alzheimer[["id", "name"]]
    .sort_values("name")
    .to_string(index=False)
)

# Check expected IDs
print("\nExpected mapping checks:")

for disease_id in ["Disease::DOID:10652", "DOID:10652", "DOID:0080348"]:
    result = diseases[diseases["id"] == disease_id]

    if not result.empty:
        print("FOUND:", disease_id, "-", result.iloc[0]["name"])
    else:
        print("NOT FOUND:", disease_id)

print("\nAudit completed!")