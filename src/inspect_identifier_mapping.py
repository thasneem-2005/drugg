
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 1. Inspect Monarch MONDO-DOID mapping
path = ROOT / "data/raw/Monarch/mondo_exactmatch_doid.sssom.tsv"

mapping = pd.read_csv(path, sep="\t", comment="#", low_memory=False)

print("\nMONDO-DOID MAPPING")
print("Columns:", mapping.columns.tolist())
print(mapping.head(10).to_string(index=False))

# 2. Inspect disease identifiers in original PrimeKG
primekg_path = ROOT / "data/raw/primekg.csv"

disease_ids = set()
disease_names = set()

for chunk in pd.read_csv(primekg_path, chunksize=300000, low_memory=False):
    for side in ["x", "y"]:
        mask = chunk[f"{side}_type"] == "disease"
        disease_ids.update(
            chunk.loc[mask, f"{side}_id"].dropna().astype(str)
        )
        disease_names.update(
            chunk.loc[mask, f"{side}_name"].dropna().astype(str)
        )

print("\nPRIMEKG DISEASE IDENTIFIERS")
print("Unique IDs:", len(disease_ids))
print("Sample IDs:", list(sorted(disease_ids))[:30])

print("\nIDs containing MONDO:")
print([x for x in disease_ids if "MONDO" in x][:20])

print("\nIDs containing DOID:")
print([x for x in disease_ids if "DOID" in x][:20])

print("\nSample disease names:")
print(list(sorted(disease_names))[:30])

# 3. Inspect drug name overlap
nodes = pd.read_csv(ROOT / "data/graph/node_mapping.csv")

dc_path = ROOT / "data/raw/DrugCentral/drug.target.interaction.tsv.gz"
dc = pd.read_csv(dc_path, sep="\t", compression="gzip", low_memory=False)

primekg_drugs = set(
    nodes.loc[nodes["kind"] == "drug", "node_name"]
    .dropna().astype(str).str.strip().str.lower()
)

dc_drugs = set(
    dc["DRUG_NAME"].dropna().astype(str).str.strip().str.lower()
)

overlap = primekg_drugs & dc_drugs

print("\nDRUG NAME OVERLAP")
print("PrimeKG unique drug names:", len(primekg_drugs))
print("DrugCentral unique drug names:", len(dc_drugs))
print("Exact normalized name matches:", len(overlap))
print("Sample matches:", sorted(overlap)[:40])

print("\nINSPECTION COMPLETE")
