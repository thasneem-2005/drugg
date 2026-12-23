
import pandas as pd
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def normalize(value):
    if pd.isna(value):
        return ""
    value = str(value).lower().strip()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())

nodes = pd.read_csv(ROOT / "data/graph/node_mapping.csv")

diseases = nodes[nodes["kind"] == "disease"].copy()
diseases["normalized"] = diseases["node_name"].apply(normalize)

monarch_path = ROOT / "data/raw/Monarch/causal_gene_to_disease_association.all.tsv.gz"
monarch = pd.read_csv(monarch_path, sep="\t", compression="gzip", low_memory=False)

monarch_diseases = monarch[
    monarch["subject_taxon"].astype("string") == "NCBITaxon:9606"
][["object", "object_label"]].drop_duplicates().copy()

monarch_diseases["normalized"] = monarch_diseases["object_label"].apply(normalize)

primekg_names = set(diseases["normalized"])
monarch_diseases = monarch_diseases[monarch_diseases["normalized"] != ""]

matches = monarch_diseases[
    monarch_diseases["normalized"].isin(primekg_names)
]

print("\nDISEASE NAME MATCHING")
print("PrimeKG disease nodes:", len(diseases))
print("Unique Monarch diseases:", len(monarch_diseases))
print("Exact normalized name matches:", len(matches))
print("Unmatched Monarch diseases:", len(monarch_diseases) - len(matches))

print("\nSAMPLE MATCHES")
print(matches[["object", "object_label"]].head(30).to_string(index=False))

print("\nSAMPLE UNMATCHED DISEASES")
unmatched = monarch_diseases[
    ~monarch_diseases["normalized"].isin(primekg_names)
]
print(unmatched[["object", "object_label"]].head(20).to_string(index=False))

print("\nPRIMEKG DISEASE NODE EXAMPLES")
print(
    diseases[["node_id", "node_name", "source"]]
    .head(15).to_string(index=False)
)
