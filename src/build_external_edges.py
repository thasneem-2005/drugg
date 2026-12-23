
import pandas as pd
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def normalize(value):
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


# --------------------------------------------------
# LOAD PRIMEKG NODE MAPPING
# --------------------------------------------------

nodes = pd.read_csv(ROOT / "data/graph/node_mapping.csv")

def make_unique_lookup(frame, key_column):
    grouped = {}

    for _, row in frame.iterrows():
        key = normalize(row[key_column])
        if key:
            grouped.setdefault(key, []).append(row)

    unique = {
        key: rows[0]
        for key, rows in grouped.items()
        if len(rows) == 1
    }

    ambiguous = {
        key for key, rows in grouped.items()
        if len(rows) > 1
    }

    return unique, ambiguous


drug_lookup, ambiguous_drugs = make_unique_lookup(
    nodes[nodes["kind"] == "drug"], "node_name"
)

gene_lookup, ambiguous_genes = make_unique_lookup(
    nodes[nodes["kind"] == "gene/protein"], "node_name"
)

disease_lookup, ambiguous_diseases = make_unique_lookup(
    nodes[nodes["kind"] == "disease"], "node_name"
)

print("PRIMEKG LOOKUPS")
print("Unique drug names:", len(drug_lookup))
print("Unique gene names:", len(gene_lookup))
print("Unique disease names:", len(disease_lookup))
print("Ambiguous drug names:", len(ambiguous_drugs))
print("Ambiguous gene names:", len(ambiguous_genes))
print("Ambiguous disease names:", len(ambiguous_diseases))


# --------------------------------------------------
# DRUGCENTRAL: DRUG -> PROTEIN
# --------------------------------------------------

dc_path = ROOT / "data/raw/DrugCentral/drug.target.interaction.tsv.gz"

dc = pd.read_csv(
    dc_path,
    sep="\t",
    compression="gzip",
    low_memory=False
)

dc = dc[
    dc["ORGANISM"].astype("string").str.lower().eq("homo sapiens")
].copy()

dc["drug_key"] = dc["DRUG_NAME"].apply(normalize)
dc["gene_key"] = dc["GENE"].apply(normalize)

dc_edges = []

for _, row in dc.iterrows():
    drug_key = row["drug_key"]
    gene_key = row["gene_key"]

    if not drug_key or not gene_key:
        continue

    if drug_key in ambiguous_drugs or gene_key in ambiguous_genes:
        continue

    drug = drug_lookup.get(drug_key)
    gene = gene_lookup.get(gene_key)

    if drug is None or gene is None:
        continue

    dc_edges.append({
        "source_index": int(drug["node_index"]),
        "target_index": int(gene["node_index"]),
        "source_node_id": drug["node_id"],
        "target_node_id": gene["node_id"],
        "source_name": drug["node_name"],
        "target_name": gene["node_name"],
        "relation": "drugcentral_drug_target",
        "provenance": "DrugCentral",
        "evidence": str(row.get("MOA", "")),
        "source_record_id": str(row["STRUCT_ID"]),
        "action_type": str(row.get("ACTION_TYPE", ""))
    })

dc_edges = pd.DataFrame(dc_edges)

if not dc_edges.empty:
    dc_edges = dc_edges.drop_duplicates(
        subset=["source_index", "target_index", "relation"]
    )


# --------------------------------------------------
# MONARCH: DISEASE -> CAUSAL GENE
# --------------------------------------------------

monarch_path = (
    ROOT / "data/raw/Monarch/"
    "causal_gene_to_disease_association.all.tsv.gz"
)

monarch = pd.read_csv(
    monarch_path,
    sep="\t",
    compression="gzip",
    low_memory=False
)

monarch = monarch[
    monarch["subject_taxon"].astype("string").eq("NCBITaxon:9606")
].copy()

monarch = monarch[
    ~monarch["negated"].astype("string").str.lower().isin(
        ["true", "1", "yes"]
    )
].copy()

monarch["gene_key"] = monarch["subject_label"].apply(normalize)
monarch["disease_key"] = monarch["object_label"].apply(normalize)

monarch_edges = []

for _, row in monarch.iterrows():
    gene_key = row["gene_key"]
    disease_key = row["disease_key"]

    if not gene_key or not disease_key:
        continue

    if gene_key in ambiguous_genes:
        continue

    if disease_key in ambiguous_diseases:
        continue

    gene = gene_lookup.get(gene_key)
    disease = disease_lookup.get(disease_key)

    if gene is None or disease is None:
        continue

    monarch_edges.append({
        "source_index": int(disease["node_index"]),
        "target_index": int(gene["node_index"]),
        "source_node_id": disease["node_id"],
        "target_node_id": gene["node_id"],
        "source_name": disease["node_name"],
        "target_name": gene["node_name"],
        "relation": "monarch_disease_gene",
        "provenance": "Monarch",
        "evidence": str(row.get("predicate", "")),
        "source_record_id": str(row["object"]),
        "action_type": str(row.get("primary_knowledge_source", ""))
    })

monarch_edges = pd.DataFrame(monarch_edges)

if not monarch_edges.empty:
    monarch_edges = monarch_edges.drop_duplicates(
        subset=["source_index", "target_index", "relation"]
    )


# --------------------------------------------------
# SAVE SEPARATE EXTERNAL EDGE FILE
# --------------------------------------------------

frames = [
    frame for frame in [dc_edges, monarch_edges]
    if not frame.empty
]

if frames:
    external_edges = pd.concat(frames, ignore_index=True)
else:
    external_edges = pd.DataFrame()

output_dir = ROOT / "data/processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "external_edges.csv"
external_edges.to_csv(output_path, index=False)

print("\nEXTERNAL INTEGRATION SUMMARY")
print("DrugCentral matched edges:", len(dc_edges))
print("Monarch matched edges:", len(monarch_edges))
print("Total unique external edges:", len(external_edges))

print("\nRELATION COUNTS")
if not external_edges.empty:
    print(external_edges["relation"].value_counts())

print("\nSAMPLE EDGES")
if not external_edges.empty:
    print(
        external_edges[
            ["source_name", "relation", "target_name", "provenance"]
        ].head(15).to_string(index=False)
    )

print("\nSaved:", output_path)
print("\nORIGINAL GRAPH AND MODEL WERE NOT MODIFIED.")
