import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    DRUGCENTRAL_DIR,
    MONARCH_DIR,
    HETIONET_DIR,
    PROCESSED_DIR
)


def normalise(value):
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().lower().split())


def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")

    # Load Hetionet
    nodes_file = HETIONET_DIR / "hetionet-v1.0-nodes.tsv"
    edges_file = HETIONET_DIR / "hetionet-v1.0-edges.sif.gz"

    nodes = pd.read_csv(nodes_file, sep="\t")
    edges = pd.read_csv(edges_file, sep="\t", compression="gzip")

    nodes = nodes.drop_duplicates(subset="id")
    edges = edges.dropna(subset=["source", "target", "metaedge"])

    # Create name-to-ID mappings
    compound_map = {}
    gene_map = {}
    disease_id_to_name = {}

    for _, row in nodes.iterrows():

        name = normalise(row["name"])
        node_id = str(row["id"]).strip()

        if row["kind"] == "Compound" and name:
            compound_map[name] = node_id

        elif row["kind"] == "Gene" and name:
            gene_map[name] = node_id

        elif row["kind"] == "Disease":
            disease_id_to_name[node_id] = row["name"]

    node_records = nodes[["id", "name", "kind"]].to_dict("records")
    edge_records = []

    # Keep essential Hetionet relationships
    selected = edges[edges["metaedge"].isin(["CbG", "CtD", "DaG"])]

    for _, row in selected.iterrows():

        if row["metaedge"] == "CbG":
            relation = "DrugTarget"

        elif row["metaedge"] == "CtD":
            relation = "DrugDisease"

        else:
            relation = "GeneDisease"

        source = row["source"]
        target = row["target"]

        # Convert disease-gene direction into gene-disease
        if row["metaedge"] == "DaG":
            source, target = target, source

        edge_records.append({
            "source": source,
            "target": target,
            "relation": relation
        })

    # Load DrugCentral
    print("Processing DrugCentral...")

    dc_file = next(
        DRUGCENTRAL_DIR.rglob("drug.target.interaction.tsv.gz")
    )

    dc = pd.read_csv(dc_file, sep="\t", compression="gzip")
    dc = dc.dropna(subset=["DRUG_NAME", "GENE"])

    for _, row in dc.iterrows():

        drug_name = normalise(row["DRUG_NAME"])
        gene_name = normalise(row["GENE"])

        if not drug_name or not gene_name:
            continue

        drug_id = compound_map.get(drug_name)

        if drug_id is None:
            struct_id = row["STRUCT_ID"]
            drug_id = f"DrugCentral::{struct_id}"

            node_records.append({
                "id": drug_id,
                "name": str(row["DRUG_NAME"]),
                "kind": "Compound"
            })

        gene_id = gene_map.get(gene_name)

        if gene_id is None:
            gene_id = f"GeneSymbol::{gene_name}"

            node_records.append({
                "id": gene_id,
                "name": str(row["GENE"]),
                "kind": "Gene"
            })

        edge_records.append({
            "source": drug_id,
            "target": gene_id,
            "relation": "DrugTarget"
        })

    # Load MONDO-DOID exact mappings
    print("Loading MONDO-DOID mappings...")

    mapping_file = MONARCH_DIR / "mondo_exactmatch_doid.sssom.tsv"

    mappings = pd.read_csv(
        mapping_file,
        sep="\t",
        comment="#",
        low_memory=False
    )

    mappings = mappings[
        mappings["predicate_id"] == "skos:exactMatch"
    ]

    mappings = mappings.dropna(
        subset=["subject_id", "object_id"]
    )

    mappings["subject_id"] = mappings["subject_id"].astype(str).str.strip()
    mappings["object_id"] = mappings["object_id"].astype(str).str.strip()

    # MONDO ID -> DOID ID
    mondo_to_doid = dict(
        zip(
            mappings["subject_id"],
            mappings["object_id"]
        )
    )

    # DOID ID -> mapped disease name
    doid_to_name = dict(
        zip(
            mappings["object_id"],
            mappings["object_label"]
        )
    )

    print("Exact MONDO-DOID mappings loaded:", len(mondo_to_doid))

    # Load Monarch causal gene-disease data
    print("Processing Monarch...")

    monarch_file = next(
        MONARCH_DIR.rglob("causal_gene_to_disease_association.all.tsv.gz")
    )

    monarch = pd.read_csv(
        monarch_file,
        sep="\t",
        compression="gzip",
        low_memory=False
    )

    monarch = monarch.dropna(
        subset=["subject", "subject_label", "object", "object_label"]
    )

    monarch = monarch[
        monarch["negated"].astype(str).str.lower() != "true"
    ]

    mapped_count = 0
    unmapped_count = 0

    for _, row in monarch.iterrows():

        gene_name = normalise(row["subject_label"])

        gene_id = gene_map.get(gene_name)

        if gene_id is None:
            gene_id = f"GeneSymbol::{gene_name}"

            node_records.append({
                "id": gene_id,
                "name": str(row["subject_label"]),
                "kind": "Gene"
            })

        # Map MONDO disease ID to DOID
        mondo_id = str(row["object"]).strip()

        mapped_doid = mondo_to_doid.get(mondo_id)

        if mapped_doid is not None:
            mapped_count += 1

            disease_id = f"Disease::{mapped_doid}"

            disease_name = disease_id_to_name.get(
                disease_id,
                doid_to_name.get(
                    mapped_doid,
                    str(row["object_label"])
                )
            )

        else:
            disease_id = mondo_id
            disease_name = str(row["object_label"])
            unmapped_count += 1

        # Add disease node only if it does not already exist
        if disease_id not in disease_id_to_name:

            node_records.append({
                "id": disease_id,
                "name": disease_name,
                "kind": "Disease"
            })

            disease_id_to_name[disease_id] = disease_name

        edge_records.append({
            "source": gene_id,
            "target": disease_id,
            "relation": "GeneDisease"
        })

    # Create final tables
    final_edges = pd.DataFrame(edge_records)
    final_nodes = pd.DataFrame(node_records)

    final_edges = final_edges.drop_duplicates()
    final_nodes = final_nodes.drop_duplicates(subset="id")

    # Keep only nodes used by selected edges
    used_ids = set(final_edges["source"]) | set(final_edges["target"])
    final_nodes = final_nodes[final_nodes["id"].isin(used_ids)]

    # Save
    final_nodes.to_csv(
        PROCESSED_DIR / "nodes.csv",
        index=False
    )

    final_edges.to_csv(
        PROCESSED_DIR / "edges.csv",
        index=False
    )

    print("\nPreprocessing completed!")

    print("Total nodes:", len(final_nodes))
    print("Total edges:", len(final_edges))

    print("\nRelationship counts:")
    print(final_edges["relation"].value_counts())

    print("\nDisease mapping statistics:")
    print("Monarch diseases mapped to DOID:", mapped_count)
    print("Monarch diseases retaining MONDO ID:", unmapped_count)

    print("\nSaved nodes.csv and edges.csv")


if __name__ == "__main__":
    main()