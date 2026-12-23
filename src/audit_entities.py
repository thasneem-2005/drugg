
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROCESSED_DIR, GRAPH_DIR


def main():

    nodes = pd.read_csv(GRAPH_DIR / "node_mapping.csv")
    edges = pd.read_csv(PROCESSED_DIR / "edges.csv")

    print("\n--- DRUG ID BREAKDOWN ---")

    compounds = nodes[nodes["kind"] == "Compound"]

    print("Total compounds:", len(compounds))
    print(
        "Hetionet compounds:",
        compounds["id"].astype(str).str.startswith("Compound::").sum()
    )
    print(
        "DrugCentral-only compounds:",
        compounds["id"].astype(str).str.startswith("DrugCentral::").sum()
    )

    drug_targets = edges[
        (edges["relation"] == "DrugTarget") &
        (edges["source"].isin(compounds["id"]))
    ]

    target_counts = drug_targets.groupby("source").size()

    print("\nDrug target connectivity:")
    print("Drugs with no targets:", len(compounds) - len(target_counts))
    print("Drugs with one target:", (target_counts == 1).sum())
    print("Drugs with multiple targets:", (target_counts > 1).sum())

    print("\n--- GENE ID BREAKDOWN ---")

    genes = nodes[nodes["kind"] == "Gene"]

    print("Total genes:", len(genes))
    print(
        "Hetionet gene IDs:",
        genes["id"].astype(str).str.startswith("Gene::").sum()
    )
    print(
        "Fallback gene IDs:",
        genes["id"].astype(str).str.startswith("GeneSymbol::").sum()
    )

    print("\n--- DISEASE CONNECTIVITY ---")

    disease_edges = edges[edges["relation"] == "GeneDisease"]

    disease_counts = disease_edges.groupby("target").size()

    print("Diseases with one gene association:", (disease_counts == 1).sum())
    print("Diseases with 2-5 gene associations:",
          disease_counts.between(2, 5).sum())
    print("Diseases with more than 5 gene associations:",
          (disease_counts > 5).sum())

    print("\n--- TOP PREDICTED DRUGS: TARGETS ---")

    candidates = [
        "Compound::DB00888",
        "Compound::DB00258",
        "Compound::DB00331",
        "Compound::DB00130",
        "Compound::DB00172"
    ]

    for drug_id in candidates:

        drug = nodes[nodes["id"] == drug_id]

        if drug.empty:
            continue

        targets = drug_targets[
            drug_targets["source"] == drug_id
        ]["target"]

        target_names = nodes[
            nodes["id"].isin(targets)
        ]["name"].tolist()

        print(f"\n{drug.iloc[0]['name']} ({drug_id})")
        print("Targets:", target_names)

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
