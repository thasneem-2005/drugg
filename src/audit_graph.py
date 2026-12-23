
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROCESSED_DIR, GRAPH_DIR


def main():

    nodes = pd.read_csv(PROCESSED_DIR / "nodes.csv")
    edges = pd.read_csv(PROCESSED_DIR / "edges.csv")
    graph = np.load(GRAPH_DIR / "graph_data.npz")

    print("\n--- NODE SUMMARY ---")
    print(nodes["kind"].value_counts())

    print("\n--- RELATIONSHIP SUMMARY ---")
    print(edges["relation"].value_counts())

    print("\n--- DUPLICATE NODE NAMES ---")

    nodes["normalised_name"] = (
        nodes["name"].astype(str).str.strip().str.lower()
    )

    duplicates = nodes[
        nodes.duplicated(
            subset=["kind", "normalised_name"],
            keep=False
        )
    ].sort_values(["kind", "normalised_name"])

    print("Duplicate names:", len(duplicates))

    if not duplicates.empty:
        print(
            duplicates[["id", "name", "kind"]]
            .head(30).to_string(index=False)
        )

    print("\n--- GRAPH CONNECTIVITY ---")

    edge_index = graph["edge_index"]
    num_nodes = len(nodes)

    degree = np.bincount(
        edge_index[0],
        minlength=num_nodes
    )

    print("Total nodes:", num_nodes)
    print("Connected nodes:", np.count_nonzero(degree))
    print("Isolated nodes:", np.count_nonzero(degree == 0))

    print("\n--- NODE TYPE CONNECTIVITY ---")

    nodes["degree"] = degree

    print(
        nodes.groupby("kind")["degree"]
        .agg(["count", "mean", "min", "max"])
    )

    print("\n--- DRUG-DISEASE LINKS ---")

    links = graph["drug_disease_edges"]

    print("Known drug-disease links:", links.shape[1])

    print("\n--- DRUG AND DISEASE COUNTS ---")

    print(
        nodes.groupby("kind").size()
    )

    print("\n--- DRUGCENTRAL DUPLICATE CHECK ---")

    dc_nodes = nodes[
        nodes["id"].astype(str).str.startswith("DrugCentral::")
    ]

    print("DrugCentral-only drug nodes:", len(dc_nodes))

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
