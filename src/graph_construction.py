
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROCESSED_DIR, GRAPH_DIR


def main():

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading processed data...")

    nodes = pd.read_csv(PROCESSED_DIR / "nodes.csv")
    edges = pd.read_csv(PROCESSED_DIR / "edges.csv")

    nodes = nodes.reset_index(drop=True)

    node_to_index = {
        node_id: i
        for i, node_id in enumerate(nodes["id"])
    }

    num_nodes = len(nodes)

    # Create node type features
    features = np.zeros((num_nodes, 6), dtype=np.float32)

    for i, row in nodes.iterrows():

        if row["kind"] == "Compound":
            features[i, 0] = 1

        elif row["kind"] == "Gene":
            features[i, 1] = 1

        elif row["kind"] == "Disease":
            features[i, 2] = 1

    # Exclude drug-disease links from message passing
    base_edges = edges[
        edges["relation"] != "DrugDisease"
    ]

    edge_list = []

    for _, row in base_edges.iterrows():

        source = node_to_index[row["source"]]
        target = node_to_index[row["target"]]

        edge_list.append([source, target])
        edge_list.append([target, source])

    edge_index = np.array(
        edge_list,
        dtype=np.int64
    ).T

    # Feature 4: Total node degree
    degree = np.bincount(
        edge_index[0],
        minlength=num_nodes
    )

    features[:, 3] = np.log1p(degree)

    # Feature 5: Gene connectivity
    gene_edges = base_edges[
        base_edges["relation"] == "DrugTarget"
    ]

    gene_degree = {}

    for _, row in gene_edges.iterrows():

        if row["target"] in node_to_index:

            idx = node_to_index[row["target"]]

            gene_degree[idx] = gene_degree.get(idx, 0) + 1

    for idx, count in gene_degree.items():
        features[idx, 4] = np.log1p(count)

    # Feature 6: Disease-gene connectivity
    disease_edges = base_edges[
        base_edges["relation"] == "GeneDisease"
    ]

    disease_degree = {}

    for _, row in disease_edges.iterrows():

        if row["target"] in node_to_index:

            idx = node_to_index[row["target"]]

            disease_degree[idx] = (
                disease_degree.get(idx, 0) + 1
            )

    for idx, count in disease_degree.items():
        features[idx, 5] = np.log1p(count)

    # Keep drug-disease links separately for prediction
    drug_disease = edges[
        edges["relation"] == "DrugDisease"
    ]

    link_list = []

    for _, row in drug_disease.iterrows():

        source = node_to_index[row["source"]]
        target = node_to_index[row["target"]]

        link_list.append([source, target])

    drug_disease_edges = np.array(
        link_list,
        dtype=np.int64
    ).T

    # Save graph
    np.savez_compressed(
        GRAPH_DIR / "graph_data.npz",
        node_features=features,
        edge_index=edge_index,
        drug_disease_edges=drug_disease_edges
    )

    nodes.to_csv(
        GRAPH_DIR / "node_mapping.csv",
        index=False
    )

    print("\nGraph construction completed!")
    print("Nodes:", num_nodes)
    print("Feature shape:", features.shape)
    print("Base edges:", edge_index.shape[1])
    print("Drug-disease links:", drug_disease_edges.shape[1])

    print("\nSaved graph_data.npz and node_mapping.csv")


if __name__ == "__main__":
    main()
