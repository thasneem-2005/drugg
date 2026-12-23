
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "data" / "processed"
GRAPH_DIR = ROOT / "data" / "graph"

EDGE_FILE = PROCESSED_DIR / "disease_subgraph_edges.csv"
NODE_FILE = PROCESSED_DIR / "disease_subgraph_nodes.csv"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_graph():

    print("\nLoading extracted disease subgraph...")

    nodes = pd.read_csv(NODE_FILE, dtype=str)
    edges = pd.read_csv(EDGE_FILE, dtype=str)

    # Remove duplicate and incomplete records
    nodes = nodes.drop_duplicates(subset=["node_id"])
    edges = edges.dropna(
        subset=["x_id", "y_id", "relation"]
    ).drop_duplicates()

    # Create numerical node indices
    nodes = nodes.reset_index(drop=True)
    nodes["node_index"] = np.arange(len(nodes))

    node_mapping = dict(
        zip(nodes["node_id"], nodes["node_index"])
    )

    edges["source_index"] = edges["x_id"].map(node_mapping)
    edges["target_index"] = edges["y_id"].map(node_mapping)

    edges = edges.dropna(
        subset=["source_index", "target_index"]
    ).copy()

    edges["source_index"] = edges["source_index"].astype(int)
    edges["target_index"] = edges["target_index"].astype(int)

    # Encode node types
    type_encoder = LabelEncoder()

    nodes["node_type_id"] = type_encoder.fit_transform(
        nodes["node_type"].fillna("unknown")
    )

    # Encode relationship types
    relation_encoder = LabelEncoder()

    edges["relation_id"] = relation_encoder.fit_transform(
        edges["relation"].fillna("unknown")
    )

    # Create simple initial node features
    num_node_types = nodes["node_type_id"].nunique()

    type_features = np.eye(num_node_types)[
        nodes["node_type_id"].to_numpy()
    ]

    # Add node degree as a structural feature
    degree = np.zeros(len(nodes), dtype=np.float32)

    for index in edges["source_index"]:
        degree[index] += 1

    for index in edges["target_index"]:
        degree[index] += 1

    degree_feature = np.log1p(degree).reshape(-1, 1)

    # Combine node type and degree features
    features = np.concatenate(
        [type_features, degree_feature],
        axis=1
    ).astype(np.float32)

    # Save processed data
    nodes.to_csv(
        GRAPH_DIR / "processed_nodes.csv",
        index=False
    )

    edges.to_csv(
        GRAPH_DIR / "processed_edges.csv",
        index=False
    )

    np.save(
        GRAPH_DIR / "node_features.npy",
        features
    )

    np.save(
        GRAPH_DIR / "node_mapping.npy",
        node_mapping
    )

    # Save encoding information
    pd.Series(
        type_encoder.classes_
    ).to_csv(
        GRAPH_DIR / "node_type_classes.csv",
        index=False,
        header=False
    )

    pd.Series(
        relation_encoder.classes_
    ).to_csv(
        GRAPH_DIR / "relation_classes.csv",
        index=False,
        header=False
    )

    print("\nPREPROCESSING COMPLETED")

    print("Nodes:", len(nodes))
    print("Edges:", len(edges))
    print("Feature shape:", features.shape)
    print("Node types:", num_node_types)
    print("Relationship types:", edges["relation_id"].nunique())

    print("\nSaved processed graph files in:", GRAPH_DIR)


if __name__ == "__main__":
    preprocess_graph()
