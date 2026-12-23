
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_DIR = ROOT / "data" / "graph"
OUTPUT_DIR = ROOT / "data" / "graph_augmented"

EXTERNAL_FILE = ROOT / "data" / "processed" / "external_edges.csv"

NODE_TYPES = [
    "gene/protein",
    "disease",
    "drug",
    "effect/phenotype",
    "exposure"
]

NEW_RELATIONS = [
    "drugcentral_drug_target",
    "monarch_disease_gene"
]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading original graph...")

    graph = np.load(ORIGINAL_DIR / "graph_data.npz")

    original_edges = graph["edge_index"]
    original_types = graph["edge_type"]

    old_num_relations = int(graph["num_relations"])

    nodes = pd.read_csv(ORIGINAL_DIR / "node_mapping.csv")
    nodes = nodes.sort_values("node_index").reset_index(drop=True)

    if not np.array_equal(
        nodes["node_index"].to_numpy(),
        np.arange(len(nodes))
    ):
        raise ValueError("Node indices are not continuous.")

    # Read original relation classes in their original ID order.
    old_relations = pd.read_csv(
        ORIGINAL_DIR / "relation_classes.csv",
        header=None
    )[0].astype(str).tolist()

    if len(old_relations) != old_num_relations:
        raise ValueError("Relation class count does not match graph.")

    if sorted(old_relations) != old_relations:
        raise ValueError("Unexpected original relation ordering.")

    print("Original nodes:", len(nodes))
    print("Original relations:", old_num_relations)
    print("Original edges:", original_edges.shape[1])

    # --------------------------------------------------
    # LOAD EXTERNAL EDGES
    # --------------------------------------------------

    external = pd.read_csv(EXTERNAL_FILE)

    required_columns = {
        "source_index",
        "target_index",
        "relation",
        "provenance"
    }

    if not required_columns.issubset(external.columns):
        raise ValueError("External edge file is missing columns.")

    if not set(external["relation"].unique()).issubset(
        set(NEW_RELATIONS)
    ):
        raise ValueError("Unexpected external relation found.")

    external["source_index"] = external["source_index"].astype(np.int64)
    external["target_index"] = external["target_index"].astype(np.int64)

    num_nodes = len(nodes)

    if (
        external["source_index"].min() < 0
        or external["target_index"].min() < 0
        or external["source_index"].max() >= num_nodes
        or external["target_index"].max() >= num_nodes
    ):
        raise ValueError("External edge contains invalid node indices.")

    # Remove duplicate relationships.
    external = external.drop_duplicates(
        subset=["source_index", "target_index", "relation"]
    ).copy()

    relation_mapping = {
        name: index
        for index, name in enumerate(old_relations)
    }

    for relation in NEW_RELATIONS:
        relation_mapping[relation] = len(relation_mapping)

    # --------------------------------------------------
    # ADD EXTERNAL EDGES AND THEIR REVERSE EDGES
    # --------------------------------------------------

    ext_source = external["source_index"].to_numpy(dtype=np.int64)
    ext_target = external["target_index"].to_numpy(dtype=np.int64)

    ext_relation = external["relation"].map(
        relation_mapping
    ).to_numpy(dtype=np.int64)

    # Same reverse-edge convention as original PrimeKG graph.
    new_edge_index = np.vstack([
        np.concatenate([ext_source, ext_target]),
        np.concatenate([ext_target, ext_source])
    ])

    new_edge_type = np.concatenate([
        ext_relation,
        ext_relation
    ])

    # Combine with original message-passing edges.
    edge_index = np.concatenate(
        [original_edges, new_edge_index],
        axis=1
    )

    edge_type = np.concatenate(
        [original_types, new_edge_type]
    )

    num_relations = len(relation_mapping)

    # --------------------------------------------------
    # REBUILD 75-DIMENSIONAL NODE FEATURES
    # --------------------------------------------------

    node_type_ids = []

    for kind in nodes["kind"].astype(str).str.lower():

        if kind not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {kind}")

        node_type_ids.append(NODE_TYPES.index(kind))

    node_type_ids = np.asarray(node_type_ids, dtype=np.int64)

    num_node_types = len(NODE_TYPES)

    type_features = np.zeros(
        (num_nodes, num_node_types),
        dtype=np.float32
    )

    type_features[
        np.arange(num_nodes),
        node_type_ids
    ] = 1.0

    neighbour_features = np.zeros(
        (num_nodes, num_relations * num_node_types),
        dtype=np.float32
    )

    source = edge_index[0]
    target = edge_index[1]

    for relation_id in range(num_relations):

        mask = edge_type == relation_id

        rel_source = source[mask]
        rel_target = target[mask]

        feature_indices = (
            relation_id * num_node_types
            + node_type_ids[rel_source]
        )

        np.add.at(
            neighbour_features,
            (rel_target, feature_indices),
            1
        )

    neighbour_features = np.log1p(neighbour_features)

    features = np.concatenate(
        [type_features, neighbour_features],
        axis=1
    ).astype(np.float32)

    # --------------------------------------------------
    # SAVE AS A SEPARATE GRAPH
    # --------------------------------------------------

    graph_data = {
        "node_features": features,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "drug_disease_edges": graph["drug_disease_edges"],
        "off_label_edges": graph["off_label_edges"],
        "contraindication_edges": graph["contraindication_edges"],
        "num_relations": np.array(num_relations)
    }

    np.savez_compressed(
        OUTPUT_DIR / "graph_data.npz",
        **graph_data
    )

    nodes.to_csv(
        OUTPUT_DIR / "node_mapping.csv",
        index=False
    )

    pd.Series(old_relations + NEW_RELATIONS).to_csv(
        OUTPUT_DIR / "relation_classes.csv",
        index=False,
        header=False
    )

    external.to_csv(
        OUTPUT_DIR / "external_edge_provenance.csv",
        index=False
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\nAUGMENTED GRAPH CREATED")
    print("Nodes:", num_nodes)
    print("Relations:", num_relations)
    print("Original edges:", original_edges.shape[1])
    print("External relationships:", len(external))
    print("Added message-passing edges:", new_edge_index.shape[1])
    print("Total message-passing edges:", edge_index.shape[1])
    print("Feature shape:", features.shape)

    print("\nRELATION MAPPING")

    for name, index in relation_mapping.items():
        print(index, ":", name)

    print("\nCLINICAL LABELS PRESERVED")
    print("Indication:", len(graph["drug_disease_edges"]))
    print("Off-label:", len(graph["off_label_edges"]))
    print("Contraindication:", len(graph["contraindication_edges"]))

    print("\nSaved separately to:", OUTPUT_DIR)
    print("Original graph and trained model remain untouched.")


if __name__ == "__main__":
    main()
