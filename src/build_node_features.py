import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GRAPH_PATH = os.path.join(
    ROOT, "data", "graph", "graph_data.npz"
)

NODES_PATH = os.path.join(
    ROOT, "data", "graph", "node_mapping.csv"
)

NODE_TYPES = [
    "gene/protein",
    "disease",
    "drug",
    "effect/phenotype",
    "exposure"
]


def main():

    print("Loading existing graph...")

    graph = np.load(GRAPH_PATH)

    edge_index = graph["edge_index"]
    edge_type = graph["edge_type"]
    num_relations = int(graph["num_relations"])

    nodes = pd.read_csv(NODES_PATH)
    nodes = nodes.sort_values("node_index")

    num_nodes = len(nodes)
    num_node_types = len(NODE_TYPES)

    print("Nodes:", num_nodes)
    print("Relations:", num_relations)

    # Node type features
    type_features = np.zeros(
        (num_nodes, num_node_types),
        dtype=np.float32
    )

    node_type_ids = []

    for _, row in nodes.iterrows():

        kind = str(row["kind"]).lower()

        if kind not in NODE_TYPES:
            raise ValueError(
                f"Unknown node type: {kind}"
            )

        type_id = NODE_TYPES.index(kind)

        node_type_ids.append(type_id)

        type_features[
            int(row["node_index"]), type_id
        ] = 1.0

    node_type_ids = np.array(node_type_ids)

    # Relation-specific neighbour type counts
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

        neighbour_types = node_type_ids[rel_source]

        feature_indices = (
            relation_id * num_node_types
            + neighbour_types
        )

        np.add.at(
            neighbour_features,
            (rel_target, feature_indices),
            1
        )

    # Log transformation reduces the effect of high-degree nodes
    neighbour_features = np.log1p(
        neighbour_features
    )

    # Combine both feature groups
    features = np.concatenate(
        [
            type_features,
            neighbour_features
        ],
        axis=1
    )

    print("\nNew feature shape:", features.shape)

    # Preserve all existing graph data
    graph_data = {
        key: graph[key]
        for key in graph.files
    }

    graph_data["node_features"] = features

    np.savez_compressed(
        GRAPH_PATH,
        **graph_data
    )

    print("\nNODE FEATURES UPDATED")
    print("Total features:", features.shape[1])
    print("Graph edges preserved.")
    print("Clinical labels preserved.")


if __name__ == "__main__":
    main()