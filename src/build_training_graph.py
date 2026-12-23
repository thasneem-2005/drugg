
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRIMEKG_FILE = ROOT / "data" / "raw" / "primekg.csv"
GRAPH_DIR = ROOT / "data" / "graph"

CHUNK_SIZE = 500_000

RELATIONS = [
    "indication",
    "off-label use",
    "contraindication",
    "drug_protein",
    "disease_protein",
    "protein_protein",
    "disease_disease",
    "disease_phenotype_positive",
    "disease_phenotype_negative",
    "drug_effect",
    "exposure_disease",
    "exposure_protein",
]

# Clinical labels are retained separately, not used
# as message-passing edges.
PREDICTION_RELATIONS = {
    "indication",
    "off-label use",
    "contraindication"
}


def get_pairs(edges, relation):

    selected = edges[edges["relation"] == relation]
    pairs = set()

    for row in selected.itertuples(index=False):

        if row.x_type == "drug" and row.y_type == "disease":
            pairs.add((row.x_id, row.y_id))

        elif row.y_type == "drug" and row.x_type == "disease":
            pairs.add((row.y_id, row.x_id))

    return pairs


def main():

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading PrimeKG...")

    chunks = []

    for chunk in pd.read_csv(
        PRIMEKG_FILE,
        chunksize=CHUNK_SIZE,
        dtype=str
    ):

        selected = chunk[
            chunk["relation"].isin(RELATIONS)
        ]

        if not selected.empty:
            chunks.append(selected)

    edges = pd.concat(
        chunks,
        ignore_index=True
    ).drop_duplicates()

    print("Selected relationships:", len(edges))

    # Preserve clinical annotations separately.
    indication_pairs = get_pairs(edges, "indication")
    off_label_pairs = get_pairs(edges, "off-label use")
    contraindication_pairs = get_pairs(
        edges, "contraindication"
    )

    # Construct node mapping from all selected relationships.
    x_nodes = edges[
        ["x_id", "x_name", "x_type", "x_source"]
    ].rename(columns={
        "x_id": "node_id",
        "x_name": "node_name",
        "x_type": "kind",
        "x_source": "source"
    })

    y_nodes = edges[
        ["y_id", "y_name", "y_type", "y_source"]
    ].rename(columns={
        "y_id": "node_id",
        "y_name": "node_name",
        "y_type": "kind",
        "y_source": "source"
    })

    nodes = pd.concat(
        [x_nodes, y_nodes],
        ignore_index=True
    ).drop_duplicates(
        subset=["node_id"]
    ).reset_index(drop=True)

    nodes["node_index"] = np.arange(len(nodes))

    node_mapping = dict(
        zip(nodes["node_id"], nodes["node_index"])
    )

    print("Unique nodes:", len(nodes))
    print(nodes["kind"].value_counts())

    # Encode relationship types.
    relation_classes = sorted(edges["relation"].unique())

    relation_mapping = {
        name: i for i, name in enumerate(relation_classes)
    }

    # Exclude clinical prediction labels from message passing.
    message_edges = edges[
        ~edges["relation"].isin(PREDICTION_RELATIONS)
    ].copy()

    source = message_edges["x_id"].map(
        node_mapping
    ).to_numpy(dtype=np.int64)

    target = message_edges["y_id"].map(
        node_mapping
    ).to_numpy(dtype=np.int64)

    relation_ids = message_edges["relation"].map(
        relation_mapping
    ).to_numpy(dtype=np.int64)

    # Add reverse edges while preserving relationship IDs.
    edge_index = np.vstack([
        np.concatenate([source, target]),
        np.concatenate([target, source])
    ])

    edge_type = np.concatenate([
        relation_ids,
        relation_ids
    ])

    # Basic node features for the first relation-aware model.
    type_values = nodes["kind"].fillna("unknown")
    type_classes = sorted(type_values.unique())

    type_mapping = {
        name: i for i, name in enumerate(type_classes)
    }

    type_ids = type_values.map(
        type_mapping
    ).to_numpy()

    type_features = np.eye(
        len(type_classes),
        dtype=np.float32
    )[type_ids]

    degree = np.bincount(
        edge_index[0],
        minlength=len(nodes)
    ).astype(np.float32)

    degree_feature = np.log1p(degree).reshape(-1, 1)

    features = np.concatenate(
        [type_features, degree_feature],
        axis=1
    ).astype(np.float32)

    def convert_pairs(pairs):

        converted = []

        for drug_id, disease_id in pairs:

            if drug_id in node_mapping and disease_id in node_mapping:

                converted.append([
                    node_mapping[drug_id],
                    node_mapping[disease_id]
                ])

        return np.array(
            sorted(set(map(tuple, converted))),
            dtype=np.int64
        ).reshape(-1, 2)

    indication_array = convert_pairs(indication_pairs)
    off_label_array = convert_pairs(off_label_pairs)
    contraindication_array = convert_pairs(
        contraindication_pairs
    )

    np.savez_compressed(
        GRAPH_DIR / "graph_data.npz",
        node_features=features,
        edge_index=edge_index,
        edge_type=edge_type,
        drug_disease_edges=indication_array,
        off_label_edges=off_label_array,
        contraindication_edges=contraindication_array,
        num_relations=np.array(len(relation_classes))
    )

    nodes.to_csv(
        GRAPH_DIR / "node_mapping.csv",
        index=False
    )

    pd.Series(relation_classes).to_csv(
        GRAPH_DIR / "relation_classes.csv",
        index=False,
        header=False
    )

    print("\nRELATION-AWARE GRAPH CREATED")
    print("Nodes:", len(nodes))
    print("Message-passing edges:", edge_index.shape[1])
    print("Relationship types:", len(relation_classes))
    print("Feature shape:", features.shape)
    print("Indication pairs:", len(indication_array))
    print("Off-label pairs:", len(off_label_array))
    print("Contraindication pairs:", len(contraindication_array))
    print("\nSaved:", GRAPH_DIR)


if __name__ == "__main__":
    main()
