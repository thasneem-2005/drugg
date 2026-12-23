
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score

from graphsage_model import GraphSAGE, LinkPredictor


ROOT = Path(__file__).resolve().parents[1]

GRAPH_DIR = ROOT / "data" / "graph_augmented"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

EPOCHS = 50
LEARNING_RATE = 0.0005
SEED = 42


def sample_negatives(
    count, drug_ids, disease_ids, forbidden, rng
):
    negatives = set()
    attempts = 0

    while len(negatives) < count and attempts < count * 100 + 10000:

        batch_size = min(max((count - len(negatives)) * 5, 1000), 10000)

        sampled_drugs = rng.choice(drug_ids, batch_size)
        sampled_diseases = rng.choice(disease_ids, batch_size)

        for drug, disease in zip(sampled_drugs, sampled_diseases):

            pair = (int(drug), int(disease))

            if pair not in forbidden:
                negatives.add(pair)

            if len(negatives) >= count:
                break

        attempts += batch_size

    if len(negatives) < count:
        raise RuntimeError("Could not generate enough negative pairs.")

    return np.array(list(negatives), dtype=np.int64)


def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading augmented graph...")

    graph = np.load(GRAPH_DIR / "graph_data.npz")
    nodes = pd.read_csv(GRAPH_DIR / "node_mapping.csv")

    features = torch.tensor(
        graph["node_features"], dtype=torch.float32, device=device
    )

    edge_index_full = torch.tensor(
        graph["edge_index"], dtype=torch.long, device=device
    )

    edge_type_full = torch.tensor(
        graph["edge_type"], dtype=torch.long, device=device
    )

    num_relations = int(graph["num_relations"])

    drug_ids = nodes.loc[
        nodes.kind == "drug", "node_index"
    ].to_numpy(dtype=np.int64)

    disease_ids = nodes.loc[
        nodes.kind == "disease", "node_index"
    ].to_numpy(dtype=np.int64)

    positive_edges = graph["drug_disease_edges"]
    contraindications = graph["contraindication_edges"]
    off_label = graph["off_label_edges"]

    print("Nodes:", len(nodes))
    print("Indications:", len(positive_edges))

    # Hold out entire diseases from training.
    unique_diseases = np.unique(positive_edges[:, 1])

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=SEED
    )

    train_idx, test_idx = next(
        splitter.split(
            positive_edges,
            groups=positive_edges[:, 1]
        )
    )

    train_pos = positive_edges[train_idx]
    test_pos = positive_edges[test_idx]

    heldout_diseases = np.unique(test_pos[:, 1])

    print("Training diseases:", len(np.unique(train_pos[:, 1])))
    print("Held-out diseases:", len(heldout_diseases))

    # Remove all indication edges involving held-out diseases
    # from message passing, including their reverse directions.
    indication_relation = 9

    source = edge_index_full[0]
    target = edge_index_full[1]

    heldout_tensor = torch.tensor(
        heldout_diseases, dtype=torch.long, device=device
    )

    heldout_mask = (
        (edge_type_full == indication_relation)
        & torch.isin(source, heldout_tensor)
    ) | (
        (edge_type_full == indication_relation)
        & torch.isin(target, heldout_tensor)
    )

    edge_index = edge_index_full[:, ~heldout_mask]
    edge_type = edge_type_full[~heldout_mask]

    print("Message-passing edges after holdout:", edge_index.shape[1])

    forbidden = set(map(tuple, positive_edges.tolist()))
    forbidden.update(map(tuple, contraindications.tolist()))
    forbidden.update(map(tuple, off_label.tolist()))

    train_neg = sample_negatives(
        len(train_pos), drug_ids, disease_ids, forbidden, rng
    )

    test_neg = sample_negatives(
        len(test_pos), drug_ids, heldout_diseases, forbidden, rng
    )

    train_pairs = np.concatenate([train_pos, train_neg])
    train_labels = np.concatenate([
        np.ones(len(train_pos)), np.zeros(len(train_neg))
    ])

    permutation = rng.permutation(len(train_pairs))

    train_pairs = torch.tensor(
        train_pairs[permutation], dtype=torch.long, device=device
    )

    train_labels = torch.tensor(
        train_labels[permutation], dtype=torch.float32, device=device
    )

    test_pairs = np.concatenate([test_pos, test_neg])
    test_labels = np.concatenate([
        np.ones(len(test_pos)), np.zeros(len(test_neg))
    ])

    test_pairs = torch.tensor(
        test_pairs, dtype=torch.long, device=device
    )

    model = GraphSAGE(
        input_dim=features.shape[1],
        hidden_dim=64,
        embedding_dim=32,
        num_relations=num_relations
    ).to(device)

    predictor = LinkPredictor(embedding_dim=32).to(device)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(predictor.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    criterion = nn.BCEWithLogitsLoss()

    print("\nTraining disease-held-out model...")

    for epoch in range(EPOCHS):

        model.train()
        predictor.train()
        optimizer.zero_grad()

        embeddings = model(features, edge_index, edge_type)

        logits = predictor(
            embeddings[train_pairs[:, 0]],
            embeddings[train_pairs[:, 1]]
        )

        loss = criterion(logits, train_labels)

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {loss.item():.4f}"
            )

    print("\nEvaluating held-out diseases...")

    model.eval()
    predictor.eval()

    with torch.no_grad():

        embeddings = model(features, edge_index, edge_type)

        test_logits = predictor(
            embeddings[test_pairs[:, 0]],
            embeddings[test_pairs[:, 1]]
        )

        probabilities = torch.sigmoid(test_logits).cpu().numpy()

    labels = test_labels

    auc = roc_auc_score(labels, probabilities)
    ap = average_precision_score(labels, probabilities)

    print("\nDISEASE-HELD-OUT RESULTS")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")

    torch.save(
        model.state_dict(),
        MODEL_DIR / "graphsage_augmented.pt"
    )

    torch.save(
        predictor.state_dict(),
        MODEL_DIR / "link_predictor_augmented.pt"
    )

    np.save(
        MODEL_DIR / "embeddings_augmented.npy",
        embeddings.cpu().numpy()
    )

    pd.DataFrame({
        "label": labels,
        "prediction_score": probabilities
    }).to_csv(
        OUTPUT_DIR / "test_predictions_augmented.csv",
        index=False
    )

    print("\nModels and embeddings saved successfully.")


if __name__ == "__main__":
    main()
