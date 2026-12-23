import os
import sys
import numpy as np
import pandas as pd
import torch
from difflib import get_close_matches

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from graphsage_model import GraphSAGE, LinkPredictor


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_data():
    graph = np.load(
        os.path.join(ROOT, "data", "graph", "graph_data.npz")
    )

    nodes = pd.read_csv(
        os.path.join(ROOT, "data", "graph", "node_mapping.csv")
    )

    features = torch.tensor(
        graph["node_features"], dtype=torch.float32
    )

    edge_index = torch.tensor(
        graph["edge_index"], dtype=torch.long
    )

    edge_type = torch.tensor(
        graph["edge_type"], dtype=torch.long
    )

    return graph, nodes, features, edge_index, edge_type


def load_models(input_dim, num_relations, device):
    sage = GraphSAGE(
        input_dim=input_dim,
        hidden_dim=64,
        embedding_dim=32,
        num_relations=num_relations
    ).to(device)

    predictor = LinkPredictor(
        embedding_dim=32
    ).to(device)

    sage.load_state_dict(
        torch.load(
            os.path.join(ROOT, "models", "graphsage.pt"),
            map_location=device,
            weights_only=True
        )
    )

    predictor.load_state_dict(
        torch.load(
            os.path.join(ROOT, "models", "link_predictor.pt"),
            map_location=device,
            weights_only=True
        )
    )

    sage.eval()
    predictor.eval()

    return sage, predictor


def find_disease(query, nodes):
    diseases = nodes[
        nodes["kind"].str.lower() == "disease"
    ].copy()

    diseases["node_name"] = diseases["node_name"].astype(str)

    exact = diseases[
        diseases["node_name"].str.lower() == query.lower()
    ]

    if not exact.empty:
        return exact.iloc[0]

    matches = diseases[
        diseases["node_name"].str.contains(
            query, case=False, na=False, regex=False
        )
    ]

    if len(matches) == 1:
        return matches.iloc[0]

    if len(matches) > 1:
        print("\nMatching diseases:")

        for i, (_, row) in enumerate(matches.head(15).iterrows(), 1):
            print(f"{i}. {row['node_name']}")

        choice = input("\nChoose disease number: ")

        if choice.isdigit() and 1 <= int(choice) <= len(matches.head(15)):
            return matches.head(15).iloc[int(choice) - 1]

    names = diseases["node_name"].tolist()
    close = get_close_matches(query, names, n=5, cutoff=0.4)

    if close:
        print("\nDid you mean:")
        for name in close:
            print("-", name)

    return None


def get_embeddings(model, features, edge_index, edge_type):
    with torch.no_grad():
        return model(features, edge_index, edge_type)


def rank_drugs(
    disease,
    nodes,
    embeddings,
    predictor,
    graph,
    device
):
    disease_index = int(disease["node_index"])

    drugs = nodes[
        nodes["kind"].str.lower() == "drug"
    ].copy()

    known_indications = set(
        map(tuple, graph["drug_disease_edges"].tolist())
    )

    known_off_label = set(
        map(tuple, graph["off_label_edges"].tolist())
    )

    contraindications = set(
        map(tuple, graph["contraindication_edges"].tolist())
    )

    known_for_disease = [
        pair[0] for pair in known_indications
        if pair[1] == disease_index
    ]

    off_label_for_disease = [
        pair[0] for pair in known_off_label
        if pair[1] == disease_index
    ]

    contraindicated_for_disease = [
        pair[0] for pair in contraindications
        if pair[1] == disease_index
    ]

    print(f"\nDisease: {disease['node_name']}")

    print("\nKnown indication drugs:", len(known_for_disease))
    print("Known off-label drugs:", len(off_label_for_disease))
    print("Contraindicated drugs:", len(contraindicated_for_disease))

    candidate_indices = []
    candidate_names = []
    candidate_ids = []

    for _, drug in drugs.iterrows():
        drug_index = int(drug["node_index"])

        pair = (drug_index, disease_index)

        if (
            pair in known_indications
            or pair in known_off_label
            or pair in contraindications
        ):
            continue

        candidate_indices.append(drug_index)
        candidate_names.append(drug["node_name"])
        candidate_ids.append(drug["node_id"])

    if not candidate_indices:
        print("\nNo unannotated drug candidates found.")
        return

    drug_embeddings = embeddings[
        candidate_indices
    ]

    disease_embeddings = embeddings[
        disease_index
    ].unsqueeze(0).repeat(
        len(candidate_indices), 1
    )

    with torch.no_grad():
        scores = torch.sigmoid(
            predictor(
                drug_embeddings,
                disease_embeddings
            )
        ).cpu().numpy()

    results = pd.DataFrame({
        "Drug": candidate_names,
        "Drug_ID": candidate_ids,
        "Ranking_Score": scores
    })

    results = results.sort_values(
        "Ranking_Score",
        ascending=False
    ).reset_index(drop=True)

    results.insert(
        0,
        "Rank",
        range(1, len(results) + 1)
    )

    print("\nTop 10 predicted drug candidates:")
    print(results.head(10).to_string(index=False))

    output_path = os.path.join(
        ROOT, "outputs", "predicted_drugs.csv"
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")
    print("\nNote: Ranking scores are model scores, not clinical probabilities or proof of efficacy.")


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    graph, nodes, features, edge_index, edge_type = load_data()

    num_relations = int(graph["num_relations"])

    print("Loading relation-aware GraphSAGE...")

    model, predictor = load_models(
        features.shape[1],
        num_relations,
        device
    )

    features = features.to(device)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    embeddings = get_embeddings(
        model,
        features,
        edge_index,
        edge_type
    )

    print("\nDisease embedding similarity:")

    p = find_disease("Parkinson disease", nodes)
    a = find_disease("Alzheimer disease", nodes)

    if p is not None and a is not None:
        p_emb = embeddings[int(p["node_index"])].unsqueeze(0)
        a_emb = embeddings[int(a["node_index"])].unsqueeze(0)

        similarity = torch.nn.functional.cosine_similarity(
            p_emb, a_emb
        ).item()

        print("Cosine similarity:", similarity)

    print("\nDisease embedding check:")

    for name in ["Parkinson disease", "Alzheimer disease"]:
        row = find_disease(name, nodes)

        if row is not None:
            vector = embeddings[int(row["node_index"])]

            print(
                name,
                "| Mean:", vector.mean().item(),
                "| Std:", vector.std().item(),
                "| Norm:", vector.norm().item()
            )

    query = input("\nEnter disease name: ").strip()

    disease = find_disease(query, nodes)

    if disease is None:
        print("\nDisease not found. Try another name.")
        return

    rank_drugs(
        disease,
        nodes,
        embeddings,
        predictor,
        graph,
        device
    )


if __name__ == "__main__":
    main()