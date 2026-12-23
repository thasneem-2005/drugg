
import pandas as pd

nodes = pd.read_csv("data/graph/node_mapping.csv")
edges = pd.read_csv("data/processed/edges.csv")

diseases = nodes[nodes["kind"] == "Disease"]

gene_edges = edges[edges["relation"] == "GeneDisease"]

counts = gene_edges.groupby("target").size()

diseases["gene_count"] = (
    diseases["id"].map(counts).fillna(0).astype(int)
)

print("\n--- DISEASE ASSOCIATION DISTRIBUTION ---")
print(diseases["gene_count"].value_counts().sort_index().to_string())

print("\n--- DISEASES WITH ONE GENE ASSOCIATION ---")
print(
    diseases[diseases["gene_count"] == 1]
    [["id", "name", "gene_count"]]
    .head(30).to_string(index=False)
)

print("\n--- DISEASES WITH NO GENE ASSOCIATIONS ---")
print(
    diseases[diseases["gene_count"] == 0]
    [["id", "name"]]
    .head(20).to_string(index=False)
)

print("\n--- DISEASES WITH MORE THAN 20 ASSOCIATIONS ---")
print(
    diseases[diseases["gene_count"] > 20]
    [["id", "name", "gene_count"]]
    .sort_values("gene_count", ascending=False)
    .head(20).to_string(index=False)
)
