import sys
import gzip
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    HETIONET_DIR,
    MONARCH_DIR,
    DRUGCENTRAL_DIR
)


def inspect_hetionet():

    print("\n========== HETIONET ==========")

    edges_file = HETIONET_DIR / "hetionet-v1.0-edges.sif.gz"
    nodes_file = HETIONET_DIR / "hetionet-v1.0-nodes.tsv"

    edges = pd.read_csv(edges_file, sep="\t", compression="gzip")
    nodes = pd.read_csv(nodes_file, sep="\t")

    print("\nNode types:")
    print(nodes["kind"].value_counts())

    print("\nRelationship types:")
    print(edges["metaedge"].value_counts())

    print("\nSelected relationships:")
    selected = edges[
        edges["metaedge"].isin(["CbG", "CtD", "DaG"])
    ]

    print(selected["metaedge"].value_counts())
    print("\nSample:")
    print(selected.head(10).to_string(index=False))


def inspect_monarch():

    print("\n========== MONARCH ==========")

    files = list(MONARCH_DIR.rglob(
        "causal_gene_to_disease_association.all.tsv.gz"
    ))

    if not files:
        print("Causal gene-disease file not found")
        return

    df = pd.read_csv(
        files[0],
        sep="\t",
        compression="gzip",
        low_memory=False
    )

    print("Shape:", df.shape)

    print("\nPredicates:")
    print(df["predicate"].value_counts().head(20))

    print("\nSubject categories:")
    print(df["subject_category"].value_counts().head())

    print("\nObject categories:")
    print(df["object_category"].value_counts().head())

    print("\nSample:")
    print(df[[
        "subject", "subject_label",
        "predicate", "object", "object_label"
    ]].head(5).to_string(index=False))


def main():

    inspect_hetionet()
    inspect_monarch()

    print("\n========== INSPECTION COMPLETE ==========")


if __name__ == "__main__":
    main()
