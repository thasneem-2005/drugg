
import pandas as pd

edges = pd.read_csv(
    "data/processed/alzheimer_subgraph_edges.csv",
    dtype=str
)

disease_id = (
    "11913_7088_11743_12153_7089_11194_12321_15140_4975_"
    "11561_11647_11777_12344_12609_12630_12631_14265_"
    "10422_14036_14316_100088"
)

for relation in ["indication", "off-label use", "contraindication"]:

    records = edges[
        (edges["relation"] == relation)
        & (
            (edges["x_id"] == disease_id)
            | (edges["y_id"] == disease_id)
        )
    ].copy()

    records["drug_id"] = records.apply(
        lambda r: r["x_id"] if r["x_type"] == "drug"
        else r["y_id"] if r["y_type"] == "drug"
        else None,
        axis=1
    )

    records["drug_name"] = records.apply(
        lambda r: r["x_name"] if r["x_type"] == "drug"
        else r["y_name"] if r["y_type"] == "drug"
        else None,
        axis=1
    )

    unique = records.drop_duplicates("drug_id")

    print(f"\n{relation.upper()}")
    print("Unique drugs:", unique["drug_id"].nunique())
    print(
        unique[["drug_id", "drug_name"]]
        .dropna()
        .to_string(index=False)
    )
