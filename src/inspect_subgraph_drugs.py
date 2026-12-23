
import pandas as pd

edges = pd.read_csv(
    "data/processed/alzheimer_subgraph_edges.csv"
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
    ].drop_duplicates(subset=["x_id", "y_id", "relation"])

    print(f"\n{relation.upper()}")
    print("Count:", len(records))

    if relation in ["indication", "off-label use"]:
        print(records[["x_name", "y_name"]].to_string(index=False))
    else:
        print(records[["x_name", "y_name"]].to_string(index=False))
