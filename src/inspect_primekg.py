
import pandas as pd

file_path = "data/raw/primekg.csv"
indications = []

for chunk in pd.read_csv(
    file_path,
    chunksize=500000,
    low_memory=False
):
    mask = (
        (chunk["relation"] == "indication")
        & (
            chunk["x_name"].str.contains(
                "Alzheimer", case=False, na=False
            )
            | chunk["y_name"].str.contains(
                "Alzheimer", case=False, na=False
            )
        )
    )

    indications.append(chunk[mask])

df = pd.concat(indications, ignore_index=True)

print("\nALZHEIMER'S INDICATION RECORDS")
print("Total:", len(df))

print(
    df[
        ["x_id", "x_type", "x_name",
         "y_id", "y_type", "y_name",
         "x_source", "y_source"]
    ].drop_duplicates().to_string(index=False)
)
