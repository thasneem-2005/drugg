
from pathlib import Path
import pandas as pd

files = [
    "data/raw/DrugCentral/drug.target.interaction.tsv.gz",
    "data/raw/Monarch/causal_gene_to_disease_association.all.tsv.gz",
    "data/raw/Monarch/chemical_or_drug_or_treatment_adverse_event_association.all.tsv.gz",
    "data/raw/Monarch/gene_to_phenotypic_feature_association.all.tsv.gz",
    "data/raw/Monarch/mondo_exactmatch_doid.sssom.tsv",
]

for file in files:
    path = Path(file)

    print("\n" + "=" * 90)
    print("FILE:", path.name)

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            compression="infer",
            dtype=str,
            nrows=3,
            comment=None
        )

        print("\nCOLUMNS:")
        print(df.columns.tolist())

        print("\nSAMPLE ROWS:")
        print(df.to_string(index=False, max_colwidth=45))

    except Exception as e:
        print("ERROR:", e)
