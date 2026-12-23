
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PRIMEKG_FILE = ROOT / "data" / "raw" / "primekg.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

CATALOG_FILE = PROCESSED_DIR / "disease_catalog.csv"
EDGE_FILE = PROCESSED_DIR / "disease_subgraph_edges.csv"
NODE_FILE = PROCESSED_DIR / "disease_subgraph_nodes.csv"

CHUNK_SIZE = 500_000

CLINICAL_RELATIONS = [
    "indication",
    "off-label use",
    "contraindication"
]

NETWORK_RELATIONS = [
    "drug_protein",
    "disease_protein",
    "protein_protein",
    "disease_disease",
    "disease_phenotype_positive",
    "disease_phenotype_negative",
    "drug_effect",
    "drug_drug"
]


def build_disease_catalog():

    print("\nBuilding disease catalogue from PrimeKG...")

    records = []

    for chunk in pd.read_csv(
        PRIMEKG_FILE,
        chunksize=CHUNK_SIZE,
        dtype=str
    ):

        x_diseases = chunk[chunk["x_type"] == "disease"]

        y_diseases = chunk[chunk["y_type"] == "disease"]

        for side, data in [
            ("x", x_diseases),
            ("y", y_diseases)
        ]:

            records.extend(
                data[
                    [
                        f"{side}_id",
                        f"{side}_name",
                        f"{side}_source"
                    ]
                ].rename(
                    columns={
                        f"{side}_id": "disease_id",
                        f"{side}_name": "disease_name",
                        f"{side}_source": "source"
                    }
                ).to_dict("records")
            )

    catalog = pd.DataFrame(records)

    catalog = catalog.drop_duplicates(
        subset=["disease_id", "disease_name"]
    )

    catalog = catalog.sort_values("disease_name")

    catalog.to_csv(CATALOG_FILE, index=False)

    print("Disease catalogue created!")
    print("Unique disease entries:", len(catalog))

    return catalog


def search_disease():

    if CATALOG_FILE.exists():

        print("Loading existing disease catalogue...")

        catalog = pd.read_csv(
            CATALOG_FILE,
            dtype=str
        )

    else:

        catalog = build_disease_catalog()

    query = input("\nEnter disease name: ").strip()

    if not query:
        print("Disease name cannot be empty.")
        return None

    matches = catalog[
        catalog["disease_name"].str.contains(
            query,
            case=False,
            na=False,
            regex=False
        )
    ].copy()

    if matches.empty:

        print("\nNo matching disease found in PrimeKG.")
        return None

    matches["exact_match"] = (
        matches["disease_name"].str.lower()
        == query.lower()
    )

    matches = matches.sort_values(
        ["exact_match", "disease_name"],
        ascending=[False, True]
    )

    matches = matches.head(30).reset_index(drop=True)

    print("\nMatching diseases:\n")

    for i, row in matches.iterrows():

        print(
            f"{i + 1}. {row['disease_name']} "
            f"| ID: {row['disease_id']} "
            f"| Source: {row['source']}"
        )

    try:
        choice = int(input("\nSelect disease number: "))

        if choice < 1 or choice > len(matches):
            print("Invalid selection.")
            return None

    except ValueError:
        print("Please enter a valid number.")
        return None

    return matches.iloc[choice - 1]


def extract_subgraph(disease):

    disease_id = disease["disease_id"]

    disease_name = disease["disease_name"]

    print(f"\nExtracting subgraph for: {disease_name}")

    direct_edges = []

    for chunk in pd.read_csv(
        PRIMEKG_FILE,
        chunksize=CHUNK_SIZE,
        dtype=str
    ):

        matched = chunk[
            (chunk["x_id"] == disease_id)
            | (chunk["y_id"] == disease_id)
        ]

        if not matched.empty:
            direct_edges.append(matched)

    if not direct_edges:

        print("No relationships found for this disease.")
        return

    direct_edges = pd.concat(
        direct_edges,
        ignore_index=True
    ).drop_duplicates()

    print("Direct disease relationships:", len(direct_edges))

    neighbors = set(
        direct_edges["x_id"].dropna()
    ) | set(
        direct_edges["y_id"].dropna()
    )

    neighbors.discard(disease_id)

    print("Direct neighboring nodes:", len(neighbors))

    subgraph_edges = [direct_edges]

    print("\nFinding relationships among neighboring nodes...")

    for chunk in pd.read_csv(
        PRIMEKG_FILE,
        chunksize=CHUNK_SIZE,
        dtype=str
    ):

        relevant = chunk[
            chunk["relation"].isin(NETWORK_RELATIONS)
            & chunk["x_id"].isin(neighbors)
            & chunk["y_id"].isin(neighbors)
        ]

        if not relevant.empty:
            subgraph_edges.append(relevant)

    edges = pd.concat(
        subgraph_edges,
        ignore_index=True
    ).drop_duplicates()

    # Build node table from the extracted edges
    x_nodes = edges[
        ["x_id", "x_name", "x_type", "x_source"]
    ].rename(
        columns={
            "x_id": "node_id",
            "x_name": "node_name",
            "x_type": "node_type",
            "x_source": "source"
        }
    )

    y_nodes = edges[
        ["y_id", "y_name", "y_type", "y_source"]
    ].rename(
        columns={
            "y_id": "node_id",
            "y_name": "node_name",
            "y_type": "node_type",
            "y_source": "source"
        }
    )

    nodes = pd.concat(
        [x_nodes, y_nodes],
        ignore_index=True
    ).drop_duplicates(subset=["node_id"])

    # Save generic disease-specific files
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    edges.to_csv(EDGE_FILE, index=False)
    nodes.to_csv(NODE_FILE, index=False)

    print("\nSUBGRAPH EXTRACTION COMPLETED")

    print("Disease:", disease_name)
    print("Total nodes:", len(nodes))
    print("Total edges:", len(edges))

    print("\nNode types:")
    print(nodes["node_type"].value_counts())

    print("\nRelationship types:")
    print(edges["relation"].value_counts())

    # Display clinical reference drugs
    clinical = edges[
        edges["relation"].isin(CLINICAL_RELATIONS)
    ]

    clinical_drugs = clinical[
        (
            (clinical["x_type"] == "drug")
            & (clinical["y_id"] == disease_id)
        )
        |
        (
            (clinical["y_type"] == "drug")
            & (clinical["x_id"] == disease_id)
        )
    ].copy()

    print("\nCLINICAL REFERENCE DRUGS")

    for relation in CLINICAL_RELATIONS:

        relation_data = clinical_drugs[
            clinical_drugs["relation"] == relation
        ]

        drug_column = (
            "x_name"
            if not relation_data.empty
            and (relation_data["x_type"] == "drug").any()
            else "y_name"
        )

        drugs = sorted(
            relation_data[drug_column].dropna().unique()
        )

        print(f"\n{relation.upper()}: {len(drugs)} unique drugs")

        for drug in drugs:
            print("-", drug)

    print("\nSaved files:")
    print(EDGE_FILE)
    print(NODE_FILE)


if __name__ == "__main__":

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    selected_disease = search_disease()

    if selected_disease is not None:
        extract_subgraph(selected_disease)
