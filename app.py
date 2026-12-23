
import streamlit as st
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from difflib import get_close_matches

from src.graphsage_model import LinkPredictor


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

GRAPH_DIR = ROOT / "data" / "graph_augmented"
MODEL_DIR = ROOT / "models"

DEVICE = torch.device("cpu")


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Drug Repurposing",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 AI Drug Repurposing")
st.caption(
    "Disease-aware Knowledge Graph Augmentation "
    "and Relation-aware GraphSAGE"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    nodes = pd.read_csv(GRAPH_DIR / "node_mapping.csv")

    graph = dict(np.load(GRAPH_DIR / "graph_data.npz"))

    embeddings = np.load(
        MODEL_DIR / "embeddings_augmented.npy"
    )

    provenance_path = GRAPH_DIR / "external_edge_provenance.csv"

    if provenance_path.exists():
        external_edges = pd.read_csv(provenance_path)
    else:
        external_edges = pd.DataFrame()

    return nodes, graph, embeddings, external_edges


@st.cache_resource
def load_predictor():

    predictor = LinkPredictor(embedding_dim=32)

    predictor.load_state_dict(
        torch.load(
            MODEL_DIR / "link_predictor_augmented.pt",
            map_location=DEVICE,
            weights_only=True
        )
    )

    predictor.eval()

    return predictor


try:
    nodes, graph, embeddings, external_edges = load_data()
    predictor = load_predictor()

except Exception as error:
    st.error(f"Could not load project files: {error}")
    st.stop()


# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

nodes = nodes.sort_values("node_index").reset_index(drop=True)

if len(nodes) != len(embeddings):
    st.error("Node mapping and embedding dimensions do not match.")
    st.stop()

if not np.array_equal(
    nodes["node_index"].to_numpy(),
    np.arange(len(nodes))
):
    st.error("Node indices are not continuous.")
    st.stop()

diseases = nodes[
    nodes["kind"].str.lower() == "disease"
].copy()

drugs = nodes[
    nodes["kind"].str.lower() == "drug"
].copy()

node_lookup = nodes.set_index("node_index")


# --------------------------------------------------
# DISEASE SEARCH
# --------------------------------------------------

st.subheader("1. Search for a disease")

st.write(
    "Enter a disease name to find it in the knowledge graph."
)

with st.form("disease_search_form"):

    disease_query = st.text_input(
        "Disease name",
        placeholder="Example: Parkinson disease"
    )

    search_button = st.form_submit_button(
        "Search disease",
        type="primary"
    )

if search_button:

    st.session_state["disease_query"] = disease_query.strip()
    st.session_state.pop("prediction_results", None)

query = st.session_state.get("disease_query", "")

if not query:
    st.info("Enter a disease name to get started.")
    st.stop()


exact_matches = diseases[
    diseases["node_name"].str.lower() == query.lower()
]

partial_matches = diseases[
    diseases["node_name"].str.contains(
        query,
        case=False,
        na=False,
        regex=False
    )
]

if not exact_matches.empty:

    matches = exact_matches

elif not partial_matches.empty:

    matches = partial_matches

else:

    close_names = get_close_matches(
        query,
        diseases["node_name"].tolist(),
        n=10,
        cutoff=0.4
    )

    if close_names:

        matches = diseases[
            diseases["node_name"].isin(close_names)
        ]

        st.warning(
            "No exact match found. Here are similar disease names."
        )

    else:

        st.error(
            "Disease not found in the current knowledge graph."
        )
        st.stop()


if len(matches) == 1:

    selected_disease = matches.iloc[0]

else:

    selected_name = st.selectbox(
        "Select the correct disease",
        matches["node_name"].tolist()
    )

    selected_disease = matches[
        matches["node_name"] == selected_name
    ].iloc[0]


disease_index = int(selected_disease["node_index"])



# Create Monarch edges
monarch = external_edges[
    external_edges["relation"] == "monarch_disease_gene"
].copy()


parkinson_records = monarch[
    monarch["source_name"].str.contains(
        "parkinson", case=False, na=False
    )
    | monarch["target_name"].str.contains(
        "parkinson", case=False, na=False
    )
]







st.success(
    f"Selected disease: {selected_disease['node_name']}"
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button(
    "Predict Drug Candidates",
    type="primary",
    use_container_width=True
):

    # Clinical annotations

    indications = set(
        map(tuple, graph["drug_disease_edges"].astype(int).tolist())
    )

    off_label = set(
        map(tuple, graph["off_label_edges"].astype(int).tolist())
    )

    contraindications = set(
        map(tuple, graph["contraindication_edges"].astype(int).tolist())
    )

    known_indications = [
        drug_id for drug_id, disease_id in indications
        if disease_id == disease_index
    ]

    known_off_label = [
        drug_id for drug_id, disease_id in off_label
        if disease_id == disease_index
    ]

    known_contraindications = [
        drug_id for drug_id, disease_id in contraindications
        if disease_id == disease_index
    ]

    
    # --------------------------------------------------
    # DISEASE-SPECIFIC BIOLOGICAL MATCHING
    # --------------------------------------------------

    disease_genes = set()
    drug_targets = {}

    edge_index = np.asarray(graph["edge_index"])
    edge_type = np.asarray(graph["edge_type"])

    # PrimeKG disease-protein associations (relation ID 3)
    disease_protein_edges = edge_index[:, edge_type == 3]

    for source, target in disease_protein_edges.T:

        source = int(source)
        target = int(target)

        if source == disease_index:
            disease_genes.add(target)

        elif target == disease_index:
            disease_genes.add(source)

    # PrimeKG drug-protein associations (relation ID 5)
    drug_protein_edges = edge_index[:, edge_type == 5]

    for source, target in drug_protein_edges.T:

        source = int(source)
        target = int(target)

        source_kind = str(node_lookup.loc[source, "kind"]).lower()
        target_kind = str(node_lookup.loc[target, "kind"]).lower()

        if source_kind == "drug" and target_kind in ["gene/protein", "gene"]:
            drug_targets.setdefault(source, set()).add(target)

        elif target_kind == "drug" and source_kind in ["gene/protein", "gene"]:
            drug_targets.setdefault(target, set()).add(source)

    # External DrugCentral and Monarch associations
    if not external_edges.empty:

        for edge in external_edges.itertuples(index=False):

            source = int(edge.source_index)
            target = int(edge.target_index)
            relation = edge.relation

            if (
                source not in node_lookup.index
                or target not in node_lookup.index
            ):
                continue

            source_kind = str(node_lookup.loc[source, "kind"]).lower()
            target_kind = str(node_lookup.loc[target, "kind"]).lower()

            if relation == "monarch_disease_gene":

                if source_kind == "disease" and target_kind in ["gene/protein", "gene"]:
                    if source == disease_index:
                        disease_genes.add(target)

                elif target_kind == "disease" and source_kind in ["gene/protein", "gene"]:
                    if target == disease_index:
                        disease_genes.add(source)

            elif relation == "drugcentral_drug_target":

                if source_kind == "drug" and target_kind in ["gene/protein", "gene"]:
                    drug_targets.setdefault(source, set()).add(target)

                elif target_kind == "drug" and source_kind in ["gene/protein", "gene"]:
                    drug_targets.setdefault(target, set()).add(source)


    # --------------------------------------------------
    # DRUG RANKING
    # --------------------------------------------------

    candidate_indices = []
    candidate_names = []
    candidate_ids = []
    shared_gene_names = []
    shared_gene_counts = []
    biological_scores = []

    for _, drug in drugs.iterrows():

        drug_index = int(drug["node_index"])
        pair = (drug_index, disease_index)

        if (
            pair in indications
            or pair in off_label
            or pair in contraindications
        ):
            continue

        targets = drug_targets.get(drug_index, set())
        shared = disease_genes.intersection(targets)

        

        if disease_genes and targets:

            biological_score = len(shared) / np.sqrt(
                len(disease_genes) * len(targets)
            )

        else:

            biological_score = 0.0

        candidate_indices.append(drug_index)
        candidate_names.append(drug["node_name"])
        candidate_ids.append(drug["node_id"])
        shared_gene_counts.append(len(shared))
        biological_scores.append(biological_score)

        shared_gene_names.append(
            ", ".join(
                node_lookup.loc[
                    list(shared), "node_name"
                ].astype(str).tolist()
            )
        )

    if not candidate_indices:

        st.session_state.pop("prediction_results", None)
        st.warning("No unannotated candidates found.")

    else:

        drug_embeddings = torch.tensor(
            embeddings[candidate_indices],
            dtype=torch.float32
        )

        disease_embedding = torch.tensor(
            embeddings[disease_index],
            dtype=torch.float32
        ).unsqueeze(0).repeat(len(candidate_indices), 1)

        with torch.no_grad():

            raw_logits = predictor(
                drug_embeddings,
                disease_embedding
            )

            model_scores = torch.sigmoid(raw_logits).numpy()


        

        

        edge_index = np.asarray(graph["edge_index"])
        edge_type = np.asarray(graph["edge_type"])

        # Relation ID 3 = disease_protein
        relation_mask = edge_type == 3

        disease_protein_edges = edge_index[:, relation_mask]

        # Find edges connected to selected disease
        connected_mask = (
            (disease_protein_edges[0] == disease_index)
            | (disease_protein_edges[1] == disease_index)
        )

        connected_edges = disease_protein_edges[:, connected_mask]

        # Extract connected node indices
        gene_indices = np.unique(
            np.where(
                connected_edges[0] == disease_index,
                connected_edges[1],
                connected_edges[0]
            )
        )

        # Display connected nodes
        gene_rows = nodes[
            nodes["node_index"].isin(gene_indices)
        ]

        st.write("Connected nodes:", len(gene_rows))

        st.dataframe(
            gene_rows[["node_index", "node_name", "kind"]],
            hide_index=True
        )
        st.subheader("Relation ID Mapping")

        relation_classes = pd.read_csv(
            GRAPH_DIR / "relation_classes.csv"
        )
        st.subheader("RELATION ID MAPPING")
        st.write(relation_classes.to_dict("records"))

        st.dataframe(relation_classes, hide_index=True)
        st.write("Drugs with target associations:", len(drug_targets))

        st.write(
            "Candidates with target associations:",
            sum(bool(drug_targets.get(i, set())) for i in candidate_indices)
        )

        st.write(
            "Candidates with shared genes:",
            sum(
                bool(disease_genes.intersection(
                    drug_targets.get(i, set())
                ))
                for i in candidate_indices
            )
        )

        from collections import Counter

        gene_frequency = Counter()

        for targets in drug_targets.values():
            gene_frequency.update(disease_genes.intersection(targets))

        st.write("### Most frequently shared disease genes")

        gene_data = []

        for gene_index, count in gene_frequency.most_common(15):

            gene_name = node_lookup.loc[
                gene_index, "node_name"
            ]

            gene_data.append({
                "Gene": gene_name,
                "Node Index": gene_index,
                "Number of Drugs": count
            })

        st.write(pd.DataFrame(gene_data))

        emx2_index = 9315

        primekg_edges = graph["edge_index"][
            :, graph["edge_type"] == 5
        ]

        primekg_drugs = set()

        for source, target in primekg_edges.T:
            if int(source) == emx2_index:
                primekg_drugs.add(int(target))
            elif int(target) == emx2_index:
                primekg_drugs.add(int(source))

        primekg_drugs = {
            d for d in primekg_drugs
            if d in node_lookup.index
            and str(node_lookup.loc[d, "kind"]).lower() == "drug"
        }

        drugcentral_drugs = set()

        if not external_edges.empty:
            for edge in external_edges.itertuples(index=False):
                if edge.relation != "drugcentral_drug_target":
                    continue

                if int(edge.source_index) == emx2_index:
                    drugcentral_drugs.add(int(edge.target_index))
                elif int(edge.target_index) == emx2_index:
                    drugcentral_drugs.add(int(edge.source_index))

        st.write("### EMX2 target association sources")
        st.write("PrimeKG drug-protein associations:", len(primekg_drugs))
        st.write("DrugCentral associations:", len(drugcentral_drugs))

        st.write("### Sample drugs associated with EMX2")

        emx2_drug_names = [
            node_lookup.loc[d, "node_name"]
            for d in sorted(primekg_drugs)
        ]

        st.write(emx2_drug_names[:20])


        st.write("External relation counts:")

        if not external_edges.empty:
            st.write(external_edges["relation"].value_counts())

        st.write("Raw prediction logits:")

        st.write({
            "Minimum": float(raw_logits.min()),
            "Maximum": float(raw_logits.max()),
            "Mean": float(raw_logits.mean()),
            "Standard deviation": float(raw_logits.std())
        })

        st.write("Prediction scores:")

        st.write({
            "Minimum": float(model_scores.min()),
            "Maximum": float(model_scores.max()),
            "Mean": float(model_scores.mean()),
            "Standard deviation": float(model_scores.std())
        })

        st.write("Embedding diagnostics:")

        st.write({
            "Mean embedding standard deviation": float(
                embeddings.std(axis=0).mean()
            ),
            "Disease embedding norm": float(
                np.linalg.norm(embeddings[disease_index])
            ),
            "Mean drug embedding norm": float(
                np.linalg.norm(embeddings[candidate_indices], axis=1).mean()
            )
        })

        results = pd.DataFrame({
            "Drug": candidate_names,
            "Drug ID": candidate_ids,
            "Model Score": model_scores,
            "Shared Genes": shared_gene_counts,
            "Matching Genes": shared_gene_names,
            "Biological Score": biological_scores
        })

        results["Model Rank Score"] = (
            results["Model Score"].rank(pct=True)
        )

        if (
            disease_genes
            and any(score > 0 for score in biological_scores)
        ):

            results["Biological Rank Score"] = (
                results["Biological Score"].rank(pct=True)
            )

            results["Final Ranking Score"] = (
                0.30 * results["Model Rank Score"]
                + 0.70 * results["Biological Rank Score"]
            )

        else:

            results["Final Ranking Score"] = (
                results["Model Rank Score"]
            )

        results = results.sort_values(
            "Final Ranking Score",
            ascending=False
        ).reset_index(drop=True)

        results.insert(
            0, "Rank", range(1, len(results) + 1)
        )

        # Persist results across Streamlit reruns

        st.session_state["prediction_results"] = results
        st.session_state["prediction_disease_index"] = disease_index
        st.session_state["prediction_disease_name"] = (
            selected_disease["node_name"]
        )
        st.session_state["prediction_disease_genes"] = disease_genes
        st.session_state["prediction_drug_targets"] = drug_targets
        st.session_state["prediction_indications"] = known_indications
        st.session_state["prediction_off_label"] = known_off_label
        st.session_state["prediction_contraindications"] = (
            known_contraindications
        )


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if (
    "prediction_results" in st.session_state
    and st.session_state["prediction_disease_index"] == disease_index
):

    results = st.session_state["prediction_results"]

    disease_genes = st.session_state["prediction_disease_genes"]
    drug_targets = st.session_state["prediction_drug_targets"]

    known_indications = st.session_state["prediction_indications"]
    known_off_label = st.session_state["prediction_off_label"]
    known_contraindications = st.session_state[
        "prediction_contraindications"
    ]

    # --------------------------------------------------
    # CLINICAL ANNOTATIONS
    # --------------------------------------------------

    st.divider()
    

    def get_drug_names(indices):

        return [
            node_lookup.loc[index, "node_name"]
            for index in indices
            if index in node_lookup.index
        ]

    

    # --------------------------------------------------
    # DISEASE GENES
    # --------------------------------------------------

    st.divider()
    st.subheader("3. Disease-associated Gene Analysis")

    st.metric(
        "Matched disease-associated genes",
        len(disease_genes)
    )

    if disease_genes:

        gene_names = sorted(
            node_lookup.loc[
                list(disease_genes), "node_name"
            ].astype(str).unique()
        )

        with st.expander("View disease-associated genes"):
            st.write(", ".join(gene_names))

    else:

        st.warning(
            "No matched Monarch disease-gene associations were found. "
            "Gene-based ranking cannot be applied reliably."
        )

    # --------------------------------------------------
    # DRUG RANKING
    # --------------------------------------------------

    st.divider()
    st.subheader("4. Disease-specific Drug Candidates")

    if disease_genes and results["Biological Score"].gt(0).any():

        st.info(
            "Ranking combines GraphSAGE predictions (30%) "
            "and disease-gene/drug-target overlap (70%)."
        )

    else:

        st.warning(
            "Gene overlap data is unavailable for this disease. "
            "Showing GraphSAGE-only rankings."
        )

    st.caption(
        f"{len(results)} unannotated candidates ranked."
    )

    st.dataframe(
        results[
            [
                "Rank",
                "Drug",
                "Final Ranking Score",
                "Shared Genes",
                "Matching Genes"
            ]
        ].head(10),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        results.head(10).set_index("Drug")["Final Ranking Score"]
    )

    st.download_button(
        "Download Complete Drug Ranking",
        results.to_csv(index=False).encode("utf-8"),
        file_name="disease_specific_drug_ranking.csv",
        mime="text/csv"
    )

    with st.expander("How are these candidates ranked?"):

        st.write(
            "The system compares genes associated with the selected "
            "disease in Monarch against drug targets from DrugCentral. "
            "Candidates with more overlapping genes receive a stronger "
            "biological matching score. This is combined with the "
            "GraphSAGE model's ranking."
        )

        st.caption(
            "Gene overlap is a prioritization heuristic, not evidence "
            "that a drug treats the disease. Missing gene associations "
            "do not imply that a drug is ineffective."
        )

    # --------------------------------------------------
    # EXPLAINABILITY
    # --------------------------------------------------

    st.divider()
    st.subheader("5. Drug Prediction Explainability")

    top_drugs = results.head(10)["Drug"].tolist()

    selected_drug_name = st.selectbox(
        "Select a drug to explain its prediction",
        top_drugs
    )

    selected_drug = drugs[
        drugs["node_name"] == selected_drug_name
    ].iloc[0]

    selected_drug_index = int(
        selected_drug["node_index"]
    )

    selected_pair = results[
        results["Drug"] == selected_drug_name
    ].iloc[0]

    targets = drug_targets.get(selected_drug_index, set())
    shared = disease_genes.intersection(targets)

    st.write("**Shared disease genes:**")

    if shared:
        gene_names = [
            node_lookup.loc[g, "node_name"]
            for g in sorted(shared)
        ]
        st.write(gene_names)
    else:
        st.write("No shared genes found for this drug.")
    shared = disease_genes.intersection(targets)

    st.markdown(f"**Selected drug:** {selected_drug_name}")

    col1, col2 = st.columns(2)

    col1.metric(
        "GraphSAGE Score",
        f"{selected_pair['Model Score']:.4f}"
    )

    col2.metric(
        "Shared Genes",
        len(shared)
    )

    if shared:

        explanation_rows = []

        for gene_index in sorted(shared):

            gene_name = node_lookup.loc[
                gene_index, "node_name"
            ]

            explanation_rows.append({
                "Disease-associated gene": gene_name,
                "Drug target": gene_name,
                "Evidence": (
                    "Shared disease-gene / drug-target connection"
                )
            })

        explanation_df = pd.DataFrame(explanation_rows)

        st.success(
            f"Found {len(shared)} shared gene connections "
            "between this disease and drug."
        )

        st.dataframe(
            explanation_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("**Explanation of the prediction**")

        st.write(
            f"{selected_drug_name} targets {len(targets)} genes "
            f"in the knowledge graph. Of these, {len(shared)} "
            "are also associated with the selected disease. "
            "These shared connections contribute to its "
            "biological ranking."
        )

    else:

        st.warning(
            "No shared disease-gene and drug-target connections "
            "were found for this candidate."
        )

    st.caption(
        "This explanation displays supporting knowledge-graph "
        "connections. It is not a direct attribution of the "
        "GraphSAGE model's internal predictions and does not "
        "establish therapeutic effectiveness."
    )

else:

    st.info(
        "Click 'Predict Drug Candidates' to generate rankings "
        "and explanations for the selected disease."
    )
