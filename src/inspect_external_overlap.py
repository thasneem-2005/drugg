
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

nodes = pd.read_csv(ROOT / "data/graph/node_mapping.csv")
print("\nPRIMEKG NODE MAPPING")
print("Columns:", nodes.columns.tolist())

for kind in ["drug", "gene/protein", "disease", "effect/phenotype"]:
    subset = nodes[nodes["kind"] == kind]
    print(f"\n{kind}: {len(subset)}")
    print(subset[["node_id", "node_name", "source"]].head(8).to_string(index=False))

# --------------------------------------------------
# DRUGCENTRAL: Drug-target interactions
# --------------------------------------------------

dc_path = ROOT / "data/raw/DrugCentral/drug.target.interaction.tsv.gz"
dc = pd.read_csv(dc_path, sep="\t", compression="gzip", low_memory=False)

dc["GENE"] = dc["GENE"].astype("string").str.strip().str.upper()

primekg_genes = set(
    nodes.loc[nodes["kind"] == "gene/protein", "node_name"]
    .dropna().astype(str).str.strip().str.upper()
)

dc_genes = set(dc["GENE"].dropna())
matched_dc_genes = dc_genes & primekg_genes

print("\nDRUGCENTRAL OVERLAP")
print("Total interaction rows:", len(dc))
print("Unique drug names:", dc["DRUG_NAME"].nunique())
print("Unique DrugCentral STRUCT_IDs:", dc["STRUCT_ID"].nunique())
print("Unique target genes:", len(dc_genes))
print("Genes matching PrimeKG names:", len(matched_dc_genes))
print("Sample matched genes:", sorted(matched_dc_genes)[:20])

# --------------------------------------------------
# MONARCH: Causal gene-disease associations
# --------------------------------------------------

monarch_path = ROOT / "data/raw/Monarch/causal_gene_to_disease_association.all.tsv.gz"
monarch = pd.read_csv(
    monarch_path, sep="\t", compression="gzip", low_memory=False
)

human = monarch[
    monarch["subject_taxon"].astype("string") == "NCBITaxon:9606"
].copy()

human["subject_label"] = (
    human["subject_label"].astype("string").str.strip().str.upper()
)

monarch_genes = set(human["subject_label"].dropna())
matched_monarch_genes = monarch_genes & primekg_genes

primekg_disease_ids = set(
    nodes.loc[nodes["kind"] == "disease", "node_id"].dropna().astype(str)
)

monarch_disease_ids = set(human["object"].dropna().astype(str))
matched_disease_ids = monarch_disease_ids & primekg_disease_ids

print("\nMONARCH CAUSAL GENE-DISEASE OVERLAP")
print("Total Monarch rows:", len(monarch))
print("Human association rows:", len(human))
print("Unique human genes:", len(monarch_genes))
print("Genes matching PrimeKG names:", len(matched_monarch_genes))
print("Unique MONDO disease IDs:", len(monarch_disease_ids))
print("Disease IDs matching PrimeKG node IDs:", len(matched_disease_ids))
print("Sample matched genes:", sorted(matched_monarch_genes)[:20])

print("\nSample Monarch disease IDs:")
print(sorted(monarch_disease_ids)[:15])

# --------------------------------------------------
# MONARCH: Gene-phenotype associations
# --------------------------------------------------

phenotype_path = ROOT / "data/raw/Monarch/gene_to_phenotypic_feature_association.all.tsv.gz"
phenotypes = pd.read_csv(
    phenotype_path, sep="\t", compression="gzip", low_memory=False
)

human_pheno = phenotypes[
    phenotypes["subject_taxon"].astype("string") == "NCBITaxon:9606"
].copy()

print("\nMONARCH HUMAN GENE-PHENOTYPE DATA")
print("Total rows:", len(phenotypes))
print("Human rows:", len(human_pheno))
print("Unique human genes:", human_pheno["subject"].nunique())
print("Unique phenotypes:", human_pheno["object"].nunique())

print("\nINSPECTION COMPLETE")
