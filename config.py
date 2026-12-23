
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
GRAPH_DIR = DATA_DIR / "graph"

# Raw dataset directories
DRUGCENTRAL_DIR = RAW_DIR / "DrugCentral"
MONARCH_DIR = RAW_DIR / "Monarch"
HETIONET_DIR = RAW_DIR / "Hetionet"

# Model and output directories
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
EXPLANATION_DIR = OUTPUT_DIR / "explanations"

# GraphSAGE parameters
HIDDEN_DIM = 64
EMBEDDING_DIM = 32
NUM_LAYERS = 2

# Training parameters
LEARNING_RATE = 0.001
EPOCHS = 50
RANDOM_SEED = 42
