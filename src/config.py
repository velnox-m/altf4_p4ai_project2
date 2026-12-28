from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
MODEL_DIR = ROOT_DIR / "models"
DATABASE_PATH = DATA_DIR / "exoplanets.db"

TABLE_NAME = "exoplanets"
ID_COLUMN = "pl_name"
DISCOVERY_METHOD_COLUMN = "discoverymethod"
HOST_COLUMN = "hostname"
TARGET_COLUMN = "is_terrestrial"
RADIUS_COLUMN = "pl_rade"
RADIUS_THRESHOLD = 2.0
TRAINING_METHOD = "Transit"

FEATURE_COLUMNS = [
    "pl_bmasse",
    "pl_orbper",
    "pl_orbsmax",
    "pl_insol",
    "pl_eqt",
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
]

CLASS_NAMES = {0: "larger_size", 1: "small_size"}
RANDOM_STATE = 42
N_SPLITS = 5
SCORING = "f1"

BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
CLASSIFICATION_REPORT_PATH = OUTPUT_DIR / "classification_report.txt"
GRID_RESULTS_PATH = OUTPUT_DIR / "grid_search_results.csv"
MODEL_COMPARISON_PATH = OUTPUT_DIR / "model_comparison.csv"
