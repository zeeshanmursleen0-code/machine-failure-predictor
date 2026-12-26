"""Settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
ARTIFACT_DIR = ROOT / "artifacts"
WEB_DIR = ROOT / "web"

TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "machine-failure-predictor"

SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15
MAX_EPOCHS = 100
PATIENCE = 15
N_TRIALS = 30

# Original CSV column name -> short name. The ID and failure-type columns
# are left out on purpose: failure types would reveal the answer (leakage).
COLUMNS = {
    "Type": "type",
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "wear",
    "Machine failure": "failure",
}
NUMERIC = ["air_temp", "process_temp", "speed", "torque", "wear", "temp_diff", "power"]
TYPES = ["L", "M", "H"]
FEATURES = NUMERIC + [f"type_{t}" for t in TYPES]
