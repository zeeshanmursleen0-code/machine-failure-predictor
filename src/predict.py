"""Load the final model from MLflow and predict one machine.

Run from the project folder:  python -m src.predict
"""
import json

import mlflow
import mlflow.pytorch
import pandas as pd

from src import config
from src.data_prep import add_features, transform
from src.train import predict_proba


def main():
    mlflow.set_tracking_uri(config.TRACKING_URI)
    model = mlflow.pytorch.load_model((config.ARTIFACT_DIR / "model_uri.txt").read_text())
    scaler = json.loads((config.ARTIFACT_DIR / "scaler.json").read_text())

    sample = {"type": "L", "air_temp": 302.0, "process_temp": 310.0,
              "speed": 1350, "torque": 60.0, "wear": 210}
    x = transform(add_features(pd.DataFrame([sample])), scaler)
    print("Input:", sample)
    print(f"Failure score: {predict_proba(model, x)[0]:.3f}")


if __name__ == "__main__":
    main()
