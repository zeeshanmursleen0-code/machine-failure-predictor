"""Save results and model weights as small JavaScript files for the web app."""
import json

from src import config


def export_web(model, scaler, threshold, results):
    weights = {name: tensor.cpu().tolist() for name, tensor in model.state_dict().items()}
    payload = {"weights": weights, "scaler": scaler, "threshold": threshold}
    for filename, variable, data in (("model.js", "MODEL", payload),
                                     ("results.js", "RESULTS", results)):
        path = config.WEB_DIR / filename
        path.write_text(f"window.{variable} = {json.dumps(data)};\n", encoding="utf-8")
