"""Tune with Optuna, track every run in MLflow, then test the best model once.

Run from the project folder:  python -m src.tune
"""
import json

import mlflow
import mlflow.pytorch
import optuna
from sklearn.ensemble import RandomForestClassifier

from src import config
from src.data_prep import prepare
from src.evaluate import best_threshold, confusion, metrics, plot_confusion, plot_loss
from src.export_model import export_web
from src.train import predict_proba, train_model

RANGES = {
    "lr": "0.0003 to 0.01 (log scale)",
    "hidden1": "32, 64, 128",
    "hidden2": "16, 32, 64",
    "dropout": "0.0 to 0.5",
    "batch_size": "32, 64, 128",
    "weight_decay": "0.000001 to 0.01 (log scale)",
}


def suggest(trial):
    return {
        "lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True),
        "hidden1": trial.suggest_categorical("hidden1", [32, 64, 128]),
        "hidden2": trial.suggest_categorical("hidden2", [16, 32, 64]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }


def main():
    sets, scaler = prepare()
    x_val, y_val = sets["val"]
    x_test, y_test = sets["test"]
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    runs = []

    def objective(trial):
        params = suggest(trial)
        with mlflow.start_run(run_name=f"trial-{trial.number + 1}", nested=True):
            mlflow.log_params(params)
            model, history = train_model(params, sets)
            score = metrics(y_val, predict_proba(model, x_val), 0.5)["pr_auc"]
            mlflow.log_metric("best_val_pr_auc", score)
            runs.append({"trial": trial.number + 1, "val_pr_auc": score, **params})
        return score

    with mlflow.start_run(run_name="optuna-search"):
        mlflow.log_params({"n_trials": config.N_TRIALS, "seed": config.SEED})
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=config.SEED))
        study.optimize(objective, n_trials=config.N_TRIALS)

    # Final model: chosen on validation data, then tested exactly once.
    params = study.best_params
    with mlflow.start_run(run_name="final-model") as run:
        mlflow.log_params(params)
        model, history = train_model(params, sets)
        threshold = best_threshold(y_val, predict_proba(model, x_val))
        test_proba = predict_proba(model, x_test)
        test_scores = metrics(y_test, test_proba, threshold)
        matrix = confusion(y_test, test_proba, threshold)

        forest = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                        random_state=config.SEED).fit(*sets["train"])
        forest_threshold = best_threshold(y_val, forest.predict_proba(x_val)[:, 1])
        forest_scores = metrics(y_test, forest.predict_proba(x_test)[:, 1], forest_threshold)

        mlflow.log_param("threshold", threshold)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.log_metrics({f"forest_test_{k}": v for k, v in forest_scores.items()})
        plot_loss(history, config.ARTIFACT_DIR / "loss_curve.png")
        plot_confusion(matrix, config.ARTIFACT_DIR / "confusion_matrix.png")
        (config.ARTIFACT_DIR / "scaler.json").write_text(json.dumps(scaler))
        mlflow.log_artifacts(str(config.ARTIFACT_DIR))
        info = mlflow.pytorch.log_model(model, name="model",
                                        serialization_format="pickle")
        (config.ARTIFACT_DIR / "model_uri.txt").write_text(info.model_uri)

        results = {
            "splits": {name: {"rows": len(y), "failures": int(y.sum())}
                       for name, (_, y) in sets.items()},
            "best_params": params,
            "ranges": RANGES,
            "threshold": threshold,
            "test": test_scores,
            "forest": forest_scores,
            "confusion": matrix,
            "history": history,
            "runs": sorted(runs, key=lambda r: r["val_pr_auc"], reverse=True),
            "run_id": run.info.run_id,
        }
        export_web(model, scaler, threshold, results)

    print("Best settings:", params)
    print("Test scores:", {k: round(v, 3) for k, v in test_scores.items()})
    print("Confusion matrix:", matrix)


if __name__ == "__main__":
    main()
