"""Metrics, alert threshold and plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             fbeta_score, precision_score, recall_score)


def best_threshold(y_true, proba):
    """Pick the threshold with the best F2 score (recall counts more than precision)."""
    options = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(y_true, proba >= t, beta=2, zero_division=0) for t in options]
    return float(options[int(np.argmax(scores))])


def metrics(y_true, proba, threshold):
    predicted = proba >= threshold
    return {
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, proba)),
    }


def confusion(y_true, proba, threshold):
    """[[true negatives, false alarms], [missed failures, caught failures]]"""
    return confusion_matrix(y_true, proba >= threshold, labels=[0, 1]).tolist()


def plot_loss(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, history["train_loss"], label="Training loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.axvline(history["best_epoch"], color="grey", linestyle="--",
                label=f"Best epoch ({history['best_epoch']})")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted BCE loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_confusion(matrix, path):
    plt.figure(figsize=(4, 4))
    plt.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, matrix[i][j], ha="center", va="center",
                     bbox={"facecolor": "white", "edgecolor": "none"})
    plt.xticks([0, 1], ["OK", "Failure"])
    plt.yticks([0, 1], ["OK", "Failure"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
