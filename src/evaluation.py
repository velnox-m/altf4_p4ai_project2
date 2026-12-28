import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import config


def calculate_metrics(model, X: pd.DataFrame, y: pd.Series) -> dict:
    predictions = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision_small_size": precision_score(y, predictions, pos_label=1, zero_division=0),
        "recall_small_size": recall_score(y, predictions, pos_label=1, zero_division=0),
        "f1_small_size": f1_score(y, predictions, pos_label=1, zero_division=0),
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, list(model.classes_).index(1)]
        metrics["roc_auc"] = roc_auc_score(y, probabilities)

    return {key: float(value) for key, value in metrics.items()}


def save_evaluation_plots(model, X: pd.DataFrame, y: pd.Series, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, list(model.classes_).index(1)]

    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y,
        predictions,
        labels=[0, 1],
        display_labels=[config.CLASS_NAMES[0], config.CLASS_NAMES[1]],
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title("Confusion Matrix — Held-out Test Set")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(y, probabilities)
    auc_value = roc_auc_score(y, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(false_positive_rate, true_positive_rate, label=f"ROC AUC = {auc_value:.3f}")
    axis.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("ROC Curve — Held-out Test Set")
    axis.legend(loc="lower right")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close(figure)

    precision, recall, _ = precision_recall_curve(y, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(recall, precision)
    axis.set_xlabel("Recall (small-size)")
    axis.set_ylabel("Precision (small-size)")
    axis.set_title("Precision–Recall Curve — Held-out Test Set")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(figure)


def save_classification_report(model, X: pd.DataFrame, y: pd.Series, path: Path):
    report = classification_report(
        y,
        model.predict(X),
        labels=[0, 1],
        target_names=[config.CLASS_NAMES[0], config.CLASS_NAMES[1]],
        zero_division=0,
        digits=3,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report + "\n", encoding="utf-8")
    return report


def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
