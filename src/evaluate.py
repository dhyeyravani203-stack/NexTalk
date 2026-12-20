"""
evaluate.py
-----------
Stage 3 (evaluation) of the NexTalk pipeline.

Loads the saved classifier and vectorizer, runs inference on the
held-out test set, and writes:

  reports/classification_report.txt
  reports/confusion_matrix.png
  reports/model_metrics.json   (merged with training summary)

Run from the project root:
    python -m src.evaluate
"""

import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe in all environments
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    CATEGORIES,
    CLASSIFIER_PATH,
    VECTORIZER_PATH,
    REPORT_CLASSIFICATION,
    REPORT_CONFUSION_IMG,
    REPORT_METRICS_JSON,
    REPORTS_DIR,
)
from src.preprocess import load_and_prepare

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate() -> dict:
    """
    Evaluate the saved model against the held-out test set.

    Returns
    -------
    dict
        All evaluation metrics.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # ------------------------------------------------------------------
    # Load saved artefacts
    # ------------------------------------------------------------------
    _assert_model_files_exist()
    clf        = joblib.load(CLASSIFIER_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    logger.info("Model artefacts loaded.")

    # ------------------------------------------------------------------
    # Prepare the same test set that was used during training
    # ------------------------------------------------------------------
    _, X_test, _, y_test = load_and_prepare()
    X_test_tfidf = vectorizer.transform(X_test)

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------
    y_pred   = clf.predict(X_test_tfidf)
    y_proba  = clf.predict_proba(X_test_tfidf)

    # ------------------------------------------------------------------
    # Scalar metrics
    # ------------------------------------------------------------------
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_test, y_pred,    average="weighted", zero_division=0)
    f1        = f1_score(y_test, y_pred,        average="weighted", zero_division=0)

    logger.info(
        "Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
        accuracy, precision, recall, f1,
    )

    # ------------------------------------------------------------------
    # Classification report
    # ------------------------------------------------------------------
    report_str = classification_report(
        y_test, y_pred,
        target_names=sorted(set(y_test) | set(y_pred)),
        zero_division=0,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_CLASSIFICATION, "w", encoding="utf-8") as fh:
        fh.write("NexTalk – Customer Support Intelligence\n")
        fh.write("Classification Report\n")
        fh.write("=" * 70 + "\n\n")
        fh.write(report_str)
    logger.info("Classification report saved → %s", REPORT_CLASSIFICATION)

    # ------------------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------------------
    _plot_confusion_matrix(y_test, y_pred, REPORT_CONFUSION_IMG)
    logger.info("Confusion matrix saved → %s", REPORT_CONFUSION_IMG)

    # ------------------------------------------------------------------
    # Metrics JSON
    # ------------------------------------------------------------------
    # Load existing (may contain training summary from train.py)
    existing: dict = {}
    if REPORT_METRICS_JSON.exists():
        with open(REPORT_METRICS_JSON, encoding="utf-8") as fh:
            existing = json.load(fh)

    # Per-category metrics
    per_cat: dict = {}
    labels = sorted(set(y_test))
    for i, cat in enumerate(clf.classes_):
        if cat in labels:
            mask = [t == cat for t in y_test]
            pred_mask = [p == cat for p in y_pred]
            cat_acc = sum(a == b for a, b in zip(y_test, y_pred) if a == cat) / sum(mask)
            per_cat[cat] = {
                "precision": round(
                    precision_score(y_test, y_pred, labels=[cat],
                                    average="micro", zero_division=0), 4),
                "recall": round(
                    recall_score(y_test, y_pred, labels=[cat],
                                 average="micro", zero_division=0), 4),
                "f1": round(
                    f1_score(y_test, y_pred, labels=[cat],
                             average="micro", zero_division=0), 4),
                "accuracy": round(cat_acc, 4),
            }

    eval_metrics = {
        "accuracy"           : round(accuracy, 6),
        "precision_weighted" : round(precision, 6),
        "recall_weighted"    : round(recall, 6),
        "f1_weighted"        : round(f1, 6),
        "test_samples"       : len(y_test),
        "per_category"       : per_cat,
    }
    existing.update(eval_metrics)

    with open(REPORT_METRICS_JSON, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2)
    logger.info("Metrics JSON saved → %s", REPORT_METRICS_JSON)

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy           : {accuracy * 100:.2f}%")
    print(f"  Weighted Precision : {precision * 100:.2f}%")
    print(f"  Weighted Recall    : {recall * 100:.2f}%")
    print(f"  Weighted F1-score  : {f1 * 100:.2f}%")
    print("=" * 50)
    print("\nPer-category classification report:\n")
    print(report_str)
    print(f"Reports saved to: {REPORTS_DIR}")

    return existing


# ---------------------------------------------------------------------------
# Helper: confusion matrix plot
# ---------------------------------------------------------------------------

def _plot_confusion_matrix(y_true: list, y_pred: list, save_path: Path) -> None:
    """Create and save a normalised confusion matrix heat-map."""
    labels    = sorted(set(y_true) | set(y_pred))
    cm        = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm   = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # Short display names for the axes
    short_names = [lbl.replace("_", "\n") for lbl in labels]

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=short_names,
        yticklabels=short_names,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Proportion"},
    )
    ax.set_xlabel("Predicted Category", fontsize=12, labelpad=10)
    ax.set_ylabel("True Category",      fontsize=12, labelpad=10)
    ax.set_title("Confusion Matrix – NexTalk Classifier\n(normalised by true class)",
                 fontsize=13, pad=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Utility used by other modules
# ---------------------------------------------------------------------------

def _assert_model_files_exist() -> None:
    missing = []
    if not CLASSIFIER_PATH.exists():
        missing.append(str(CLASSIFIER_PATH))
    if not VECTORIZER_PATH.exists():
        missing.append(str(VECTORIZER_PATH))
    if missing:
        raise FileNotFoundError(
            "Trained model files not found:\n  " + "\n  ".join(missing) +
            "\nRun `python -m src.train` first."
        )


def load_metrics() -> dict:
    """Return the saved metrics dict, or an empty dict if not found."""
    if REPORT_METRICS_JSON.exists():
        with open(REPORT_METRICS_JSON, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


if __name__ == "__main__":
    evaluate()
