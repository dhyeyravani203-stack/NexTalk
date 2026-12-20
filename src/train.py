"""
train.py
--------
Stage 2 & 3 of the NexTalk pipeline: TF-IDF vectorisation and
Logistic Regression training.

Run from the project root:
    python -m src.train

Outputs
-------
models/classifier.pkl       – trained Logistic Regression model
models/tfidf_vectorizer.pkl – fitted TF-IDF vectorizer
"""

import json
import logging
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.config import (
    CLASSIFIER_PATH,
    VECTORIZER_PATH,
    MODELS_DIR,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_MIN_DF,
    TFIDF_SUBLINEAR_TF,
    LR_MAX_ITER,
    LR_CLASS_WEIGHT,
    LR_RANDOM_STATE,
    LR_SOLVER,
    LR_C,
    REPORT_TRAINING_TXT,
    REPORT_METRICS_JSON,
    REPORTS_DIR,
)
from src.preprocess import load_and_prepare

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train() -> dict:
    """
    Full training pipeline:

    1. Load and preprocess the dataset.
    2. Fit TF-IDF vectorizer on training text only.
    3. Train Logistic Regression on TF-IDF features.
    4. Evaluate on held-out test set (accuracy only here;
       full metrics are written by evaluate.py).
    5. Serialise the classifier and vectorizer.
    6. Write a training summary.

    Returns
    -------
    dict
        Summary information: accuracy, training time, etc.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    logger.info("Loading and preprocessing dataset …")
    X_train, X_test, y_train, y_test = load_and_prepare()

    # ------------------------------------------------------------------
    # 2. TF-IDF vectorisation
    # ------------------------------------------------------------------
    logger.info("Fitting TF-IDF vectorizer (max_features=%d, ngram_range=%s) …",
                TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE)

    # IMPORTANT: fit ONLY on training data to avoid data leakage.
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        # We deliberately do NOT remove stop-words here because negation
        # words like "not", "never", "no" carry important semantic signal
        # in customer-support messages.
        stop_words=None,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)   # fit + transform training data
    X_test_tfidf  = vectorizer.transform(X_test)        # transform test data only

    logger.info(
        "Vocabulary size: %d  |  Feature matrix: %s",
        len(vectorizer.vocabulary_),
        X_train_tfidf.shape,
    )

    # ------------------------------------------------------------------
    # 3. Model training
    # ------------------------------------------------------------------
    logger.info("Training Logistic Regression …")
    start = time.time()

    clf = LogisticRegression(
        C=LR_C,
        max_iter=LR_MAX_ITER,
        class_weight=LR_CLASS_WEIGHT,
        solver=LR_SOLVER,
        random_state=LR_RANDOM_STATE,
        # multi_class="multinomial" is now the default and will be enforced
        # from scikit-learn 1.7; we leave it at the default to stay clean.
    )
    clf.fit(X_train_tfidf, y_train)

    elapsed = time.time() - start
    logger.info("Training complete in %.2f seconds.", elapsed)

    # ------------------------------------------------------------------
    # 4. Quick accuracy check on test set
    # ------------------------------------------------------------------
    y_pred = clf.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    logger.info("Test accuracy: %.4f (%.2f%%)", accuracy, accuracy * 100)

    # ------------------------------------------------------------------
    # 5. Serialise artefacts
    # ------------------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(clf,        CLASSIFIER_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    logger.info("Classifier saved  → %s", CLASSIFIER_PATH)
    logger.info("Vectorizer saved  → %s", VECTORIZER_PATH)

    # ------------------------------------------------------------------
    # 6. Write training summary
    # ------------------------------------------------------------------
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "train_samples"   : len(X_train),
        "test_samples"    : len(X_test),
        "vocabulary_size" : len(vectorizer.vocabulary_),
        "ngram_range"     : list(TFIDF_NGRAM_RANGE),
        "max_features"    : TFIDF_MAX_FEATURES,
        "lr_C"            : LR_C,
        "lr_solver"       : LR_SOLVER,
        "lr_max_iter"     : LR_MAX_ITER,
        "lr_class_weight" : LR_CLASS_WEIGHT,
        "training_time_s" : round(elapsed, 4),
        "test_accuracy"   : round(accuracy, 6),
    }

    with open(REPORT_TRAINING_TXT, "w", encoding="utf-8") as fh:
        fh.write("NexTalk – Customer Support Intelligence\n")
        fh.write("Training Summary\n")
        fh.write("=" * 50 + "\n")
        for k, v in summary.items():
            fh.write(f"{k:<25}: {v}\n")

    # Merge with any existing metrics JSON (evaluate.py may add more later)
    existing = {}
    if REPORT_METRICS_JSON.exists():
        with open(REPORT_METRICS_JSON, encoding="utf-8") as fh:
            existing = json.load(fh)
    existing.update(summary)
    with open(REPORT_METRICS_JSON, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2)

    logger.info("Training summary written to %s", REPORT_TRAINING_TXT)

    print(f"\n{'='*50}")
    print("TRAINING COMPLETE")
    print(f"{'='*50}")
    print(f"  Train samples : {summary['train_samples']}")
    print(f"  Test  samples : {summary['test_samples']}")
    print(f"  Vocabulary    : {summary['vocabulary_size']} terms")
    print(f"  Test accuracy : {accuracy*100:.2f}%")
    print(f"  Duration      : {elapsed:.2f}s")
    print(f"{'='*50}\n")
    print("Next step → python -m src.evaluate")

    return summary


if __name__ == "__main__":
    train()
