"""
predict.py
----------
Stage 4a – Model serialisation and single-message prediction.

Loads the trained classifier and vectorizer from disk on first use
and caches them in module-level variables so the files are only
read once per process.

Public API
----------
predict(message) -> dict
    Returns full prediction result with category, confidence, and
    per-class probability distribution.
"""

import logging
import re
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from src.config import (
    CLASSIFIER_PATH,
    VECTORIZER_PATH,
    CATEGORIES,
    CATEGORY_DISPLAY,
    MIN_MEANINGFUL_TOKENS,
)
from src.preprocess import preprocess_text

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------
_clf        = None
_vectorizer = None


def _load_artefacts() -> None:
    """Load classifier and vectorizer from disk into module-level cache."""
    global _clf, _vectorizer

    missing = []
    if not CLASSIFIER_PATH.exists():
        missing.append(str(CLASSIFIER_PATH))
    if not VECTORIZER_PATH.exists():
        missing.append(str(VECTORIZER_PATH))
    if missing:
        raise FileNotFoundError(
            "Trained model files not found:\n  " + "\n  ".join(missing) +
            "\nRun  python -m src.train  to train and save the model first."
        )

    _clf        = joblib.load(CLASSIFIER_PATH)
    _vectorizer = joblib.load(VECTORIZER_PATH)
    logger.info("Model artefacts loaded from disk.")


def get_model():
    """Return (classifier, vectorizer), loading them on first call."""
    global _clf, _vectorizer
    if _clf is None or _vectorizer is None:
        _load_artefacts()
    return _clf, _vectorizer


# ---------------------------------------------------------------------------
# Public prediction function
# ---------------------------------------------------------------------------

def predict(message: str) -> dict:
    """
    Classify a customer support message.

    Parameters
    ----------
    message : str
        Raw customer-support message.

    Returns
    -------
    dict with keys:
        original_message  : str   – the input as provided
        cleaned_message   : str   – after preprocessing
        predicted_category: str   – e.g. "REFUND_REQUEST"
        display_category  : str   – human-readable name
        confidence        : float – max predicted class probability (0–1)
        confidence_pct    : float – confidence * 100
        all_probabilities : dict  – {category: probability} for all classes
        is_valid_input    : bool  – False if the message is empty / gibberish
        validation_reason : str   – reason if input is invalid, else ""
    """
    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    result_base = {
        "original_message"  : message,
        "cleaned_message"   : "",
        "predicted_category": "",
        "display_category"  : "",
        "confidence"        : 0.0,
        "confidence_pct"    : 0.0,
        "all_probabilities" : {},
        "is_valid_input"    : False,
        "validation_reason" : "",
    }

    if not isinstance(message, str) or not message.strip():
        result_base["validation_reason"] = "Message is empty."
        return result_base

    cleaned = preprocess_text(message)

    if not cleaned:
        result_base["validation_reason"] = "Message contains no processable text."
        return result_base

    # Count meaningful tokens (letters/digits) to catch all-punctuation input
    tokens = [t for t in cleaned.split() if re.search(r"[a-z0-9]", t)]
    if len(tokens) < MIN_MEANINGFUL_TOKENS:
        result_base["cleaned_message"]   = cleaned
        result_base["validation_reason"] = (
            f"Message too short: found {len(tokens)} meaningful token(s); "
            f"minimum required is {MIN_MEANINGFUL_TOKENS}."
        )
        return result_base

    # ------------------------------------------------------------------
    # Vectorise and classify
    # ------------------------------------------------------------------
    clf, vectorizer = get_model()

    X = vectorizer.transform([cleaned])

    # Check how many vocabulary terms were actually found
    if X.nnz == 0:
        result_base["cleaned_message"]   = cleaned
        result_base["validation_reason"] = (
            "Message contains no vocabulary recognised by the model. "
            "Please use standard customer-support language."
        )
        return result_base

    proba_array = clf.predict_proba(X)[0]  # shape: (n_classes,)
    classes     = clf.classes_             # ordered class labels

    pred_idx    = int(np.argmax(proba_array))
    pred_cat    = classes[pred_idx]
    confidence  = float(proba_array[pred_idx])

    all_probs = {cls: round(float(p), 6) for cls, p in zip(classes, proba_array)}

    return {
        "original_message"  : message,
        "cleaned_message"   : cleaned,
        "predicted_category": pred_cat,
        "display_category"  : CATEGORY_DISPLAY.get(pred_cat, pred_cat),
        "confidence"        : confidence,
        "confidence_pct"    : round(confidence * 100, 2),
        "all_probabilities" : all_probs,
        "is_valid_input"    : True,
        "validation_reason" : "",
    }


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    samples = [
        "Where is my order? It has been five days.",
        "I want a full refund for the broken item I received.",
        "My card was charged twice for the same purchase.",
        "Please cancel my order immediately.",
        "I cannot log into my account.",
        "",
        "asdfgh jkl qwerty",
    ]
    for msg in samples:
        result = predict(msg)
        print(json.dumps(result, indent=2))
        print("-" * 60)
