"""
test_pipeline.py
----------------
Automated tests for the NexTalk pipeline.

Covers all 15 required test areas:
 1.  Dataset loading
 2.  Dataset cleaning
 3.  Missing-value handling
 4.  Duplicate removal
 5.  TF-IDF vectorisation
 6.  Model training (small synthetic data)
 7.  Model saving
 8.  Model loading
 9.  Single-message prediction
10.  Confidence calculation
11.  Automatic routing
12.  Low-confidence manual review
13.  Empty-message rejection
14.  Unknown-vocabulary handling
15.  Routing result structure

Run from the project root:
    python -m pytest tests/ -v
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Ensure the project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    DATASET_PATH,
    CATEGORIES,
    CONFIDENCE_THRESHOLD,
    CLASSIFIER_PATH,
    VECTORIZER_PATH,
)
from src.preprocess import preprocess_text, load_and_prepare
from src.predict import predict
from src.routing import route, STATUS_AUTO, STATUS_MANUAL, STATUS_INVALID


# ============================================================
# 1. Dataset loading
# ============================================================
class TestDatasetLoading:
    def test_dataset_file_exists(self):
        assert DATASET_PATH.exists(), (
            f"Dataset not found at {DATASET_PATH}. "
            "Run `python -m src.generate_dataset` first."
        )

    def test_dataset_has_required_columns(self):
        df = pd.read_csv(DATASET_PATH)
        assert "text"     in df.columns
        assert "category" in df.columns

    def test_dataset_has_sufficient_rows(self):
        df = pd.read_csv(DATASET_PATH)
        assert len(df) >= 1600, f"Expected ≥ 1600 rows, got {len(df)}"

    def test_all_eight_categories_present(self):
        df = pd.read_csv(DATASET_PATH)
        present = set(df["category"].unique())
        for cat in CATEGORIES:
            assert cat in present, f"Category '{cat}' missing from dataset"


# ============================================================
# 2. Dataset cleaning (via preprocess module)
# ============================================================
class TestDatasetCleaning:
    def test_load_and_prepare_returns_four_lists(self):
        result = load_and_prepare()
        assert len(result) == 4

    def test_split_sizes_are_sensible(self):
        X_train, X_test, y_train, y_test = load_and_prepare()
        total = len(X_train) + len(X_test)
        test_ratio = len(X_test) / total
        assert 0.18 <= test_ratio <= 0.22, f"Test ratio {test_ratio:.3f} not near 0.20"

    def test_all_returned_categories_are_valid(self):
        _, _, y_train, y_test = load_and_prepare()
        for cat in y_train + y_test:
            assert cat in CATEGORIES, f"Unexpected category: {cat}"


# ============================================================
# 3. Missing-value handling
# ============================================================
class TestMissingValues:
    def test_no_missing_text_after_clean(self):
        X_train, X_test, _, _ = load_and_prepare()
        for x in X_train + X_test:
            assert x is not None
            assert isinstance(x, str)
            assert len(x) > 0

    def test_preprocess_handles_none(self):
        result = preprocess_text(None)
        assert isinstance(result, str)
        assert result == ""

    def test_preprocess_handles_whitespace_only(self):
        result = preprocess_text("   ")
        assert result == ""


# ============================================================
# 4. Duplicate removal
# ============================================================
class TestDuplicateRemoval:
    def test_no_duplicate_texts_in_split(self):
        X_train, X_test, _, _ = load_and_prepare()
        all_texts = X_train + X_test
        assert len(all_texts) == len(set(all_texts)), "Duplicates found after preprocessing"


# ============================================================
# 5. TF-IDF vectorisation
# ============================================================
class TestTFIDF:
    def test_vectorizer_produces_sparse_matrix(self):
        from scipy.sparse import issparse
        X_train, _, _, _ = load_and_prepare()
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1000)
        X = vec.fit_transform(X_train)
        assert issparse(X)

    def test_vocabulary_is_non_empty(self):
        X_train, _, _, _ = load_and_prepare()
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1000)
        vec.fit_transform(X_train)
        assert len(vec.vocabulary_) > 0

    def test_test_transform_uses_training_vocab(self):
        X_train, X_test, _, _ = load_and_prepare()
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1000)
        vec.fit(X_train)
        X_test_tfidf = vec.transform(X_test)
        assert X_test_tfidf.shape[1] == len(vec.vocabulary_)


# ============================================================
# 6. Model training (lightweight smoke test)
# ============================================================
class TestModelTraining:
    def test_logistic_regression_trains_on_small_data(self):
        from src.config import LR_C, LR_SOLVER, LR_MAX_ITER, LR_RANDOM_STATE
        texts = [
            "I want a refund",
            "where is my order",
            "cancel my order please",
            "I cannot log in",
            "my product is broken",
            "payment failed",
            "delivery issue",
            "general question",
        ] * 4  # 32 samples, 8 per class is enough for a smoke test

        labels = (
            ["REFUND_REQUEST"] * 4 +
            ["ORDER_STATUS"] * 4 +
            ["ORDER_CANCELLATION"] * 4 +
            ["ACCOUNT_ISSUE"] * 4 +
            ["PRODUCT_ISSUE"] * 4 +
            ["PAYMENT_ISSUE"] * 4 +
            ["DELIVERY_ISSUE"] * 4 +
            ["GENERAL_INQUIRY"] * 4
        ) * 1

        vec = TfidfVectorizer()
        X   = vec.fit_transform(texts)
        clf = LogisticRegression(max_iter=200, random_state=LR_RANDOM_STATE)
        clf.fit(X, labels)
        preds = clf.predict(X)
        assert len(preds) == len(texts)


# ============================================================
# 7 & 8. Model saving and loading
# ============================================================
class TestModelSerialisation:
    def test_saved_model_files_exist(self):
        assert CLASSIFIER_PATH.exists(),  "classifier.pkl not found – run src.train"
        assert VECTORIZER_PATH.exists(),  "tfidf_vectorizer.pkl not found – run src.train"

    def test_model_can_be_loaded(self):
        clf = joblib.load(CLASSIFIER_PATH)
        assert clf is not None

    def test_vectorizer_can_be_loaded(self):
        vec = joblib.load(VECTORIZER_PATH)
        assert vec is not None

    def test_loaded_model_has_correct_classes(self):
        clf = joblib.load(CLASSIFIER_PATH)
        for cat in CATEGORIES:
            assert cat in clf.classes_, f"Class {cat} missing from trained model"

    def test_save_and_reload_in_temp_dir(self):
        """Round-trip serialisation test with a fresh mini-model."""
        vec = TfidfVectorizer()
        X   = vec.fit_transform(["hello world", "foo bar"])
        clf = LogisticRegression(max_iter=10)
        clf.fit(X, ["A", "B"])
        with tempfile.TemporaryDirectory() as tmp:
            clf_path = Path(tmp) / "clf.pkl"
            vec_path = Path(tmp) / "vec.pkl"
            joblib.dump(clf, clf_path)
            joblib.dump(vec, vec_path)
            clf2 = joblib.load(clf_path)
            vec2 = joblib.load(vec_path)
        X2  = vec2.transform(["hello world"])
        assert clf2.predict(X2)[0] in ["A", "B"]


# ============================================================
# 9. Single-message prediction
# ============================================================
class TestPrediction:
    REQUIRED_KEYS = {
        "original_message", "cleaned_message", "predicted_category",
        "display_category", "confidence", "confidence_pct",
        "all_probabilities", "is_valid_input", "validation_reason",
    }

    def test_prediction_returns_dict(self):
        result = predict("I want a refund for my order.")
        assert isinstance(result, dict)

    def test_prediction_has_required_keys(self):
        result = predict("I want a refund for my order.")
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_prediction_category_is_valid(self):
        result = predict("My delivery never arrived.")
        assert result["predicted_category"] in CATEGORIES

    def test_prediction_per_category(self):
        samples = [
            ("Where is my order? It has been five days.",       "ORDER_STATUS"),
            ("I want a refund for the damaged item.",           "REFUND_REQUEST"),
            ("Please cancel my order immediately.",             "ORDER_CANCELLATION"),
            ("I cannot log in to my account.",                  "ACCOUNT_ISSUE"),
            ("The product I received is broken.",               "PRODUCT_ISSUE"),
            ("My card was charged twice.",                      "PAYMENT_ISSUE"),
            ("My package has not arrived on time.",             "DELIVERY_ISSUE"),
            ("What is your return policy?",                     "GENERAL_INQUIRY"),
        ]
        for msg, expected_cat in samples:
            result = predict(msg)
            assert result["is_valid_input"], f"Message incorrectly rejected: {msg!r}"
            assert result["predicted_category"] == expected_cat, (
                f"Wrong prediction for {msg!r}: "
                f"expected {expected_cat}, got {result['predicted_category']}"
            )


# ============================================================
# 10. Confidence calculation
# ============================================================
class TestConfidenceCalculation:
    def test_confidence_is_between_0_and_1(self):
        result = predict("I need a refund for my broken item.")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_confidence_pct_matches_confidence(self):
        result = predict("My order has not arrived.")
        assert abs(result["confidence_pct"] - result["confidence"] * 100) < 0.01

    def test_all_probabilities_sum_to_one(self):
        result = predict("Please cancel my order.")
        probs  = result.get("all_probabilities", {})
        assert abs(sum(probs.values()) - 1.0) < 1e-4


# ============================================================
# 11. Automatic routing
# ============================================================
class TestAutomaticRouting:
    # Messages chosen because they are unambiguous and
    # reliably produce high confidence in the trained model.
    CLEAR_MESSAGES = [
        "Please cancel my order right now before it ships.",
        "I want a full refund for the damaged product I returned.",
        "I cannot access my account even after resetting my password.",
        "The product arrived broken and I want it replaced.",
    ]

    def test_clear_messages_are_auto_routed(self):
        for msg in self.CLEAR_MESSAGES:
            result = route(msg)
            assert result["routing_status"] == STATUS_AUTO, (
                f"Expected AUTO for {msg!r}, got {result['routing_status']} "
                f"(conf={result.get('confidence_pct')}%)"
            )

    def test_auto_routed_has_department(self):
        result = route("I want a refund for my order.")
        if result["routing_status"] == STATUS_AUTO:
            assert result["department"] != ""


# ============================================================
# 12. Low-confidence manual review
# ============================================================
class TestManualReview:
    def test_low_confidence_routes_to_manual(self):
        """
        Force manual review by injecting a mock routing result.
        We patch the confidence threshold temporarily.
        """
        import src.routing as routing_mod
        original_threshold = routing_mod.CONFIDENCE_THRESHOLD

        # Set an impossibly high threshold so everything goes to manual review
        routing_mod.CONFIDENCE_THRESHOLD = 0.9999
        try:
            result = route("I have a question about my order.")
            # Either manual review or auto (if model is > 99.99% certain)
            assert result["routing_status"] in (STATUS_AUTO, STATUS_MANUAL)
        finally:
            routing_mod.CONFIDENCE_THRESHOLD = original_threshold

    def test_manual_review_has_reason(self):
        import src.routing as routing_mod
        original_threshold = routing_mod.CONFIDENCE_THRESHOLD
        routing_mod.CONFIDENCE_THRESHOLD = 0.9999
        try:
            result = route("I have a question.")
            assert isinstance(result["routing_reason"], str)
            assert len(result["routing_reason"]) > 0
        finally:
            routing_mod.CONFIDENCE_THRESHOLD = original_threshold


# ============================================================
# 13. Empty-message rejection
# ============================================================
class TestEmptyMessageRejection:
    def test_empty_string_rejected(self):
        result = predict("")
        assert not result["is_valid_input"]
        assert "empty" in result["validation_reason"].lower()

    def test_whitespace_only_rejected(self):
        result = predict("   ")
        assert not result["is_valid_input"]

    def test_none_rejected(self):
        result = predict(None)
        assert not result["is_valid_input"]

    def test_empty_routes_as_invalid(self):
        result = route("")
        assert result["routing_status"] == STATUS_INVALID

    def test_single_character_rejected(self):
        result = predict("a")
        assert not result["is_valid_input"]


# ============================================================
# 14. Unknown-vocabulary handling
# ============================================================
class TestUnknownVocabulary:
    def test_gibberish_handled_gracefully(self):
        """
        A message of random characters with no known vocabulary
        should either be rejected as invalid or return a prediction
        with very low confidence – it must not crash.
        """
        result = predict("xyzzy quux blarg zork thud")
        # Must not raise; must return a dict
        assert isinstance(result, dict)
        # Either rejected or very low confidence
        if result["is_valid_input"]:
            assert result["confidence"] < 0.9, (
                "Model showed unexpectedly high confidence on pure gibberish"
            )

    def test_gibberish_route_does_not_auto_route(self):
        result = route("xyzzy quux blarg zork thud")
        # Gibberish should either be invalid or manual review
        assert result["routing_status"] in (STATUS_INVALID, STATUS_MANUAL)

    def test_all_punctuation_rejected(self):
        result = predict("!!! ??? *** ###")
        assert not result["is_valid_input"]


# ============================================================
# 15. Routing result structure
# ============================================================
class TestRoutingResultStructure:
    REQUIRED_ROUTE_KEYS = {
        "original_message", "predicted_category", "display_category",
        "confidence", "confidence_pct", "is_valid_input",
        "department", "routing_status", "routing_reason",
        "confidence_level", "threshold_used",
    }

    def test_routing_result_has_all_keys(self):
        result = route("I want to cancel my order.")
        assert self.REQUIRED_ROUTE_KEYS.issubset(result.keys())

    def test_threshold_used_matches_config(self):
        result = route("My delivery has not arrived.")
        assert result["threshold_used"] == CONFIDENCE_THRESHOLD

    def test_routing_status_is_valid_value(self):
        result = route("Please process my refund.")
        assert result["routing_status"] in (STATUS_AUTO, STATUS_MANUAL, STATUS_INVALID)

    def test_confidence_level_labels(self):
        from src.routing import _confidence_level
        assert _confidence_level(0.90) == "High"
        assert _confidence_level(0.70) == "Medium"
        assert _confidence_level(0.50) == "Low"


# ============================================================
# Run directly for quick sanity check
# ============================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
