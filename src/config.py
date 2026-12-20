"""
config.py
---------
Central configuration for NexTalk – Customer Support Intelligence.

All category definitions, department mappings, file paths, and
model hyper-parameters live here so that every other module can
import from one authoritative source.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root (this file lives at <root>/src/config.py)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Directory paths
# ---------------------------------------------------------------------------
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR  = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

DATASET_PATH       = DATASET_DIR / "customer_support.csv"
CLASSIFIER_PATH    = MODELS_DIR  / "classifier.pkl"
VECTORIZER_PATH    = MODELS_DIR  / "tfidf_vectorizer.pkl"

REPORT_CLASSIFICATION = REPORTS_DIR / "classification_report.txt"
REPORT_CONFUSION_IMG  = REPORTS_DIR / "confusion_matrix.png"
REPORT_METRICS_JSON   = REPORTS_DIR / "model_metrics.json"
REPORT_TRAINING_TXT   = REPORTS_DIR / "training_summary.txt"

# ---------------------------------------------------------------------------
# Supported categories
# ---------------------------------------------------------------------------
CATEGORIES = [
    "ORDER_STATUS",
    "DELIVERY_ISSUE",
    "REFUND_REQUEST",
    "PAYMENT_ISSUE",
    "ORDER_CANCELLATION",
    "PRODUCT_ISSUE",
    "ACCOUNT_ISSUE",
    "GENERAL_INQUIRY",
]

# Human-readable display names
CATEGORY_DISPLAY = {
    "ORDER_STATUS":        "Order Status Inquiry",
    "DELIVERY_ISSUE":      "Delivery Issue",
    "REFUND_REQUEST":      "Refund Request",
    "PAYMENT_ISSUE":       "Payment Issue",
    "ORDER_CANCELLATION":  "Order Cancellation",
    "PRODUCT_ISSUE":       "Product Issue",
    "ACCOUNT_ISSUE":       "Account Issue",
    "GENERAL_INQUIRY":     "General Inquiry",
}

# Support department routing
DEPARTMENT_MAP = {
    "ORDER_STATUS":        "Order Management",
    "DELIVERY_ISSUE":      "Delivery Support",
    "REFUND_REQUEST":      "Refund Department",
    "PAYMENT_ISSUE":       "Payment Support",
    "ORDER_CANCELLATION":  "Order Management",
    "PRODUCT_ISSUE":       "Product Support",
    "ACCOUNT_ISSUE":       "Account Support",
    "GENERAL_INQUIRY":     "General Customer Support",
}

# ---------------------------------------------------------------------------
# Model & vectorizer settings
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES = 15_000
TFIDF_NGRAM_RANGE  = (1, 2)   # unigrams + bigrams
TFIDF_MIN_DF       = 2        # ignore terms that appear in fewer than 2 docs
TFIDF_SUBLINEAR_TF = True     # apply log normalization to term frequencies

LR_MAX_ITER     = 2000
LR_CLASS_WEIGHT = "balanced"  # handles any minor class imbalance
LR_RANDOM_STATE = 42
LR_SOLVER       = "lbfgs"
LR_C            = 5.0         # inverse regularisation strength

# ---------------------------------------------------------------------------
# Data split
# ---------------------------------------------------------------------------
TEST_SIZE    = 0.20
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Confidence-based routing
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.65   # predictions below this go for manual review

# Minimum number of recognised (non-stop-word) tokens required before
# the model is even consulted.
MIN_MEANINGFUL_TOKENS = 2
