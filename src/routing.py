"""
routing.py
----------
Stage 4b – Confidence-based ticket routing.

Wraps predict.predict() and applies the business logic that decides
whether to automatically assign a ticket to a support department or
flag it for manual human review.

Public API
----------
route(message) -> dict
    Full routing result including prediction data and routing decision.
"""

import logging

from src.config import (
    CONFIDENCE_THRESHOLD,
    DEPARTMENT_MAP,
    CATEGORY_DISPLAY,
)
from src.predict import predict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Routing statuses
# ---------------------------------------------------------------------------
STATUS_AUTO   = "Auto-Routed"
STATUS_MANUAL = "Manual Review"
STATUS_INVALID = "Invalid Input"

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def route(message: str) -> dict:
    """
    Predict the category of *message* and decide how to route the ticket.

    Routing rules
    -------------
    1. Invalid / empty input           → STATUS_INVALID  (no ML call)
    2. Confidence >= CONFIDENCE_THRESHOLD → STATUS_AUTO  (assigned to dept.)
    3. Confidence <  CONFIDENCE_THRESHOLD → STATUS_MANUAL (human review)

    Parameters
    ----------
    message : str
        Raw customer-support message.

    Returns
    -------
    dict with all prediction fields plus:
        department       : str  – target support department (or "")
        routing_status   : str  – "Auto-Routed", "Manual Review", "Invalid Input"
        routing_reason   : str  – human-readable explanation of the routing decision
        confidence_level : str  – "High", "Medium", "Low", or "N/A"
        threshold_used   : float
    """
    prediction = predict(message)

    # ------------------------------------------------------------------
    # Case 1: invalid input
    # ------------------------------------------------------------------
    if not prediction["is_valid_input"]:
        return {
            **prediction,
            "department"      : "",
            "routing_status"  : STATUS_INVALID,
            "routing_reason"  : (
                "The message could not be processed: "
                + prediction["validation_reason"]
            ),
            "confidence_level": "N/A",
            "threshold_used"  : CONFIDENCE_THRESHOLD,
        }

    confidence = prediction["confidence"]
    category   = prediction["predicted_category"]
    department = DEPARTMENT_MAP.get(category, "General Customer Support")

    # ------------------------------------------------------------------
    # Case 2: high confidence → automatic routing
    # ------------------------------------------------------------------
    if confidence >= CONFIDENCE_THRESHOLD:
        level  = _confidence_level(confidence)
        reason = (
            f"Prediction confidence ({confidence * 100:.1f}%) meets the "
            f"required threshold of {CONFIDENCE_THRESHOLD * 100:.0f}%. "
            f"Ticket automatically assigned to {department}."
        )
        routing_status = STATUS_AUTO

    # ------------------------------------------------------------------
    # Case 3: low confidence → manual review
    # ------------------------------------------------------------------
    else:
        level  = _confidence_level(confidence)
        reason = (
            f"Prediction confidence ({confidence * 100:.1f}%) is below the "
            f"required threshold of {CONFIDENCE_THRESHOLD * 100:.0f}%. "
            "Ticket flagged for manual review by a human support agent."
        )
        routing_status = STATUS_MANUAL
        department     = "Manual Review / Human Support"

    logger.info(
        "[%s] category=%s  conf=%.3f  dept=%s",
        routing_status, category, confidence, department,
    )

    return {
        **prediction,
        "department"      : department,
        "routing_status"  : routing_status,
        "routing_reason"  : reason,
        "confidence_level": level,
        "threshold_used"  : CONFIDENCE_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _confidence_level(confidence: float) -> str:
    """
    Map a probability score to a qualitative label.

    Thresholds
    ----------
    >= 0.80  → "High"
    >= 0.65  → "Medium"
    < 0.65   → "Low"
    """
    if confidence >= 0.80:
        return "High"
    if confidence >= 0.65:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    test_messages = [
        "My order hasn't arrived and it's been a week.",
        "Please refund me for the damaged item.",
        "I was charged twice for the same order.",
        "Can you cancel my order?",
        "I can't log into my account.",
        "What is your return policy?",
        "The product I received is broken.",
        "My delivery was left in the wrong place.",
        # Edge cases
        "",
        "xyzzy quux",
        "a",
    ]

    for msg in test_messages:
        result = route(msg)
        print(f"MSG     : {msg!r}")
        print(f"STATUS  : {result['routing_status']}")
        print(f"CATEGORY: {result.get('predicted_category','')}")
        print(f"CONF    : {result.get('confidence_pct',0):.1f}%")
        print(f"DEPT    : {result.get('department','')}")
        print(f"REASON  : {result['routing_reason']}")
        print("-" * 70)
