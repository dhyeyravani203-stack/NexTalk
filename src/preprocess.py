"""
preprocess.py
-------------
Stage 1 of the NexTalk pipeline: data loading, cleaning, and
train/test splitting.

Usage (standalone):
    python -m src.preprocess

Imported by:
    src.train  – to obtain clean (X_train, X_test, y_train, y_test)
"""

import re
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_PATH,
    CATEGORIES,
    TEST_SIZE,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_prepare(
    dataset_path: Path = DATASET_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Load, clean and split the dataset.

    Returns
    -------
    X_train, X_test, y_train, y_test : lists of str
        Preprocessed message strings and their labels.
    """
    df = _load(dataset_path)
    df = _validate_columns(df)
    df = _clean(df)
    _print_stats(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].tolist(),
        df["category"].tolist(),
        test_size=test_size,
        random_state=random_state,
        stratify=df["category"],
    )

    logger.info(
        "Split: %d train / %d test  (stratified, random_state=%d)",
        len(X_train),
        len(X_test),
        random_state,
    )
    return X_train, X_test, y_train, y_test


def preprocess_text(text: str) -> str:
    """
    Apply the same text normalisation used during training to a
    single customer message.

    Steps
    -----
    1. Lowercase.
    2. Remove URLs.
    3. Keep letters, digits, and spaces; collapse extra whitespace.
       Negation words (not, never, no) and apostrophes are preserved
       so the model can distinguish positive/negative statements.

    Parameters
    ----------
    text : str
        Raw customer message.

    Returns
    -------
    str
        Normalised string ready for TF-IDF vectorisation.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove characters that are not letters, digits, apostrophes, or spaces.
    # Keeping apostrophes preserves "can't", "won't", "I've", etc.
    text = re.sub(r"[^a-z0-9' ]", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _load(path: Path) -> pd.DataFrame:
    """Read the CSV dataset and perform basic structural checks."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run `python -m src.generate_dataset` first."
        )
    df = pd.read_csv(path)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def _validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure required columns are present."""
    required = {"text", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning steps:
      - Drop rows with missing text or category.
      - Remove exact duplicate messages.
      - Normalise text via preprocess_text().
      - Drop rows whose category is not in the supported set.
      - Drop rows whose cleaned text is empty.
    """
    original_len = len(df)

    # 1. Drop missing values
    df = df.dropna(subset=["text", "category"])
    after_na = len(df)
    if original_len - after_na:
        logger.info("Dropped %d rows with missing values.", original_len - after_na)

    # 2. Remove exact duplicates on the original text column
    df = df.drop_duplicates(subset=["text"])
    after_dedup = len(df)
    if after_na - after_dedup:
        logger.info("Dropped %d exact duplicate rows.", after_na - after_dedup)

    # 3. Strip whitespace and normalise category to uppercase
    df["category"] = df["category"].str.strip().str.upper()

    # 4. Keep only valid categories
    valid_mask = df["category"].isin(CATEGORIES)
    invalid_count = (~valid_mask).sum()
    if invalid_count:
        logger.warning("Dropping %d rows with unknown categories.", invalid_count)
    df = df[valid_mask].copy()

    # 5. Apply text normalisation
    df["text"] = df["text"].apply(preprocess_text)

    # 6. Drop rows whose cleaned text is empty or too short
    df = df[df["text"].str.len() >= 3]

    logger.info("Clean dataset: %d rows remaining.", len(df))
    return df.reset_index(drop=True)


def _print_stats(df: pd.DataFrame) -> None:
    """Log and print a dataset summary."""
    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    print(f"Total records   : {len(df)}")
    print(f"Categories      : {df['category'].nunique()}")
    print("\nClass distribution:")
    dist = df["category"].value_counts().sort_index()
    for cat, count in dist.items():
        pct = 100.0 * count / len(df)
        print(f"  {cat:<25} {count:>4} ({pct:5.1f}%)")
    print("=" * 50 + "\n")


# ---------------------------------------------------------------------------
# Standalone entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    X_train, X_test, y_train, y_test = load_and_prepare()
    print(f"Training set  : {len(X_train)} examples")
    print(f"Testing  set  : {len(X_test)} examples")
    print("Preprocessing OK.")
