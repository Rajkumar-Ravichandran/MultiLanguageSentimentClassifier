"""Small utilities shared by sentiment training and input-independent checks."""

import re
from math import ceil


VALIDATION_FRACTION = 0.2


def read_input_frames(train_path, test_path):
    """Read CSV identifiers as text so pandas cannot strip significant zeros."""
    import pandas as pd

    train = pd.read_csv(train_path, dtype={"ID": "string"})
    test = pd.read_csv(test_path, dtype={"ID": "string"})
    return validate_input_frames(train, test)


def ensure_padding_token(tokenizer):
    """Keep a tokenizer's configured pad token, or use EOS as the padding fallback."""
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("tokenizer must define a padding token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer.pad_token


def validate_input_frames(train_df, test_df):
    """Validate CSV schema and values before model loading or training."""
    required_train = {"ID", "sentence", "label"}
    required_test = {"ID", "sentence"}
    missing_train = sorted(required_train.difference(train_df.columns))
    missing_test = sorted(required_test.difference(test_df.columns))
    if missing_train or missing_test:
        details = []
        if missing_train:
            details.append(f"training CSV missing columns: {', '.join(missing_train)}")
        if missing_test:
            details.append(f"test CSV missing columns: {', '.join(missing_test)}")
        raise ValueError("; ".join(details))
    if train_df.empty or test_df.empty:
        raise ValueError("training and test CSVs must both contain at least one row")

    train = train_df.copy()
    test = test_df.copy()
    for name, frame in (("training", train), ("test", test)):
        for column in ("ID", "sentence"):
            values = frame[column].astype("string").str.strip()
            if values.isna().any() or values.eq("").any():
                raise ValueError(f"{name} CSV column {column} must contain non-empty values")
        if frame["ID"].astype("string").str.strip().duplicated().any():
            raise ValueError(f"{name} CSV ID values must be unique")

    train_ids = set(train["ID"].astype("string").str.strip())
    test_ids = set(test["ID"].astype("string").str.strip())
    if train_ids & test_ids:
        raise ValueError("training and test CSV ID values must be disjoint")

    labels = train["label"].astype("string").str.strip().str.casefold()
    canonical = labels.map({"positive": "Positive", "negative": "Negative"})
    if canonical.isna().any():
        raise ValueError("training CSV label values must be Positive or Negative")
    train["label"] = canonical
    if train["label"].nunique() != 2:
        raise ValueError("training CSV must contain both Positive and Negative labels")
    class_counts = train["label"].value_counts()
    if class_counts.min() < 2:
        raise ValueError("training CSV must contain at least two examples of each label")
    validation_rows = ceil(len(train) * VALIDATION_FRACTION)
    if validation_rows < 2 or len(train) - validation_rows < 2:
        raise ValueError(
            "training CSV must contain at least six rows for a stratified 20% validation split"
        )
    return train, test


def mask_padding_labels(input_ids, attention_mask, prompt_length=0):
    """Train on answer tokens only, ignoring prompt and padding positions."""
    if isinstance(prompt_length, bool) or not isinstance(prompt_length, int) or prompt_length < 0:
        raise ValueError("prompt_length must be a non-negative integer")
    attended_tokens = int(attention_mask.sum().item())
    if prompt_length >= attended_tokens:
        raise ValueError("sequence must contain at least one answer token after the prompt")
    labels = input_ids.clone()
    prompt_positions = (attention_mask != 0) & (attention_mask.cumsum(dim=0) <= prompt_length)
    labels[prompt_positions] = -100
    labels[attention_mask == 0] = -100
    return labels


def parse_sentiment_label(text):
    """Return the single explicit sentiment label in a generated continuation."""
    labels = {match.lower() for match in re.findall(r"\b(positive|negative)\b", text, re.IGNORECASE)}
    if len(labels) != 1:
        raise ValueError("Expected exactly one Positive or Negative label in model output")
    return labels.pop().capitalize()
