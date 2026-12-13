"""Small utilities shared by sentiment training and input-independent checks."""

import csv
import re
from collections import Counter
from math import ceil


VALIDATION_FRACTION = 0.2


def _reject_duplicate_csv_headers(path, name):
    """Check raw CSV header names before pandas renames duplicate columns."""
    with open(path, encoding="utf-8-sig", newline="") as csv_file:
        headers = next(csv.reader(csv_file), [])
    duplicates = sorted(header for header, count in Counter(headers).items() if count > 1)
    if duplicates:
        formatted = ", ".join(duplicates)
        raise ValueError(f"{name} CSV contains duplicate columns: {formatted}")


def read_input_frames(train_path, test_path):
    """Read CSV identifiers as text so pandas cannot strip significant zeros."""
    import pandas as pd

    _reject_duplicate_csv_headers(train_path, "training")
    _reject_duplicate_csv_headers(test_path, "test")
    train = pd.read_csv(train_path, dtype={"ID": "string", "sentence": "string"})
    test = pd.read_csv(test_path, dtype={"ID": "string", "sentence": "string"})
    return validate_input_frames(train, test)


def read_test_frame(test_path):
    """Read and validate an unlabeled prediction CSV without training constraints."""
    import pandas as pd

    _reject_duplicate_csv_headers(test_path, "test")
    test = pd.read_csv(test_path, dtype={"ID": "string", "sentence": "string"})
    return validate_test_frame(test)


def _reject_duplicate_columns(frame, name):
    duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
    if duplicates:
        formatted = ", ".join(str(column) for column in duplicates)
        raise ValueError(f"{name} CSV contains duplicate columns: {formatted}")


def validate_test_frame(test_df):
    """Validate only the ID and sentence fields needed for inference."""
    _reject_duplicate_columns(test_df, "test")
    required = {"ID", "sentence"}
    missing = sorted(required.difference(test_df.columns))
    if missing:
        raise ValueError(f"test CSV missing columns: {', '.join(missing)}")
    if test_df.empty:
        raise ValueError("test CSV must contain at least one row")

    test = test_df.copy()
    for column in ("ID", "sentence"):
        values = test[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"test CSV column {column} must contain non-empty values")
    if test["ID"].astype("string").str.strip().duplicated().any():
        raise ValueError("test CSV ID values must be unique")
    return test


def ensure_padding_token(tokenizer):
    """Keep a tokenizer's configured pad token, or use EOS as the padding fallback."""
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("tokenizer must define a padding token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer.pad_token


def tokenize_training_example(tokenizer, prompt, answer, max_length):
    """Truncate prompts to leave room for the complete answer, then pad the sequence."""
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 2:
        raise ValueError("max_length must be an integer of at least 2")

    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None:
        answer_ids = list(answer_ids) + [eos_token_id]
    if not answer_ids or len(answer_ids) >= max_length:
        raise ValueError("answer must tokenize to fewer tokens than max_length")

    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    prefix_ids = [bos_token_id] if bos_token_id is not None else []
    prompt_budget = max_length - len(prefix_ids) - len(answer_ids)
    if prompt_budget < 1:
        raise ValueError("max_length must leave at least one token for the prompt")
    prompt_encoding = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=prompt_budget,
        padding=False,
    )
    prompt_ids = prompt_encoding["input_ids"]
    prompt_mask = prompt_encoding.get("attention_mask")
    if prompt_mask is not None:
        prompt_ids = [token for token, attended in zip(prompt_ids, prompt_mask) if attended]

    input_ids = prefix_ids + list(prompt_ids) + list(answer_ids)
    prompt_length = len(prefix_ids) + len(prompt_ids)
    padding_count = max_length - len(input_ids)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer must have a pad_token_id before preparing training examples")
    if getattr(tokenizer, "padding_side", "right") == "left":
        input_ids = [pad_token_id] * padding_count + input_ids
        attention_mask = [0] * padding_count + [1] * (max_length - padding_count)
    else:
        input_ids = input_ids + [pad_token_id] * padding_count
        attention_mask = [1] * (max_length - padding_count) + [0] * padding_count

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "prompt_length": prompt_length,
    }


def validate_input_frames(train_df, test_df):
    """Validate CSV schema and values before model loading or training."""
    _reject_duplicate_columns(train_df, "training")
    _reject_duplicate_columns(test_df, "test")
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


def parse_strict_sentiment_label(text):
    """Accept a single label response, optionally followed by sentence punctuation."""
    match = re.fullmatch(r"\s*(positive|negative)[.!]?\s*", text, re.IGNORECASE)
    if match is None:
        raise ValueError("Expected model output to contain only Positive or Negative")
    return match.group(1).capitalize()
