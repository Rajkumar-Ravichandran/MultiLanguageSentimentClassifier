"""Small utilities shared by sentiment training and input-independent checks."""

import re


def mask_padding_labels(input_ids, attention_mask):
    """Ignore padded tokens in the causal language-model loss."""
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return labels


def parse_sentiment_label(text):
    """Return the single explicit sentiment label in a generated continuation."""
    labels = {match.lower() for match in re.findall(r"\b(positive|negative)\b", text, re.IGNORECASE)}
    if len(labels) != 1:
        raise ValueError("Expected exactly one Positive or Negative label in model output")
    return labels.pop().capitalize()
