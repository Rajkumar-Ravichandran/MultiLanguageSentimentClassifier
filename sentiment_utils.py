"""Small utilities shared by sentiment training and input-independent checks."""

import re


def mask_padding_labels(input_ids, attention_mask, prompt_length=0):
    """Train on answer tokens only, ignoring prompt and padding positions."""
    if isinstance(prompt_length, bool) or not isinstance(prompt_length, int) or prompt_length < 0:
        raise ValueError("prompt_length must be a non-negative integer")
    labels = input_ids.clone()
    labels[:prompt_length] = -100
    labels[attention_mask == 0] = -100
    return labels


def parse_sentiment_label(text):
    """Return the single explicit sentiment label in a generated continuation."""
    labels = {match.lower() for match in re.findall(r"\b(positive|negative)\b", text, re.IGNORECASE)}
    if len(labels) != 1:
        raise ValueError("Expected exactly one Positive or Negative label in model output")
    return labels.pop().capitalize()
