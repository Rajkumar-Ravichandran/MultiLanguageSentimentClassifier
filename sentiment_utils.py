"""Small utilities shared by sentiment training and input-independent checks."""


def mask_padding_labels(input_ids, attention_mask):
    """Ignore padded tokens in the causal language-model loss."""
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return labels
