"""Generate sentiment predictions with a previously saved PEFT/LoRA adapter."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from sentiment_utils import (
    ensure_padding_token,
    parse_strict_sentiment_label,
    read_test_frame,
)


def make_prompt(sentence):
    return (
        "Analyze the sentiment of the following sentence in an Indian language. "
        "Respond with exactly one word: Positive or Negative\n\n"
        "Sentence:\n"
        f"{sentence}\n\n"
        "Sentiment:\n"
    )


def predict_frame(test_df, tokenizer, model):
    """Return an ID/label dataframe using an already loaded model and tokenizer."""
    model.eval()
    predictions = []
    for _, row in test_df.iterrows():
        inputs = tokenizer(make_prompt(row["sentence"]), return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_length = inputs["input_ids"].shape[-1]
        continuation = tokenizer.decode(
            outputs[0, prompt_length:], skip_special_tokens=True
        )
        predictions.append(
            {"ID": row["ID"], "label": parse_strict_sentiment_label(continuation)}
        )
    return pd.DataFrame(predictions, columns=["ID", "label"])


def load_adapter_model(base_model, adapter_dir):
    """Load the 8-bit base model and attach a saved PEFT adapter."""
    if not Path(adapter_dir).is_dir():
        raise FileNotFoundError(f"adapter directory does not exist: {adapter_dir}")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    ensure_padding_token(tokenizer)
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return tokenizer, model


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict sentiment with a saved Hugging Face PEFT/LoRA adapter."
    )
    parser.add_argument("--test-csv", required=True, help="Unlabeled CSV with ID and sentence columns")
    parser.add_argument("--base-model", required=True, help="Base Hugging Face model ID or local path")
    parser.add_argument("--adapter-dir", required=True, help="Directory containing the saved PEFT adapter")
    parser.add_argument("--output-csv", default="output.csv", help="Prediction CSV (default: output.csv)")
    args = parser.parse_args(argv)

    test_df = read_test_frame(args.test_csv)
    tokenizer, model = load_adapter_model(args.base_model, args.adapter_dir)
    predictions = predict_frame(test_df, tokenizer, model)
    predictions.to_csv(args.output_csv, index=False)
    print(args.output_csv)


if __name__ == "__main__":
    main()
