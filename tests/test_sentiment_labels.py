import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd
import torch

from sentiment_utils import (
    ensure_padding_token,
    mask_padding_labels,
    parse_sentiment_label,
    parse_strict_sentiment_label,
    read_input_frames,
    read_test_frame,
    tokenize_training_example,
    validate_test_frame,
    validate_input_frames,
)


class PaddingLabelTests(unittest.TestCase):
    def test_padding_positions_are_ignored_and_real_tokens_remain(self):
        input_ids = torch.tensor([11, 12, 0, 0])
        attention_mask = torch.tensor([1, 1, 0, 0])

        labels = mask_padding_labels(input_ids, attention_mask)

        self.assertEqual(labels.tolist(), [11, 12, -100, -100])
        answer_labels = mask_padding_labels(input_ids, attention_mask, prompt_length=1)
        self.assertEqual(answer_labels.tolist(), [-100, 12, -100, -100])
        self.assertEqual(input_ids.tolist(), [11, 12, 0, 0])

    def test_rejects_sequence_with_no_answer_tokens(self):
        input_ids = torch.tensor([11, 12, 13, 0])
        attention_mask = torch.tensor([1, 1, 1, 0])

        with self.assertRaisesRegex(ValueError, "at least one answer token"):
            mask_padding_labels(input_ids, attention_mask, prompt_length=3)

class TrainingTokenizationTests(unittest.TestCase):
    class CharacterTokenizer:
        pad_token_id = 0
        bos_token_id = 1
        eos_token_id = 2
        padding_side = "right"

        def __call__(
            self, text, add_special_tokens=True, truncation=False, max_length=None, padding=False
        ):
            token_ids = [ord(character) + 1 for character in text]
            if truncation and max_length is not None:
                token_ids = token_ids[:max_length]
            return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}

    def test_long_prompt_is_truncated_to_reserve_answer_tokens(self):
        tokenizer = self.CharacterTokenizer()
        answer = "Positive"

        encoded = tokenize_training_example(tokenizer, "x" * 40, answer, max_length=16)

        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        self.assertEqual(len(encoded["input_ids"]), 16)
        self.assertEqual(encoded["input_ids"][-len(answer_ids):], answer_ids)
        self.assertEqual(encoded["input_ids"][0], tokenizer.bos_token_id)
        self.assertEqual(encoded["prompt_length"], 16 - len(answer_ids))

    def test_left_padding_keeps_answer_unmasked_and_prompt_masked(self):
        tokenizer = self.CharacterTokenizer()
        tokenizer.padding_side = "left"
        encoded = tokenize_training_example(tokenizer, "p", "Negative", max_length=16)
        input_ids = torch.tensor(encoded["input_ids"])
        attention_mask = torch.tensor(encoded["attention_mask"])

        labels = mask_padding_labels(input_ids, attention_mask, encoded["prompt_length"])

        self.assertEqual(len(encoded["attention_mask"]), 16)
        self.assertTrue((labels[attention_mask == 0] == -100).all())
        self.assertEqual(labels[-len("Negative"):].tolist(), input_ids[-len("Negative"):].tolist())

    def test_masks_prompt_tokens_with_left_padding(self):
        input_ids = torch.tensor([0, 0, 11, 12, 13, 0])
        attention_mask = torch.tensor([0, 0, 1, 1, 1, 0])

        labels = mask_padding_labels(input_ids, attention_mask, prompt_length=2)

        self.assertEqual(labels.tolist(), [-100, -100, -100, -100, 13, -100])


class SentimentOutputTests(unittest.TestCase):
    def test_parses_one_label_case_insensitively(self):
        self.assertEqual(parse_sentiment_label("positive."), "Positive")
        self.assertEqual(parse_sentiment_label("The sentiment is NEGATIVE"), "Negative")

    def test_rejects_invalid_prompt_lengths(self):
        for prompt_length in (-1, True, 1.5):
            with self.subTest(prompt_length=prompt_length), self.assertRaises(ValueError):
                mask_padding_labels(torch.tensor([1, 2]), torch.tensor([1, 1]), prompt_length)

    def test_padding_token_preserves_existing_configuration(self):
        tokenizer = SimpleNamespace(pad_token="<pad>", eos_token="</s>")

        self.assertEqual(ensure_padding_token(tokenizer), "<pad>")
        self.assertEqual(tokenizer.pad_token, "<pad>")

    def test_padding_token_falls_back_to_eos_only_when_needed(self):
        tokenizer = SimpleNamespace(pad_token=None, eos_token="</s>")

        self.assertEqual(ensure_padding_token(tokenizer), "</s>")
        self.assertEqual(tokenizer.pad_token, "</s>")

    def test_padding_token_requires_pad_or_eos(self):
        tokenizer = SimpleNamespace(pad_token=None, eos_token=None)

        with self.assertRaisesRegex(ValueError, "padding token or an EOS token"):
            ensure_padding_token(tokenizer)

    def test_rejects_missing_or_conflicting_labels(self):
        for output in ("uncertain", "Positive or Negative"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                parse_sentiment_label(output)

    def test_strict_parser_accepts_only_one_label_response(self):
        self.assertEqual(parse_strict_sentiment_label(" Positive.\n"), "Positive")
        self.assertEqual(parse_strict_sentiment_label("negative"), "Negative")
        for output in (
            "The sentiment is Positive",
            "Positive or Negative",
            "Positive!" * 2,
            "This is not positive",
            "",
        ):
            with self.subTest(output=output), self.assertRaises(ValueError):
                parse_strict_sentiment_label(output)


class InferenceFrameTests(unittest.TestCase):
    def test_unlabeled_test_data_does_not_require_training_columns_or_size(self):
        frame = pd.DataFrame({"ID": ["001"], "sentence": ["Nice"]})

        validated = validate_test_frame(frame)

        self.assertEqual(validated["ID"].tolist(), ["001"])

    def test_inference_csv_reader_preserves_leading_zeroes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            pd.DataFrame({"ID": ["001"], "sentence": ["Nice"]}).to_csv(path, index=False)

            loaded = read_test_frame(path)

        self.assertEqual(loaded["ID"].tolist(), ["001"])

    def test_inference_csv_reader_rejects_duplicate_raw_headers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            path.write_text("ID,ID,sentence\n1,2,Nice\n", encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError, "test CSV contains duplicate columns: ID"
            ):
                read_test_frame(path)

    def test_inference_csv_reader_preserves_numeric_looking_sentence_text(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            pd.DataFrame(
                {"ID": ["1", "2"], "sentence": ["001", "1e3"]}
            ).to_csv(path, index=False)

            loaded = read_test_frame(path)

        self.assertEqual(loaded["sentence"].tolist(), ["001", "1e3"])

    def test_test_data_validation_rejects_missing_blank_and_duplicate_values(self):
        with self.assertRaisesRegex(ValueError, "missing columns: sentence"):
            validate_test_frame(pd.DataFrame({"ID": ["1"]}))
        with self.assertRaisesRegex(ValueError, "non-empty values"):
            validate_test_frame(pd.DataFrame({"ID": ["1"], "sentence": [" "]}))
        duplicate = pd.DataFrame({"ID": ["1", " 1 "], "sentence": ["a", "b"]})
        with self.assertRaisesRegex(ValueError, "ID values must be unique"):
            validate_test_frame(duplicate)

    def test_test_data_validation_rejects_duplicate_column_names(self):
        duplicate_columns = pd.DataFrame(
            [["1", "2", "Nice"]], columns=["ID", "ID", "sentence"]
        )

        with self.assertRaisesRegex(ValueError, "test CSV contains duplicate columns: ID"):
            validate_test_frame(duplicate_columns)

    def test_prediction_runner_uses_greedy_generation_and_strict_parsing(self):
        from PredictSentiment import predict_frame

        class Encoded(dict):
            def to(self, _device):
                return self

        class FakeTokenizer:
            pad_token_id = 0

            def __init__(self):
                self.prompt = None

            def __call__(self, prompt, return_tensors):
                self.prompt = prompt
                return Encoded(input_ids=torch.tensor([[10, 11]]))

            def decode(self, _tokens, skip_special_tokens):
                return "Negative."

        class FakeModel:
            device = torch.device("cpu")

            def eval(self):
                return self

            def generate(self, input_ids, **kwargs):
                self.kwargs = kwargs
                return torch.cat([input_ids, torch.tensor([[12]])], dim=1)

        tokenizer = FakeTokenizer()
        model = FakeModel()
        result = predict_frame(
            pd.DataFrame({"ID": ["001"], "sentence": ["Not good"]}), tokenizer, model
        )

        self.assertEqual(result.to_dict("records"), [{"ID": "001", "label": "Negative"}])
        self.assertFalse(model.kwargs["do_sample"])
        self.assertEqual(model.kwargs["max_new_tokens"], 5)


class InputFrameTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame(
            {
                "ID": [1, 2, 3, 4, 5, 6],
                "sentence": [
                    "Good film",
                    "Great film",
                    "Loved it",
                    "Bad film",
                    "Awful film",
                    "Hated it",
                ],
                "label": [
                    " positive ",
                    "Positive",
                    "positive",
                    "NEGATIVE",
                    "Negative",
                    "negative",
                ],
            }
        )
        self.test = pd.DataFrame({"ID": [7], "sentence": ["Another film"]})

    def test_normalizes_labels_without_mutating_inputs(self):
        train, test = validate_input_frames(self.train, self.test)

        self.assertEqual(
            train["label"].tolist(),
            ["Positive", "Positive", "Positive", "Negative", "Negative", "Negative"],
        )
        self.assertEqual(
            self.train["label"].tolist(),
            [" positive ", "Positive", "positive", "NEGATIVE", "Negative", "negative"],
        )
        self.assertEqual(test["ID"].tolist(), [7])

    def test_rejects_missing_columns_before_training(self):
        with self.assertRaisesRegex(ValueError, "missing columns: label"):
            validate_input_frames(self.train.drop(columns="label"), self.test)

    def test_training_validation_rejects_duplicate_column_names(self):
        train = pd.concat([self.train, self.train[["label"]]], axis=1)

        with self.assertRaisesRegex(ValueError, "training CSV contains duplicate columns: label"):
            validate_input_frames(train, self.test)

    def test_rejects_invalid_labels_and_missing_rows(self):
        invalid = self.train.copy()
        invalid.loc[0, "label"] = "neutral"
        with self.assertRaisesRegex(ValueError, "must be Positive or Negative"):
            validate_input_frames(invalid, self.test)

        blank = self.test.copy()
        blank.loc[0, "sentence"] = "   "
        with self.assertRaisesRegex(ValueError, "non-empty values"):
            validate_input_frames(self.train, blank)

    def test_requires_both_classes_and_unique_ids(self):
        one_class = self.train.assign(label="Positive")
        with self.assertRaisesRegex(ValueError, "both Positive and Negative"):
            validate_input_frames(one_class, self.test)

        duplicate = self.test.assign(ID=3)
        with self.assertRaisesRegex(ValueError, "ID values must be unique"):
            validate_input_frames(self.train, pd.concat([duplicate, duplicate]))

    def test_rejects_ids_shared_between_training_and_test(self):
        test = self.test.assign(ID=" 1 ")

        with self.assertRaisesRegex(ValueError, "training and test CSV ID values must be disjoint"):
            validate_input_frames(self.train, test)

    def test_rejects_ids_duplicated_after_whitespace_normalization(self):
        train = self.train.copy()
        train["ID"] = train["ID"].astype("object")
        train.loc[1, "ID"] = " 1 "

        with self.assertRaisesRegex(ValueError, "training CSV ID values must be unique"):
            validate_input_frames(train, self.test)

    def test_rejects_training_data_too_small_for_stratified_split(self):
        too_small = self.train.iloc[:5]
        with self.assertRaisesRegex(ValueError, "at least six rows"):
            validate_input_frames(too_small, self.test)

        rare_class = self.train.assign(label=["Positive"] * 5 + ["Negative"])
        with self.assertRaisesRegex(ValueError, "at least two examples of each label"):
            validate_input_frames(rare_class, self.test)

    def test_csv_reader_preserves_leading_zeroes_in_ids(self):
        train = self.train.copy()
        train["ID"] = ["001", "002", "003", "004", "005", "006"]
        test = self.test.assign(ID="007")

        with TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.csv"
            test_path = Path(directory) / "test.csv"
            train.to_csv(train_path, index=False)
            test.to_csv(test_path, index=False)

            loaded_train, loaded_test = read_input_frames(train_path, test_path)

        self.assertEqual(loaded_train["ID"].tolist(), ["001", "002", "003", "004", "005", "006"])
        self.assertEqual(loaded_test["ID"].tolist(), ["007"])

    def test_training_csv_reader_rejects_duplicate_raw_headers(self):
        with TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.csv"
            test_path = Path(directory) / "test.csv"
            train_path.write_text("ID,ID,sentence,label\n1,2,Good,Positive\n", encoding="utf-8")
            test_path.write_text("ID,sentence\n3,Okay\n", encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError, "training CSV contains duplicate columns: ID"
            ):
                read_input_frames(train_path, test_path)

    def test_training_csv_reader_preserves_numeric_looking_sentence_text(self):
        train = self.train.copy()
        train["sentence"] = ["001", "002", "003", "004", "005", "006"]
        test = self.test.assign(sentence="007")

        with TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.csv"
            test_path = Path(directory) / "test.csv"
            train.to_csv(train_path, index=False)
            test.to_csv(test_path, index=False)

            loaded_train, loaded_test = read_input_frames(train_path, test_path)

        self.assertEqual(loaded_train["sentence"].tolist(), ["001", "002", "003", "004", "005", "006"])
        self.assertEqual(loaded_test["sentence"].tolist(), ["007"])


if __name__ == "__main__":
    unittest.main()
