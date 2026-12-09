import unittest

import torch

from sentiment_utils import mask_padding_labels, parse_sentiment_label


class PaddingLabelTests(unittest.TestCase):
    def test_padding_positions_are_ignored_and_real_tokens_remain(self):
        input_ids = torch.tensor([11, 12, 0, 0])
        attention_mask = torch.tensor([1, 1, 0, 0])

        labels = mask_padding_labels(input_ids, attention_mask)

        self.assertEqual(labels.tolist(), [11, 12, -100, -100])
        answer_labels = mask_padding_labels(input_ids, attention_mask, prompt_length=1)
        self.assertEqual(answer_labels.tolist(), [-100, 12, -100, -100])
        self.assertEqual(input_ids.tolist(), [11, 12, 0, 0])


class SentimentOutputTests(unittest.TestCase):
    def test_parses_one_label_case_insensitively(self):
        self.assertEqual(parse_sentiment_label("positive."), "Positive")
        self.assertEqual(parse_sentiment_label("The sentiment is NEGATIVE"), "Negative")

    def test_rejects_invalid_prompt_lengths(self):
        for prompt_length in (-1, True, 1.5):
            with self.subTest(prompt_length=prompt_length), self.assertRaises(ValueError):
                mask_padding_labels(torch.tensor([1, 2]), torch.tensor([1, 1]), prompt_length)

    def test_rejects_missing_or_conflicting_labels(self):
        for output in ("uncertain", "Positive or Negative"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                parse_sentiment_label(output)


if __name__ == "__main__":
    unittest.main()
