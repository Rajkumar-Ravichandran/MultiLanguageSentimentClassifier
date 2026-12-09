import unittest

import torch

from sentiment_utils import mask_padding_labels, parse_sentiment_label


class PaddingLabelTests(unittest.TestCase):
    def test_padding_positions_are_ignored_and_real_tokens_remain(self):
        input_ids = torch.tensor([11, 12, 0, 0])
        attention_mask = torch.tensor([1, 1, 0, 0])

        labels = mask_padding_labels(input_ids, attention_mask)

        self.assertEqual(labels.tolist(), [11, 12, -100, -100])
        self.assertEqual(input_ids.tolist(), [11, 12, 0, 0])


class SentimentOutputTests(unittest.TestCase):
    def test_parses_one_label_case_insensitively(self):
        self.assertEqual(parse_sentiment_label("positive."), "Positive")
        self.assertEqual(parse_sentiment_label("The sentiment is NEGATIVE"), "Negative")

    def test_rejects_missing_or_conflicting_labels(self):
        for output in ("uncertain", "Positive or Negative"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                parse_sentiment_label(output)


if __name__ == "__main__":
    unittest.main()
