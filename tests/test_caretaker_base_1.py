import unittest
from docintel.ingestion.chunking.base import estimate_token_count

class TestEstimateTokenCount(unittest.TestCase):
    def test_two_words(self):
        # Two words should give roughly 2 * 0.75 = 1.5 → rounded to 2 tokens
        self.assertEqual(estimate_token_count("hello world"), 2)

    def test_one_word(self):
        # One word should give at least 1 token
        self.assertEqual(estimate_token_count("hello"), 1)

    def test_empty(self):
        self.assertEqual(estimate_token_count(""), 0)

if __name__ == "__main__":
    unittest.main()