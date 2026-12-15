import unittest
from pathlib import Path

from preprocess import load_reviews, rating_to_sentiment


class PreprocessTests(unittest.TestCase):
    def test_rating_mapping(self):
        self.assertEqual([rating_to_sentiment(i) for i in range(1, 6)], [0, 0, 1, 2, 2])

    def test_invalid_rating(self):
        with self.assertRaises(ValueError):
            rating_to_sentiment(0)

    def test_sample(self):
        rows = load_reviews(Path(__file__).parent / 'data/samples/reviews.csv')
        self.assertEqual(len(rows), 24)
        self.assertEqual({row[2] for row in rows}, {0, 1, 2})
        self.assertEqual(rows, sorted(rows, key=lambda row: row[0]))


if __name__ == '__main__':
    unittest.main()
