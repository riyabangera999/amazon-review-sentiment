"""Prepare review text and derive sentiment labels from star ratings."""
import csv
from datetime import date


def rating_to_sentiment(rating: int) -> int:
    if rating in (1, 2):
        return 0
    if rating == 3:
        return 1
    if rating in (4, 5):
        return 2
    raise ValueError('Star rating must be between 1 and 5.')


def load_reviews(path):
    with open(path, encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    reviews = []
    for row in rows:
        text = ' '.join((row['review_headline'] or '', row['review_body'] or '')).strip()
        if text:
            reviews.append((date.fromisoformat(row['review_date']), text,
                            rating_to_sentiment(int(row['star_rating']))))
    return sorted(reviews, key=lambda review: review[0])
