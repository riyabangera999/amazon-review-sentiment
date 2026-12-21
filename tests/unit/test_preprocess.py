import pandas as pd
import pytest

from amazon_review_sentiment.preprocess import (
    clean_reviews,
    combine_text,
    rating_to_sentiment,
    temporal_split,
)


@pytest.mark.parametrize("rating,expected", [(1, 0), (2, 0), (3, 1), (4, 2), (5, 2)])
def test_rating_conversion(rating, expected):
    assert rating_to_sentiment(rating) == expected


def test_invalid_rating():
    with pytest.raises(KeyError):
        rating_to_sentiment(6)


def test_missing_text():
    result = combine_text(pd.Series([None]), pd.Series(["Good product"]))
    assert result.iloc[0] == "Good product"


def test_preserve_negation():
    result = combine_text(
        pd.Series(["Not good"]), pd.Series(["   Very disappointed  "])
    )
    assert result.iloc[0] == "Not good Very disappointed"


def test_clean_reviews():
    df = pd.DataFrame(
        {
            "review_id": ["a", "a", "b", "c"],
            "review_date": ["2015-01-01"] * 4,
            "star_rating": [5, 5, 6, 1],
            "review_headline": ["Great", "Great", "Bad", ""],
            "review_body": ["Product", "Product", "Invalid", ""],
        }
    )

    result = clean_reviews(df)
    assert len(result) == 1
    assert result.iloc[0]["sentiment"] == 2


def test_temporal_split():
    df = pd.DataFrame({"review_date": pd.date_range("2015-01-01", periods=10)})

    train, val, test = temporal_split(df)

    assert len(train) == 8
    assert len(val) == 1
    assert len(test) == 1

    assert train["review_date"].max() < val["review_date"].min()
    assert val["review_date"].max() < test["review_date"].min()
