import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from amazon_review_sentiment.preprocess import clean_reviews


def test_end_to_end_pipeline(tmp_path):
    df = pd.DataFrame(
        {
            "review_id": ["a", "b", "c", "d", "e", "f"],
            "review_date": pd.date_range("2015-01-01", periods=6),
            "star_rating": [1, 2, 3, 3, 4, 5],
            "review_headline": [
                "Terrible",
                "Bad",
                "Average",
                "Okay",
                "Great",
                "Excellent",
            ],
            "review_body": [
                "Poor quality",
                "Not good",
                "Acceptable",
                "Ordinary product",
                "Very good",
                "Love it",
            ],
        }
    )

    clean = clean_reviews(df)

    data_path = tmp_path / "reviews.parquet"
    clean.to_parquet(data_path, index=False)
    clean = pd.read_parquet(data_path)

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=500)),
        ]
    )

    model.fit(clean["text"], clean["sentiment"])

    predictions = model.predict(clean["text"])
    assert len(predictions) == 6

    probabilities = model.predict_proba(clean["text"])
    assert np.allclose(probabilities.sum(axis=1), 1)

    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    loaded = joblib.load(model_path)
    assert np.array_equal(predictions, loaded.predict(clean["text"]))
