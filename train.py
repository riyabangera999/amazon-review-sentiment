"""Compare a dummy baseline and a TF-IDF logistic regression classifier."""
import argparse
from datetime import date
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from preprocess import load_reviews

LABELS = [0, 1, 2]
NAMES = ['negative', 'neutral', 'positive']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).parent / 'data/samples/reviews.csv')
    parser.add_argument('--cutoff', type=date.fromisoformat, default=date(2026, 2, 1))
    args = parser.parse_args()
    reviews = load_reviews(args.data)
    train = [(text, label) for day, text, label in reviews if day < args.cutoff]
    test = [(text, label) for day, text, label in reviews if day >= args.cutoff]
    if not train or not test or len({label for _, label in train}) < 2:
        parser.error('Choose a cutoff with at least two training classes and a nonempty test set.')
    x_train, y_train = zip(*train)
    x_test, y_test = zip(*test)
    models = {
        'Dummy': DummyClassifier(strategy='most_frequent'),
        'TF-IDF + logistic regression': make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)),
            LogisticRegression(max_iter=1000, random_state=42)),
    }
    print(f'Training reviews: {len(train)} | Test reviews: {len(test)}')
    for name, model in models.items():
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        print(f'\n{name}: macro-F1 = {f1_score(y_test, prediction, labels=LABELS, average="macro", zero_division=0):.3f}')
        print(classification_report(y_test, prediction, labels=LABELS, target_names=NAMES, zero_division=0))
        print('Confusion matrix (actual rows, predicted columns):')
        print(confusion_matrix(y_test, prediction, labels=LABELS))


if __name__ == '__main__':
    main()
