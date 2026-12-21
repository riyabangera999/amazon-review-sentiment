import time
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from amazon_review_sentiment.config import load_config, tfidf_options


def main():
    config = load_config()
    seed = config["project"]["random_seed"]
    train = pd.read_parquet(
        "data/processed/train.parquet", columns=["text", "sentiment"]
    )
    val = pd.read_parquet(
        "data/processed/validation.parquet", columns=["text", "sentiment"]
    )

    y_train = train["sentiment"]
    y_val = val["sentiment"]

    print("Creating TF-IDF features...")
    start = time.perf_counter()

    tfidf = TfidfVectorizer(**tfidf_options(config))

    X_train = tfidf.fit_transform(train["text"])
    X_val = tfidf.transform(val["text"])

    print("Training feature shape:", X_train.shape)
    print("TF-IDF seconds:", round(time.perf_counter() - start, 2))

    models = {
        "dummy": DummyClassifier(**config["dummy"]),
        "naive_bayes": MultinomialNB(**config["naive_bayes"]),
        "logistic_regression": LogisticRegression(
            **config["logistic_regression"], random_state=seed
        ),
        "lightgbm": LGBMClassifier(**config["lightgbm"], random_state=seed),
    }

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(config["project"]["experiment_name"])

    results = []

    for name, model in models.items():
        print("\nTraining:", name, flush=True)
        start = time.perf_counter()

        steps = [("tfidf", tfidf)]

        with mlflow.start_run(run_name=name):
            if name == "lightgbm":
                svd = TruncatedSVD(**config["svd"], random_state=seed)
                X_tr = svd.fit_transform(X_train)
                X_v = svd.transform(X_val)
                steps.append(("svd", svd))
            else:
                X_tr, X_v = X_train, X_val

            if name == "naive_bayes":
                weights = compute_sample_weight("balanced", y_train)
                model.fit(X_tr, y_train, sample_weight=weights)
            else:
                model.fit(X_tr, y_train)

            train_seconds = time.perf_counter() - start
            predictions = model.predict(X_v)

            accuracy = accuracy_score(y_val, predictions)
            macro_f1 = f1_score(y_val, predictions, average="macro")

            steps.append(("classifier", model))
            pipeline = Pipeline(steps)

            joblib.dump(pipeline, f"models/{name}.joblib")

            mlflow.log_params(
                {
                    "model": name,
                    "max_features": config["tfidf"]["max_features"],
                    "random_seed": seed,
                    "training_rows": len(train),
                }
            )

            mlflow.log_metrics(
                {
                    "validation_accuracy": accuracy,
                    "validation_macro_f1": macro_f1,
                    "training_seconds": train_seconds,
                }
            )

            results.append(
                {
                    "model": name,
                    "validation_accuracy": accuracy,
                    "validation_macro_f1": macro_f1,
                    "training_seconds": train_seconds,
                }
            )

            print("Accuracy:", round(accuracy, 4))
            print("Macro-F1:", round(macro_f1, 4))
            print("Training seconds:", round(train_seconds, 2))

    results = pd.DataFrame(results).sort_values("validation_macro_f1", ascending=False)
    results.to_csv("reports/model_validation.csv", index=False)

    print("\nMODEL COMPARISON")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
