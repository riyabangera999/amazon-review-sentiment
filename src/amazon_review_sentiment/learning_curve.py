import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from amazon_review_sentiment.config import load_config, tfidf_options


def main():
    config = load_config()
    seed = config["project"]["random_seed"]
    train = pd.read_parquet("data/processed/train.parquet")
    val = pd.read_parquet("data/processed/validation.parquet")

    results = []

    for fraction in config["learning_curve"]["fractions"]:
        print(f"Training fraction: {fraction:.0%}", flush=True)

        if fraction == 1.0:
            subset = train
            model = joblib.load("models/logistic_regression.joblib")
        else:
            subset, _ = train_test_split(
                train,
                train_size=fraction,
                stratify=train["sentiment"],
                random_state=seed,
            )

            model = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**tfidf_options(config))),
                    (
                        "classifier",
                        LogisticRegression(
                            **config["logistic_regression"], random_state=seed
                        ),
                    ),
                ]
            )

            model.fit(subset["text"], subset["sentiment"])

        train_f1 = f1_score(
            subset["sentiment"], model.predict(subset["text"]), average="macro"
        )

        val_f1 = f1_score(val["sentiment"], model.predict(val["text"]), average="macro")

        results.append(
            {
                "training_rows": len(subset),
                "train_macro_f1": train_f1,
                "validation_macro_f1": val_f1,
            }
        )

    results = pd.DataFrame(results)
    results.to_csv("reports/learning_curve.csv", index=False)

    print("\nLEARNING CURVE RESULTS")
    print(results.to_string(index=False))

    results.plot(
        x="training_rows",
        y=["train_macro_f1", "validation_macro_f1"],
        marker="o",
        figsize=(8, 5),
    )

    plt.xlabel("Training sample size")
    plt.ylabel("Macro-F1")
    plt.title("Logistic Regression Learning Curve")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("reports/figures/learning_curve.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
