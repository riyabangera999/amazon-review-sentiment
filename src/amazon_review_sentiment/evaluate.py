from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)


def main():
    test = pd.read_parquet("data/processed/test.parquet")
    validation = pd.read_csv("reports/model_validation.csv")

    best_model = validation.loc[validation["validation_macro_f1"].idxmax(), "model"]

    names = ["negative", "neutral", "positive"]
    labels = [0, 1, 2]
    results = []
    category_results = []
    class_results = []

    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    print("Selected model:", best_model)
    print("Test rows:", len(test))

    for name in validation["model"]:
        model = joblib.load(f"models/{name}.joblib")
        predictions = model.predict(test["text"])
        y = test["sentiment"]

        results.append(
            {
                "model": name,
                "test_accuracy": accuracy_score(y, predictions),
                "test_macro_f1": f1_score(
                    y, predictions, labels=labels, average="macro", zero_division=0
                ),
            }
        )

        report = classification_report(
            y,
            predictions,
            labels=labels,
            target_names=names,
            output_dict=True,
            zero_division=0,
        )

        for label in names:
            class_results.append(
                {
                    "model": name,
                    "sentiment": label,
                    **report[label],
                }
            )

        for category in test["product_category"].unique():
            mask = test["product_category"] == category

            category_results.append(
                {
                    "model": name,
                    "category": category,
                    "reviews": int(mask.sum()),
                    "accuracy": accuracy_score(y[mask], predictions[mask]),
                    "macro_f1": f1_score(
                        y[mask],
                        predictions[mask],
                        labels=labels,
                        average="macro",
                        zero_division=0,
                    ),
                }
            )

        ConfusionMatrixDisplay.from_predictions(
            y,
            predictions,
            labels=labels,
            display_labels=names,
            cmap="Blues",
            values_format="d",
        )
        plt.title(f"Test Confusion Matrix: {name}")
        plt.tight_layout()
        plt.savefig(f"reports/figures/confusion_{name}.png", dpi=200)
        plt.close()

        if name == best_model:
            print("\nBEST MODEL CLASSIFICATION REPORT")
            print(
                classification_report(
                    y, predictions, labels=labels, target_names=names, zero_division=0
                )
            )

    results = pd.DataFrame(results)
    categories = pd.DataFrame(category_results)
    classes = pd.DataFrame(class_results)

    results.to_csv("reports/model_test.csv", index=False)
    categories.to_csv("reports/category_metrics.csv", index=False)
    classes.to_csv("reports/per_class_metrics.csv", index=False)

    comparison = validation.merge(results, on="model")

    comparison.set_index("model")[["validation_macro_f1", "test_macro_f1"]].plot(
        kind="bar", figsize=(9, 5)
    )

    plt.ylabel("Macro-F1")
    plt.ylim(0, 1)
    plt.title("Validation vs. Test Performance")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig("reports/figures/model_comparison.png", dpi=200)
    plt.close()

    print("\nTEST MODEL COMPARISON")
    print(results.to_string(index=False))

    print("\nBEST MODEL BY PRODUCT CATEGORY")
    print(categories[categories["model"] == best_model].to_string(index=False))


if __name__ == "__main__":
    main()
