from pathlib import Path

import mlflow

from amazon_review_sentiment.config import load_config


def main():
    config = load_config()
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    runs = mlflow.search_runs(experiment_names=[config["project"]["experiment_name"]])
    columns = [
        "params.model",
        "status",
        "metrics.validation_accuracy",
        "metrics.validation_macro_f1",
        "metrics.training_seconds",
    ]
    results = runs[columns]
    Path("reports").mkdir(exist_ok=True)
    results.to_csv("reports/mlflow_runs.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
