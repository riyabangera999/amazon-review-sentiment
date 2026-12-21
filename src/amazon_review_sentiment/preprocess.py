from pathlib import Path

import pandas as pd

from amazon_review_sentiment.config import load_config


def rating_to_sentiment(rating):
    return {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}[rating]


def combine_text(headline, body):
    return (
        (headline.fillna("") + " " + body.fillna(""))
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def clean_reviews(df):
    df = df.copy()
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")

    df = df.dropna(subset=["review_id", "review_date"])
    df = df[df["star_rating"].between(1, 5)]
    df = df.drop_duplicates(subset=["review_id"])

    df["text"] = combine_text(df["review_headline"], df["review_body"])
    df = df[df["text"].str.len() > 0].copy()

    df["sentiment"] = df["star_rating"].map(rating_to_sentiment)

    return df.sort_values(["review_date", "review_id"]).reset_index(drop=True)


def temporal_split(df, train_fraction=0.8, validation_end_fraction=0.9):
    train_cutoff = df["review_date"].iloc[int(len(df) * train_fraction)]
    val_cutoff = df["review_date"].iloc[int(len(df) * validation_end_fraction)]

    train = df[df["review_date"] < train_cutoff]
    validation = df[
        (df["review_date"] >= train_cutoff) & (df["review_date"] < val_cutoff)
    ]
    test = df[df["review_date"] >= val_cutoff]

    return train, validation, test


def main():
    df = pd.read_parquet("data/samples")
    print("Original rows:", len(df))

    df = clean_reviews(df)
    print("Cleaned rows:", len(df))

    config = load_config()["data"]
    train, validation, test = temporal_split(
        df, config["train_fraction"], config["validation_end_fraction"]
    )

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    summary = []

    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        split.to_parquet(
            f"data/processed/{name}.parquet",
            index=False,
        )

        summary.append(
            {
                "split": name,
                "rows": len(split),
                "start_date": split["review_date"].min(),
                "end_date": split["review_date"].max(),
                "negative": int((split["sentiment"] == 0).sum()),
                "neutral": int((split["sentiment"] == 1).sum()),
                "positive": int((split["sentiment"] == 2).sum()),
            }
        )

    summary = pd.DataFrame(summary)
    summary.to_csv("reports/split_summary.csv", index=False)
    print("\nDataset splits:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
