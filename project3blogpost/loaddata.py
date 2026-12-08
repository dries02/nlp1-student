
import os
import pickle

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all splits from Huggingface."""
    splits = {
        'train': 'labeled_final/train-00000-of-00001.parquet',
        'test': 'labeled_final/test-00000-of-00001.parquet',
        'validation': 'labeled_final/validation-00000-of-00001.parquet',
    }
    
    base = "hf://datasets/google-research-datasets/paws/"
    train_df = pd.read_parquet(base + splits["train"])
    dev_df = pd.read_parquet(base + splits["validation"])
    test_df = pd.read_parquet(base + splits["test"])

    return train_df, dev_df, test_df


def main() -> None:
    train_df, dev_df, _ = load_datasets()

    df = pd.concat([train_df, dev_df], ignore_index=True)
    pairs = list(zip(
        df["sentence1"],
        df["sentence2"],
        df["label"].astype(int),
        strict=True,
    ))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=64)

    folds = {}
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
        folds[fold] = {
            "training": [pairs[i] for i in train_idx],
            "validation": [pairs[i] for i in val_idx],
        }

    os.makedirs("data", exist_ok=True)

    with open("data/cross_validation_sets.pkl", "wb") as f:
        pickle.dump([folds], f)


if __name__ == "__main__":
    main()
