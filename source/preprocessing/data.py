from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 14
TEST_SIZE = 0.20
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_PATH = DATA_DIR / "heart.csv"
TARGET = "HeartDisease"


def load_csv(path=CSV_PATH, target=TARGET):
    df = pd.read_csv(path)
    y = df[target].to_numpy()
    X = pd.get_dummies(df.drop(columns=[target]), dtype=int)
    return X.to_numpy(dtype=float), y, list(X.columns)


def load_data(source="csv", path=CSV_PATH, target=TARGET, test_size=TEST_SIZE, seed=SEED):
    if source == "csv":
        X, y, names = load_csv(path, target)
    else:
        raise ValueError("source must be 'csv'")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    return X_train, X_test, y_train, y_test, names


def baseline(max_depth=None, source="csv", seed=SEED):
    X_train, X_test, y_train, y_test, _ = load_data(source=source, seed=seed)
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    clf.fit(X_train, y_train)
    return clf.score(X_test, y_test)


def baseline_table(depths=(3, 5, 7, None), source="csv", seed=SEED):
    rows = []
    for d in depths:
        accuracy = baseline(d, source, seed)

        if d is None:
            depth = "None"
        else:
            depth = d

        rows.append({"max_depth": depth, "test_accuracy": accuracy})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, names = load_data()
    print("Baseline table")
    print(baseline_table().to_string(index=False))
