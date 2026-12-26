"""Load the CSV, reject bad rows, build features, split and scale."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_data(path=config.DATA_PATH):
    raw = pd.read_csv(path, encoding="utf-8-sig")
    df = raw[list(config.COLUMNS)].rename(columns=config.COLUMNS)

    for column in df.columns.drop("type"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    good = df.notna().all(axis=1) & df["type"].isin(config.TYPES) & df["failure"].isin([0, 1])
    print(f"Loaded {len(df)} rows, rejected {int((~good).sum())} bad rows")
    return add_features(df[good])


def add_features(df):
    df = df.copy()
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    df["power"] = df["torque"] * df["speed"] * 2 * np.pi / 60  # watts
    for t in config.TYPES:
        df[f"type_{t}"] = (df["type"] == t).astype(float)
    return df


def split_data(df):
    """70/15/15 split that keeps the same failure rate in every part."""
    rest_size = config.VAL_SIZE + config.TEST_SIZE
    train, rest = train_test_split(df, test_size=rest_size, stratify=df["failure"],
                                   random_state=config.SEED)
    val, test = train_test_split(rest, test_size=config.TEST_SIZE / rest_size,
                                 stratify=rest["failure"], random_state=config.SEED)
    return train, val, test


def fit_scaler(train):
    """Mean and standard deviation come from the training set only."""
    return {"mean": train[config.NUMERIC].mean().tolist(),
            "std": train[config.NUMERIC].std(ddof=0).tolist()}


def transform(df, scaler):
    x = df[config.FEATURES].to_numpy(dtype=np.float32)
    n = len(config.NUMERIC)
    x[:, :n] = (x[:, :n] - np.float32(scaler["mean"])) / np.float32(scaler["std"])
    return x


def prepare():
    train, val, test = split_data(load_data())
    scaler = fit_scaler(train)
    sets = {name: (transform(part, scaler), part["failure"].to_numpy(dtype=np.float32))
            for name, part in (("train", train), ("val", val), ("test", test))}
    return sets, scaler


if __name__ == "__main__":
    sets, _ = prepare()
    for name, (x, y) in sets.items():
        print(f"{name:5s} X={x.shape} y={y.shape} failures={int(y.sum())}")
