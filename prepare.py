"""Create reproducible, unscaled splits without changing the UCI source."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from input_validation import FEATURE_NAMES as FEATURES

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/data_banknote_authentication.txt"
DATA = ROOT / "data/processed"
RESULTS = ROOT / "results"
MODEL = ROOT / "models/best_model.joblib"
SEED = 42


def digest(path):
    content = path.read_bytes()
    if path.suffix in {".txt", ".csv"}:
        content = content.replace(b"\r\n", b"\n")
    return sha256(content).hexdigest()


def split_data():
    raw = pd.read_csv(RAW, header=None)
    raw.columns = FEATURES + ["class"]
    if not np.isfinite(raw.values).all() or set(raw["class"]) != {0, 1}:
        raise ValueError("Unexpected labels or non-finite values")
    clean = raw.drop_duplicates()
    if clean.duplicated(FEATURES).any():
        raise ValueError("Conflicting labels for identical features")
    train, test = train_test_split(clean, test_size=0.2, stratify=clean["class"],
                                   random_state=SEED)
    if not train.merge(test, on=FEATURES).empty:
        raise ValueError("Feature overlap across splits")
    return raw, train, test


def prepare():
    raw, train, test = split_data()
    DATA.mkdir(parents=True, exist_ok=True)
    for name, frame in [("train", train), ("test", test)]:
        frame.to_csv(DATA / f"{name}.csv", index=False, lineterminator="\n")
    print("Removed duplicate rows:", len(raw) - len(train) - len(test))
    print("Shared feature vectors: 0")
    return pd.DataFrame({name: frame["class"].value_counts()
                         for name, frame in [("Source", raw), ("Train", train), ("Test", test)]})


if __name__ == "__main__":
    print(prepare())
