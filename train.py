"""Compare four MLPs on training folds and save the selected fitted pipeline."""
import json
import warnings

import joblib
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prepare import DATA, FEATURES, MODEL, RAW, RESULTS, SEED, digest

CONFIGS = {
    "MLP_16_ReLU": ((16,), "relu", 0.001),
    "MLP_32_16_ReLU": ((32, 16), "relu", 0.001),
    "MLP_32_Tanh": ((32,), "tanh", 0.001),
    "MLP_32_16_ReLU_LR": ((32, 16), "relu", 0.01),
}
METRICS = ["Accuracy", "Precision", "Recall", "F1-Score"]


def pipeline(name):
    layers, activation, rate = CONFIGS[name]
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=layers, activation=activation,
                              learning_rate_init=rate, max_iter=1500,
                              solver="adam", random_state=SEED)),
    ])


def metrics(y, predicted):
    return dict(zip(METRICS, [accuracy_score(y, predicted),
                               precision_score(y, predicted, zero_division=0),
                               recall_score(y, predicted, zero_division=0),
                               f1_score(y, predicted, zero_division=0)]))


def fit(name, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return pipeline(name).fit(X, y)


def train():
    path = DATA / "train.csv"
    data = pd.read_csv(path)
    X, y = data[FEATURES], data["class"]
    if X.duplicated().any() or set(y) != {0, 1}:
        raise ValueError("Run prepare.py to regenerate the training split")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    records = []
    for name in CONFIGS:
        for fold, (a, b) in enumerate(folds, start=1):
            model = fit(name, X.iloc[a], y.iloc[a])
            records.append(dict(Model=name, Fold=fold, TrainN=len(a), ValidationN=len(b),
                                Iterations=model["mlp"].n_iter_,
                                **metrics(y.iloc[b], model.predict(X.iloc[b]))))
    scores = pd.DataFrame(records)
    groups = scores.groupby("Model", sort=False)[METRICS]
    sd = groups.std(ddof=0).add_suffix("-Std").rename(columns={"F1-Score-Std": "F1-Std"})
    summary = groups.mean().join(sd).reset_index()
    summary["ID"] = list("ABCD")
    summary = summary.sort_values(["F1-Score", "Recall", "F1-Std", "ID"],
                                  ascending=[False, False, True, True], ignore_index=True)
    winner = summary.loc[0, "Model"]
    final = fit(winner, X, y)
    MODEL.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "cv_fold_results.csv", index=False)
    summary.to_csv(RESULTS / "training_results.csv", index=False)
    joblib.dump(final, MODEL)
    lock = dict(model=winner, model_sha256=digest(MODEL), raw_sha256=digest(RAW),
                train_sha256=digest(path), seed=SEED, sklearn=sklearn.__version__,
                configs=CONFIGS, iterations=final["mlp"].n_iter_,
                selection="mean F1 desc, mean recall desc, population F1 SD asc, ID asc")
    (RESULTS / "selection.json").write_text(json.dumps(lock, indent=2), encoding="utf8")
    print("Selected:", winner, "| Final iterations:", lock["iterations"])
    return summary


if __name__ == "__main__":
    print(train().to_string(index=False))
