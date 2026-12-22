"""Verify the selected run before scoring its holdout. Only load trusted models."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from prepare import DATA, FEATURES, MODEL, RAW, RESULTS, digest, split_data
from train import CONFIGS, METRICS, metrics, pipeline


def verify_cv():
    folds = pd.read_csv(RESULTS / "cv_fold_results.csv")
    table = pd.read_csv(RESULTS / "training_results.csv")
    expected = pd.MultiIndex.from_product([CONFIGS.keys(), range(1, 6)])
    values = folds.set_index(["Model", "Fold"])[METRICS]
    if len(values) != len(expected) or not expected.isin(values.index).all():
        raise ValueError("Expected five unique folds per configuration")
    if not ((values >= 0) & (values <= 1)).all().all():
        raise ValueError("Invalid fold scores")
    rows = []
    for code, name in zip("ABCD", CONFIGS):
        block = values.loc[name]
        row = dict(Model=name, ID=code)
        for metric in METRICS:
            row[metric] = block[metric].mean()
            row[metric.replace("-Score", "") + "-Std"] = block[metric].std(ddof=0)
        rows.append(row)
    ranked = pd.DataFrame(rows).sort_values(["F1-Score", "Recall", "F1-Std", "ID"],
                                             ascending=[False, False, True, True], ignore_index=True)
    pd.testing.assert_frame_equal(table, ranked[table.columns], atol=1e-12, rtol=0)
    return table


def evaluate():
    table = verify_cv()
    lock = json.loads((RESULTS / "selection.json").read_text())
    if (lock["model"] != table.Model.iloc[0] or digest(MODEL) != lock["model_sha256"]
            or digest(RAW) != lock["raw_sha256"] or digest(DATA / "train.csv") != lock["train_sha256"]):
        raise ValueError("Selection or dataset version mismatch")
    model = joblib.load(MODEL)
    if model["mlp"].get_params() != pipeline(lock["model"])["mlp"].get_params():
        raise ValueError("Unexpected model parameters")
    _, train, test = split_data()
    for part, frame in [("train", train), ("test", test)]:
        pd.testing.assert_frame_equal(pd.read_csv(DATA / f"{part}.csv"), frame.reset_index(drop=True))
    np.testing.assert_allclose(model["scaler"].mean_, train[FEATURES].mean())
    np.testing.assert_array_equal(model.classes_, [0, 1])
    actual = test["class"]
    predicted = model.predict(test[FEATURES])
    cm = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    if cm.sum() != len(test):
        raise ValueError("Count mismatch")
    report = pd.DataFrame([dict(Model=lock["model"], ModelVersion=digest(MODEL),
                                TestSHA256=digest(DATA / "test.csv"), N=len(test),
                                PositiveClass=1, **metrics(actual, predicted),
                                TN=tn, FP=fp, FN=fn, TP=tp)])
    report.to_csv(RESULTS / "test_results.csv", index=False)
    return report


def plot_results(table, report):
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    for i, row in table.sort_values("ID").reset_index(drop=True).iterrows():
        avg = row["F1-Score"]
        ax.errorbar(avg, i, xerr=row["F1-Std"], fmt="o", capsize=5, markersize=8,
                    color="#087764" if row.Model == report.Model.iloc[0] else "#345580")
        ax.text(1.02, i, f"{avg:.3%}", transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(4), ["A   16 ReLU", "B   32–16 ReLU", "C   32 Tanh", "D   32–16 ReLU · LR 0.01"])
    ax.set_ylim(3.6, -0.6)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.grid(axis="x", alpha=0.25)
    ax.set(title="Stratified 5-fold CV  |  scaling within each fold", xlabel="Mean F1 ± 1 population SD")
    fig.savefig(folder / "model_comparison.png", dpi=200, bbox_inches="tight")
    cm = report[["TN", "FP", "FN", "TP"]].to_numpy().reshape(2, 2)
    chart = ConfusionMatrixDisplay(cm, display_labels=["Genuine (0)", "Forged (1)"])
    chart.plot(cmap="Blues", values_format="d", colorbar=False)
    chart.ax_.set_title(f"Independent test set  |  n = {cm.sum()}")
    chart.figure_.savefig(folder / "confusion_matrix.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    result = evaluate()
    print(result.to_string(index=False))
    plot_results(verify_cv(), result)
