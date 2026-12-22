"""Model-side integration checks that can run before the UI is available."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from input_validation import validate_input
from prepare import FEATURES, MODEL, RESULTS, digest, split_data


@pytest.fixture(scope="module")
def model():
    lock = json.loads((RESULTS / "selection.json").read_text())
    assert digest(MODEL) == lock["model_sha256"]
    return joblib.load(MODEL)


def test_pipeline(model):
    assert isinstance(model["scaler"], StandardScaler)
    assert isinstance(model["mlp"], MLPClassifier)
    assert model.feature_names_in_.tolist() == FEATURES
    assert model.classes_.tolist() == [0, 1]


@pytest.mark.parametrize("label", [0, 1])
def test_raw_prediction(model, label):
    _, training, _ = split_data()
    values = training.loc[training["class"] == label, FEATURES].iloc[0].tolist()
    x = pd.DataFrame(validate_input(values), columns=FEATURES)
    assert model.predict(x)[0] == label
    p = model.predict_proba(x)[0]
    assert np.all((p >= 0) & (p <= 1))
    assert p.sum() == pytest.approx(1)
    assert model.classes_[p.argmax()] == label
    np.testing.assert_array_equal(p, model.predict_proba(x)[0])


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinite_input(value):
    with pytest.raises(ValueError, match="finite"):
        validate_input([0, 0, value, 0])
