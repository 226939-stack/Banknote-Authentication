# Banknote input and model contract

Source: [UCI Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication). The project uses 0 = genuine, 1 = forged (positive class). The UCI overview describes both classes without explicitly assigning the numeric codes.

## Application input

Supply four finite real values in original units in this order: variance, skewness, curtosis, entropy. Keep the source spelling curtosis. Allow negative values. Reject missing, boolean, textual and non-finite inputs. No business-specific hard bounds have been established. Flag unusually large inputs for review and handle errors without displaying stale predictions.

## Inference

Load the trusted saved Pipeline once. It contains StandardScaler and MLPClassifier. Do not apply a separate scaler, train at prediction time or reuse the old standalone classifier. Use class IDs from classes_ to label probabilities.

```python
import joblib
import pandas as pd
from input_validation import FEATURE_NAMES, validate_input

model = joblib.load("models/best_model.joblib")

def predict(values):
    x = pd.DataFrame(validate_input(values), columns=FEATURE_NAMES)
    label = int(model.predict(x)[0])
    probabilities = dict(zip(model.classes_.tolist(), model.predict_proba(x)[0].tolist()))
    return label, probabilities
```

The reported probabilities are model outputs. They do not establish authenticity outside this dataset.
