
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier


# 1. Set project paths
PROJECT_ROOT = Path(__file__).resolve().parent

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train_scaled.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
RESULTS_PATH = RESULTS_DIR / "training_results.csv"


# 2. Load training data
if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_PATH}. "
        "Please run the preprocessing notebook first."
    )

train_data = pd.read_csv(TRAIN_PATH)

feature_columns = [
    "variance",
    "skewness",
    "curtosis",
    "entropy"
]

X_train = train_data[feature_columns]
y_train = train_data["class"]

print("Training dataset loaded.")
print("Dataset shape:", train_data.shape)


# 3. Define MLP model configurations
model_configs = {
    "MLP_16_ReLU": {
        "hidden_layer_sizes": (16,),
        "activation": "relu",
        "learning_rate_init": 0.001
    },
    "MLP_32_16_ReLU": {
        "hidden_layer_sizes": (32, 16),
        "activation": "relu",
        "learning_rate_init": 0.001
    },
    "MLP_32_Tanh": {
        "hidden_layer_sizes": (32,),
        "activation": "tanh",
        "learning_rate_init": 0.001
    },
    "MLP_32_16_ReLU_LR": {
        "hidden_layer_sizes": (32, 16),
        "activation": "relu",
        "learning_rate_init": 0.01
    }
}


# 4. Perform 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring_metrics = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

results = []

for model_name, config in model_configs.items():

    model = MLPClassifier(
        **config,
        solver="adam",
        max_iter=1500,
        random_state=42
    )

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring_metrics,
        n_jobs=1
    )

    results.append({
        "Model": model_name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1-Score": scores["test_f1"].mean(),
        "F1-Std": scores["test_f1"].std()
    })


# 5. Compare models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1-Score",
    ascending=False
).reset_index(drop=True)

print("\nCross-validation results:")
print(results_df.round(4).to_string(index=False))

# Select the model with the highest F1-Score.
# If there is a tie, the first model in the original configuration order is selected.
best_model_name = results_df.iloc[0]["Model"]
best_config = model_configs[best_model_name]

print("\nSelected model:", best_model_name)


# 6. Train the selected model using all training data
best_model = MLPClassifier(
    **best_config,
    solver="adam",
    max_iter=1500,
    random_state=42
)

best_model.fit(X_train, y_train)

print("Final model training completed.")
print("Training accuracy:", round(best_model.score(X_train, y_train), 4))


# 7. Save the trained model and results
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)
results_df.to_csv(RESULTS_PATH, index=False)

print("\nFiles saved successfully:")
print("Model:", MODEL_PATH)
print("Results:", RESULTS_PATH)
