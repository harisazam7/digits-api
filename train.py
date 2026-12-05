"""Train a digit classifier and save it to model/model.joblib.

Logs parameters, metrics and the model to MLflow if MLflow is installed
(locally: `mlflow ui` to view runs). In Docker, MLflow is skipped.
"""

from pathlib import Path

import joblib
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

try:
    import mlflow
except ImportError:  # MLflow is optional (not installed in the Docker image)
    mlflow = None

MODEL_PATH = Path(__file__).parent / "model" / "model.joblib"
PARAMS = {"n_estimators": 300, "max_depth": None, "random_state": 0}


def train() -> float:
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )
    model = RandomForestClassifier(**PARAMS).fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    if mlflow is not None:
        mlflow.set_experiment("digits-api")
        with mlflow.start_run():
            mlflow.log_params(PARAMS)
            mlflow.log_metric("test_accuracy", acc)
            mlflow.log_artifact(str(MODEL_PATH))
    return acc


if __name__ == "__main__":
    print(f"test accuracy: {train():.3f}  -> saved {MODEL_PATH}")
