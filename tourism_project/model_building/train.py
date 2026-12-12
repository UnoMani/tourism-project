"""Step 3 - Model building with experiment tracking.

Loads the train/test splits produced by prep.py, tunes a Random Forest with
GridSearchCV, logs every parameter combination and the final metrics to MLflow,
evaluates the best model on the test set and saves it to
tourism_project/deployment/model.joblib so the pipeline can commit it to the repo.
"""
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "tourism_project" / "deployment" / "model.joblib"

# The CI job starts an MLflow server and sets MLFLOW_TRACKING_URI; locally we fall back to SQLite.
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
mlflow.set_experiment("tourism-wellness-package")

# ---------------------------------------------------------------- load data
Xtrain = pd.read_csv(ROOT / "Xtrain.csv")
Xtest = pd.read_csv(ROOT / "Xtest.csv")
ytrain = pd.read_csv(ROOT / "ytrain.csv").squeeze("columns")
ytest = pd.read_csv(ROOT / "ytest.csv").squeeze("columns")

numeric_cols = Xtrain.select_dtypes(include="number").columns.tolist()
categorical_cols = [c for c in Xtrain.columns if c not in numeric_cols]

# ---------------------------------------------------------------- model + grid
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
])

# class_weight="balanced" because only ~19% of customers bought the package
pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
])

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [10, 20, None],
    "model__min_samples_leaf": [1, 2],
}

# ---------------------------------------------------------------- tune + track
with mlflow.start_run(run_name="random_forest_tuning"):
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid.fit(Xtrain, ytrain)

    # Log every tuned parameter combination as a nested (child) run
    results = grid.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"trial_{i}", nested=True):
            mlflow.log_params({k.replace("model__", ""): str(v) for k, v in params.items()})
            mlflow.log_metric("cv_f1_mean", results["mean_test_score"][i])
            mlflow.log_metric("cv_f1_std", results["std_test_score"][i])

    best_model = grid.best_estimator_
    mlflow.log_params({f"best_{k.replace('model__', '')}": str(v)
                       for k, v in grid.best_params_.items()})

    # ------------------------------------------------------------ evaluate
    pred_train = best_model.predict(Xtrain)
    pred_test = best_model.predict(Xtest)
    proba_test = best_model.predict_proba(Xtest)[:, 1]

    metrics = {
        "cv_best_f1": grid.best_score_,
        "train_accuracy": accuracy_score(ytrain, pred_train),
        "train_f1": f1_score(ytrain, pred_train),
        "test_accuracy": accuracy_score(ytest, pred_test),
        "test_precision": precision_score(ytest, pred_test),
        "test_recall": recall_score(ytest, pred_test),
        "test_f1": f1_score(ytest, pred_test),
        "test_roc_auc": roc_auc_score(ytest, proba_test),
    }
    mlflow.log_metrics(metrics)

    print("Best parameters:", grid.best_params_)
    print("\nMetrics:")
    for name, value in metrics.items():
        print(f"  {name:<15}: {value:.4f}")
    print("\nTest classification report:")
    print(classification_report(ytest, pred_test, target_names=["No purchase", "Purchase"]))

    # ------------------------------------------------------------ save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH, compress=3)
    print(f"Model saved to {MODEL_PATH.relative_to(ROOT)} "
          f"({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

    # Tracking is nice-to-have: never let an artifact-upload problem fail the pipeline
    try:
        mlflow.log_artifact(str(MODEL_PATH))
    except Exception as exc:  # noqa: BLE001
        print("Warning: could not log model artifact to MLflow:", exc)
