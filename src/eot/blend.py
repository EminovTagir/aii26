from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .metrics import tune_threshold
from .utils import ensure_dir, write_json


def _load_prediction_dir(path: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for csv_path in sorted(path.glob("*.csv")):
        frames[csv_path.stem] = pd.read_csv(csv_path)
    return frames


def blend_predictions(
    prepared_dir: Path,
    oof_dir: Path,
    test_dir: Path,
    submission_dir: Path,
    submission_name: str,
) -> dict:
    ensure_dir(submission_dir)
    train_df = pd.read_pickle(prepared_dir / "train.pkl")[["session_id", "target"]]
    test_df = pd.read_pickle(prepared_dir / "test.pkl")[["session_id"]]
    oof_frames = _load_prediction_dir(oof_dir)
    test_frames = _load_prediction_dir(test_dir)
    model_names = sorted(set(oof_frames) & set(test_frames))
    if not model_names:
        raise RuntimeError("No overlapping OOF/test prediction files found")

    train_blend = train_df.copy()
    test_blend = test_df.copy()
    for model_name in model_names:
        train_blend = train_blend.merge(oof_frames[model_name].rename(columns={"prob": model_name}), on="session_id")
        test_blend = test_blend.merge(test_frames[model_name].rename(columns={"prob": model_name}), on="session_id")

    feature_cols = model_names
    x_train = train_blend[feature_cols].to_numpy()
    y_train = train_blend["target"].to_numpy()
    x_test = test_blend[feature_cols].to_numpy()

    logistic = LogisticRegression(C=1.0, max_iter=1000)
    logistic.fit(x_train, y_train)
    stacked_train = logistic.predict_proba(x_train)[:, 1]
    stacked_test = logistic.predict_proba(x_test)[:, 1]
    stacked_result = tune_threshold(y_train, stacked_train)

    mean_train = x_train.mean(axis=1)
    mean_test = x_test.mean(axis=1)
    mean_result = tune_threshold(y_train, mean_train)

    if mean_result.fbeta > stacked_result.fbeta:
        chosen = "mean"
        train_probs = mean_train
        test_probs = mean_test
        result = mean_result
    else:
        chosen = "logistic"
        train_probs = stacked_train
        test_probs = stacked_test
        result = stacked_result

    submission = pd.DataFrame(
        {
            "session_id": test_blend["session_id"],
            "target": (test_probs >= result.threshold).astype(int),
        }
    )
    submission_path = submission_dir / f"{submission_name}.csv"
    submission.to_csv(submission_path, index=False)

    metrics = {
        "models": model_names,
        "blend_type": chosen,
        "threshold": result.__dict__,
        "submission_path": str(submission_path),
    }
    write_json(submission_dir / f"{submission_name}.metrics.json", metrics)
    return metrics

