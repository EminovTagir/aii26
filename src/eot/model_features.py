from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .features import extract_catboost_frame, extract_feature_frame
from .metrics import tune_threshold
from .utils import ensure_dir, seed_everything, write_json


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    oof_path: Path
    test_path: Path
    metrics_path: Path


def _save_predictions(path: Path, session_ids: np.ndarray, probs: np.ndarray) -> None:
    frame = pd.DataFrame({"session_id": session_ids, "prob": probs})
    frame.to_csv(path, index=False)


def train_feature_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_oof_dir: Path,
    out_test_dir: Path,
    run_name: str,
    seed: int,
    train_catboost: bool = True,
    train_tfidf: bool = True,
    catboost_mode: str = "single",
) -> list[ModelArtifact]:
    ensure_dir(out_oof_dir)
    ensure_dir(out_test_dir)
    seed_everything(seed)
    artifacts: list[ModelArtifact] = []
    feature_train = extract_feature_frame(train_df)
    feature_test = extract_feature_frame(test_df)
    catboost_train = extract_catboost_frame(train_df) if train_catboost else None
    catboost_test = extract_catboost_frame(test_df) if train_catboost else None
    y = train_df["target"].to_numpy()
    session_ids_train = train_df["session_id"].to_numpy()
    session_ids_test = test_df["session_id"].to_numpy()

    if train_catboost:
        if catboost_mode == "segmented":
            artifacts.append(
                _train_catboost_segmented(
                    train_df=train_df,
                    test_df=test_df,
                    catboost_train=catboost_train,
                    catboost_test=catboost_test,
                    y=y,
                    session_ids_train=session_ids_train,
                    session_ids_test=session_ids_test,
                    out_oof_dir=out_oof_dir,
                    out_test_dir=out_test_dir,
                    run_name=run_name,
                    seed=seed,
                )
            )
        else:
            artifacts.append(
                _train_catboost(
                    train_df=train_df,
                    test_df=test_df,
                    feature_train=feature_train,
                    feature_test=feature_test,
                    catboost_train=catboost_train,
                    catboost_test=catboost_test,
                    y=y,
                    session_ids_train=session_ids_train,
                    session_ids_test=session_ids_test,
                    out_oof_dir=out_oof_dir,
                    out_test_dir=out_test_dir,
                    run_name=run_name,
                    seed=seed,
                )
            )

    if train_tfidf:
        artifacts.append(
            _train_tfidf_logreg(
                train_df=train_df,
                test_df=test_df,
                feature_train=feature_train,
                feature_test=feature_test,
                y=y,
                session_ids_train=session_ids_train,
                session_ids_test=session_ids_test,
                out_oof_dir=out_oof_dir,
                out_test_dir=out_test_dir,
                run_name=run_name,
                seed=seed,
            )
        )

    return artifacts


def _train_catboost(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_train: pd.DataFrame,
    feature_test: pd.DataFrame,
    catboost_train: pd.DataFrame | None,
    catboost_test: pd.DataFrame | None,
    y: np.ndarray,
    session_ids_train: np.ndarray,
    session_ids_test: np.ndarray,
    out_oof_dir: Path,
    out_test_dir: Path,
    run_name: str,
    seed: int,
) -> ModelArtifact:
    try:
        from catboost import CatBoostClassifier, Pool
    except ModuleNotFoundError as exc:
        raise RuntimeError("catboost is required for --train-catboost") from exc

    if catboost_train is None or catboost_test is None:
        raise RuntimeError("CatBoost features were not prepared")

    oof = np.zeros(len(train_df), dtype=float)
    test_preds = np.zeros(len(test_df), dtype=float)
    fold_scores = []
    text_feature_names = [
        "text_joined_cb",
        "last_text_cb",
        "prev_text_cb",
        "first_text_cb",
        "history_text_cb",
        "tail2_text_cb",
    ]
    cat_feature_names = [
        "last_token_cb",
        "prev_last_token_cb",
        "first_token_cb",
        "last_bigram_cb",
        "final_char_cb",
        "final_bigram_cb",
        "num_messages_cb",
        "last_time_bucket_cb",
        "prev_time_bucket_cb",
        "time_seq_cb",
        "len_seq_cb",
        "reply_seq_cb",
        "reply_last_cb",
        "reply_sum_cb",
        "conversation_prefix_cb",
        "conversation_suffix_cb",
        "last_len_bucket_cb",
        "prev_len_bucket_cb",
        "last_prev_token_combo_cb",
        "last_prev_time_combo_cb",
        "last_prev_reply_combo_cb",
    ]
    params = {
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "depth": 7,
        "learning_rate": 0.05,
        "l2_leaf_reg": 5.0,
        "iterations": 4000,
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
        "od_type": "Iter",
        "od_wait": 250,
        "thread_count": -1,
    }

    for fold in sorted(train_df["fold"].unique()):
        train_mask = train_df["fold"] != fold
        valid_mask = ~train_mask
        train_pool = Pool(
            data=catboost_train.loc[train_df.loc[train_mask, "session_id"]],
            label=y[train_mask],
            cat_features=cat_feature_names,
            text_features=text_feature_names,
        )
        valid_pool = Pool(
            data=catboost_train.loc[train_df.loc[valid_mask, "session_id"]],
            label=y[valid_mask],
            cat_features=cat_feature_names,
            text_features=text_feature_names,
        )
        test_pool = Pool(
            data=catboost_test.loc[session_ids_test],
            cat_features=cat_feature_names,
            text_features=text_feature_names,
        )
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        valid_probs = model.predict_proba(valid_pool)[:, 1]
        oof[valid_mask] = valid_probs
        test_preds += model.predict_proba(test_pool)[:, 1] / train_df["fold"].nunique()
        fold_scores.append(tune_threshold(y[valid_mask], valid_probs).__dict__)

    threshold = tune_threshold(y, oof)
    model_name = f"{run_name}_catboost"
    oof_path = out_oof_dir / f"{model_name}.csv"
    test_path = out_test_dir / f"{model_name}.csv"
    metrics_path = out_oof_dir / f"{model_name}.metrics.json"
    _save_predictions(oof_path, session_ids_train, oof)
    _save_predictions(test_path, session_ids_test, test_preds)
    write_json(
        metrics_path,
        {
            "model_name": model_name,
            "threshold": threshold.__dict__,
            "fold_scores": fold_scores,
        },
    )
    return ModelArtifact(name=model_name, oof_path=oof_path, test_path=test_path, metrics_path=metrics_path)


def _train_catboost_segmented(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    catboost_train: pd.DataFrame | None,
    catboost_test: pd.DataFrame | None,
    y: np.ndarray,
    session_ids_train: np.ndarray,
    session_ids_test: np.ndarray,
    out_oof_dir: Path,
    out_test_dir: Path,
    run_name: str,
    seed: int,
) -> ModelArtifact:
    try:
        from catboost import CatBoostClassifier, Pool
    except ModuleNotFoundError as exc:
        raise RuntimeError("catboost is required for segmented catboost mode") from exc

    if catboost_train is None or catboost_test is None:
        raise RuntimeError("CatBoost features were not prepared")

    text_feature_names = [
        "text_joined_cb",
        "last_text_cb",
        "prev_text_cb",
        "first_text_cb",
        "history_text_cb",
        "tail2_text_cb",
    ]
    cat_feature_names = [
        "last_token_cb",
        "prev_last_token_cb",
        "first_token_cb",
        "last_bigram_cb",
        "final_char_cb",
        "final_bigram_cb",
        "num_messages_cb",
        "last_time_bucket_cb",
        "prev_time_bucket_cb",
        "time_seq_cb",
        "len_seq_cb",
        "reply_seq_cb",
        "reply_last_cb",
        "reply_sum_cb",
        "conversation_prefix_cb",
        "conversation_suffix_cb",
        "last_len_bucket_cb",
        "prev_len_bucket_cb",
        "last_prev_token_combo_cb",
        "last_prev_time_combo_cb",
        "last_prev_reply_combo_cb",
    ]
    segment_configs = {
        "m2": {
            "mask_train": train_df["num_messages"] == 2,
            "mask_test": test_df["num_messages"] == 2,
            "params": {
                "loss_function": "Logloss",
                "eval_metric": "Logloss",
                "depth": 8,
                "learning_rate": 0.035,
                "l2_leaf_reg": 6.0,
                "iterations": 5000,
                "random_seed": seed,
                "verbose": False,
                "allow_writing_files": False,
                "od_type": "Iter",
                "od_wait": 300,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 0.3,
                "thread_count": -1,
            },
        },
        "m3p": {
            "mask_train": train_df["num_messages"] >= 3,
            "mask_test": test_df["num_messages"] >= 3,
            "params": {
                "loss_function": "Logloss",
                "eval_metric": "Logloss",
                "depth": 9,
                "learning_rate": 0.03,
                "l2_leaf_reg": 7.0,
                "iterations": 6000,
                "random_seed": seed + 11,
                "verbose": False,
                "allow_writing_files": False,
                "od_type": "Iter",
                "od_wait": 350,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 0.5,
                "thread_count": -1,
            },
        },
    }

    oof = np.zeros(len(train_df), dtype=float)
    test_preds = np.zeros(len(test_df), dtype=float)
    fold_scores: dict[str, list[dict]] = {"m1_rule": [], "m2": [], "m3p": []}

    for segment_name, config in segment_configs.items():
        mask_train = config["mask_train"].to_numpy()
        mask_test = config["mask_test"].to_numpy()
        segment_df = train_df.loc[mask_train].copy()
        segment_features = catboost_train.loc[segment_df["session_id"]]
        segment_y = y[mask_train]
        segment_oof = np.zeros(len(segment_df), dtype=float)
        segment_test_pred = np.zeros(mask_test.sum(), dtype=float)

        for fold in sorted(segment_df["fold"].unique()):
            fold_train_mask = segment_df["fold"] != fold
            fold_valid_mask = ~fold_train_mask
            train_pool = Pool(
                data=segment_features.loc[segment_df.loc[fold_train_mask, "session_id"]],
                label=segment_y[fold_train_mask],
                cat_features=cat_feature_names,
                text_features=text_feature_names,
            )
            valid_pool = Pool(
                data=segment_features.loc[segment_df.loc[fold_valid_mask, "session_id"]],
                label=segment_y[fold_valid_mask],
                cat_features=cat_feature_names,
                text_features=text_feature_names,
            )
            test_pool = Pool(
                data=catboost_test.loc[test_df.loc[mask_test, "session_id"]],
                cat_features=cat_feature_names,
                text_features=text_feature_names,
            )
            model = CatBoostClassifier(**config["params"])
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
            valid_probs = model.predict_proba(valid_pool)[:, 1]
            segment_oof[fold_valid_mask] = valid_probs
            segment_test_pred += model.predict_proba(test_pool)[:, 1] / segment_df["fold"].nunique()
            fold_scores[segment_name].append(tune_threshold(segment_y[fold_valid_mask], valid_probs).__dict__)

        oof_indices = train_df.index[mask_train]
        test_indices = test_df.index[mask_test]
        oof[oof_indices] = segment_oof
        test_preds[test_indices] = segment_test_pred

    threshold = tune_threshold(y, oof)
    model_name = f"{run_name}_catboost_segmented"
    oof_path = out_oof_dir / f"{model_name}.csv"
    test_path = out_test_dir / f"{model_name}.csv"
    metrics_path = out_oof_dir / f"{model_name}.metrics.json"
    _save_predictions(oof_path, session_ids_train, oof)
    _save_predictions(test_path, session_ids_test, test_preds)
    write_json(
        metrics_path,
        {
            "model_name": model_name,
            "threshold": threshold.__dict__,
            "fold_scores": fold_scores,
            "notes": {
                "num_messages_eq_1": "forced probability 0.0",
                "segments": ["num_messages==2", "num_messages>=3"],
            },
        },
    )
    return ModelArtifact(name=model_name, oof_path=oof_path, test_path=test_path, metrics_path=metrics_path)


def _train_tfidf_logreg(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_train: pd.DataFrame,
    feature_test: pd.DataFrame,
    y: np.ndarray,
    session_ids_train: np.ndarray,
    session_ids_test: np.ndarray,
    out_oof_dir: Path,
    out_test_dir: Path,
    run_name: str,
    seed: int,
) -> ModelArtifact:
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 6), min_df=3, max_features=200_000)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=100_000)

    oof = np.zeros(len(train_df), dtype=float)
    test_preds = np.zeros(len(test_df), dtype=float)
    fold_scores = []

    for fold in sorted(train_df["fold"].unique()):
        train_mask = train_df["fold"] != fold
        valid_mask = ~train_mask

        x_train_char = char_vec.fit_transform(train_df.loc[train_mask, "last_text"])
        x_valid_char = char_vec.transform(train_df.loc[valid_mask, "last_text"])
        x_test_char = char_vec.transform(test_df["last_text"])

        x_train_word = word_vec.fit_transform(train_df.loc[train_mask, "text_joined"])
        x_valid_word = word_vec.transform(train_df.loc[valid_mask, "text_joined"])
        x_test_word = word_vec.transform(test_df["text_joined"])

        x_train_num = sparse.csr_matrix(feature_train.loc[train_df.loc[train_mask, "session_id"]].to_numpy(dtype=np.float32))
        x_valid_num = sparse.csr_matrix(feature_train.loc[train_df.loc[valid_mask, "session_id"]].to_numpy(dtype=np.float32))
        x_test_num = sparse.csr_matrix(feature_test.loc[session_ids_test].to_numpy(dtype=np.float32))

        x_train = sparse.hstack([x_train_char, x_train_word, x_train_num], format="csr")
        x_valid = sparse.hstack([x_valid_char, x_valid_word, x_valid_num], format="csr")
        x_test = sparse.hstack([x_test_char, x_test_word, x_test_num], format="csr")

        model = LogisticRegression(
            C=2.0,
            max_iter=200,
            random_state=seed,
            class_weight=None,
            n_jobs=-1,
            solver="saga",
        )
        model.fit(x_train, y[train_mask])
        valid_probs = model.predict_proba(x_valid)[:, 1]
        oof[valid_mask] = valid_probs
        test_preds += model.predict_proba(x_test)[:, 1] / train_df["fold"].nunique()
        fold_scores.append(tune_threshold(y[valid_mask], valid_probs).__dict__)

    threshold = tune_threshold(y, oof)
    model_name = f"{run_name}_tfidf_lr"
    oof_path = out_oof_dir / f"{model_name}.csv"
    test_path = out_test_dir / f"{model_name}.csv"
    metrics_path = out_oof_dir / f"{model_name}.metrics.json"
    _save_predictions(oof_path, session_ids_train, oof)
    _save_predictions(test_path, session_ids_test, test_preds)
    write_json(
        metrics_path,
        {
            "model_name": model_name,
            "threshold": threshold.__dict__,
            "fold_scores": fold_scores,
        },
    )
    return ModelArtifact(name=model_name, oof_path=oof_path, test_path=test_path, metrics_path=metrics_path)
