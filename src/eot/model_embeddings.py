from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import extract_feature_frame
from .metrics import tune_threshold
from .utils import ensure_dir, seed_everything, write_json


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str
    run_name: str
    text_column: str = "serialized_text"
    max_length: int = 256
    batch_size: int = 64


def _mean_pool(last_hidden_state, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def _encode_texts(texts: list[str], config: EmbeddingConfig, device: str) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModel.from_pretrained(config.model_name)
    model.to(device)
    model.eval()

    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), config.batch_size):
            batch = texts[start : start + config.batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=config.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            result = model(**encoded)
            pooled = _mean_pool(result.last_hidden_state, encoded["attention_mask"])
            outputs.append(pooled.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def train_embedding_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_oof_dir: Path,
    out_test_dir: Path,
    embedding_dir: Path,
    config: EmbeddingConfig,
    seed: int,
) -> dict:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("torch and transformers are required for embedding models") from exc

    ensure_dir(out_oof_dir)
    ensure_dir(out_test_dir)
    ensure_dir(embedding_dir)
    seed_everything(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    y = train_df["target"].to_numpy()
    session_ids_train = train_df["session_id"].to_numpy()
    session_ids_test = test_df["session_id"].to_numpy()

    train_embeddings = _encode_texts(train_df[config.text_column].tolist(), config=config, device=device)
    test_embeddings = _encode_texts(test_df[config.text_column].tolist(), config=config, device=device)

    numeric_train = extract_feature_frame(train_df).loc[session_ids_train].to_numpy(dtype=np.float32)
    numeric_test = extract_feature_frame(test_df).loc[session_ids_test].to_numpy(dtype=np.float32)
    train_x = np.concatenate([train_embeddings, numeric_train], axis=1)
    test_x = np.concatenate([test_embeddings, numeric_test], axis=1)

    oof_probs = np.zeros(len(train_df), dtype=float)
    test_probs = np.zeros(len(test_df), dtype=float)
    fold_scores = []
    for fold in sorted(train_df["fold"].unique()):
        train_mask = train_df["fold"] != fold
        valid_mask = ~train_mask
        model = LogisticRegression(
            C=1.5,
            max_iter=1000,
            random_state=seed + fold,
            solver="lbfgs",
            n_jobs=1,
        )
        model.fit(train_x[train_mask], y[train_mask])
        valid_probs = model.predict_proba(train_x[valid_mask])[:, 1]
        oof_probs[valid_mask] = valid_probs
        test_probs += model.predict_proba(test_x)[:, 1] / train_df["fold"].nunique()
        fold_scores.append(tune_threshold(y[valid_mask], valid_probs).__dict__)

    model_name = config.run_name
    oof_path = out_oof_dir / f"{model_name}.csv"
    test_path = out_test_dir / f"{model_name}.csv"
    pd.DataFrame({"session_id": session_ids_train, "prob": oof_probs}).to_csv(oof_path, index=False)
    pd.DataFrame({"session_id": session_ids_test, "prob": test_probs}).to_csv(test_path, index=False)

    np.save(embedding_dir / f"{model_name}_train.npy", train_embeddings)
    np.save(embedding_dir / f"{model_name}_test.npy", test_embeddings)

    metrics = {
        "model_name": model_name,
        "backbone": config.model_name,
        "text_column": config.text_column,
        "threshold": tune_threshold(y, oof_probs).__dict__,
        "fold_scores": fold_scores,
    }
    write_json(out_oof_dir / f"{model_name}.metrics.json", metrics)
    return metrics
