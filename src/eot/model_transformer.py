from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import tune_threshold
from .utils import ensure_dir, seed_everything, write_json


@dataclass(frozen=True)
class TransformerConfig:
    model_name: str
    run_name: str
    max_length: int = 384
    learning_rate: float = 2e-5
    train_batch_size: int = 8
    eval_batch_size: int = 16
    num_train_epochs: int = 3
    weight_decay: float = 0.01


def train_transformer_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_oof_dir: Path,
    out_test_dir: Path,
    model_dir: Path,
    config: TransformerConfig,
    seed: int,
) -> dict:
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError("torch, transformers, and accelerate are required for train-transformer") from exc

    ensure_dir(out_oof_dir)
    ensure_dir(out_test_dir)
    ensure_dir(model_dir)
    seed_everything(seed)

    class TextDataset(Dataset):
        def __init__(self, encodings: dict[str, list], labels: np.ndarray | None = None):
            self.encodings = encodings
            self.labels = labels

        def __len__(self) -> int:
            return len(self.encodings["input_ids"])

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = {key: torch.tensor(values[idx]) for key, values in self.encodings.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    y = train_df["target"].to_numpy()
    session_ids_train = train_df["session_id"].to_numpy()
    session_ids_test = test_df["session_id"].to_numpy()
    test_probs = np.zeros(len(test_df), dtype=float)
    oof_probs = np.zeros(len(train_df), dtype=float)
    fold_scores = []

    test_encodings = tokenizer(
        test_df["serialized_text"].tolist(),
        truncation=True,
        max_length=config.max_length,
        padding=False,
    )
    test_dataset = TextDataset(test_encodings)

    for fold in sorted(train_df["fold"].unique()):
        train_mask = train_df["fold"] != fold
        valid_mask = ~train_mask
        fold_name = f"{config.run_name}_fold{fold}"
        fold_dir = model_dir / fold_name
        ensure_dir(fold_dir)

        train_encodings = tokenizer(
            train_df.loc[train_mask, "serialized_text"].tolist(),
            truncation=True,
            max_length=config.max_length,
            padding=False,
        )
        valid_encodings = tokenizer(
            train_df.loc[valid_mask, "serialized_text"].tolist(),
            truncation=True,
            max_length=config.max_length,
            padding=False,
        )
        train_dataset = TextDataset(train_encodings, labels=y[train_mask])
        valid_dataset = TextDataset(valid_encodings, labels=y[valid_mask])

        model = AutoModelForSequenceClassification.from_pretrained(config.model_name, num_labels=2)
        args = TrainingArguments(
            output_dir=str(fold_dir),
            learning_rate=config.learning_rate,
            per_device_train_batch_size=config.train_batch_size,
            per_device_eval_batch_size=config.eval_batch_size,
            num_train_epochs=config.num_train_epochs,
            weight_decay=config.weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f0_5",
            greater_is_better=True,
            report_to="none",
            save_total_limit=1,
            bf16=torch.cuda.is_available(),
            seed=seed,
        )

        def compute_metrics(eval_prediction) -> dict[str, float]:
            logits = eval_prediction.predictions
            labels = eval_prediction.label_ids
            probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
            result = tune_threshold(labels.astype(int), probs)
            return {"f0_5": result.fbeta, "precision": result.precision, "recall": result.recall}

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=valid_dataset,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
        )
        trainer.train()
        valid_logits = trainer.predict(valid_dataset).predictions
        valid_fold_probs = torch.softmax(torch.tensor(valid_logits), dim=1)[:, 1].numpy()
        oof_probs[valid_mask] = valid_fold_probs

        test_logits = trainer.predict(test_dataset).predictions
        test_fold_probs = torch.softmax(torch.tensor(test_logits), dim=1)[:, 1].numpy()
        test_probs += test_fold_probs / train_df["fold"].nunique()
        fold_scores.append(tune_threshold(y[valid_mask], valid_fold_probs).__dict__)

    threshold = tune_threshold(y, oof_probs)
    model_name = config.run_name
    oof_path = out_oof_dir / f"{model_name}.csv"
    test_path = out_test_dir / f"{model_name}.csv"
    pd.DataFrame({"session_id": session_ids_train, "prob": oof_probs}).to_csv(oof_path, index=False)
    pd.DataFrame({"session_id": session_ids_test, "prob": test_probs}).to_csv(test_path, index=False)
    metrics = {
        "model_name": model_name,
        "backbone": config.model_name,
        "threshold": threshold.__dict__,
        "fold_scores": fold_scores,
    }
    write_json(out_oof_dir / f"{model_name}.metrics.json", metrics)
    return metrics
