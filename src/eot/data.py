from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .config import DEFAULT_COMPETITION
from .utils import ensure_dir, maybe_fix_mojibake, quantile_bucket, stable_hash, write_json


KAGGLE_MCP_URL = "https://www.kaggle.com/mcp"
TIME_BUCKETS = [1, 3, 7, 15, 30, 60, 120, 300, 600]


@dataclass(frozen=True)
class PreparedData:
    train: pd.DataFrame
    test: pd.DataFrame


def _kaggle_headers() -> dict[str, str]:
    token = os.environ.get("KAGGLE_MCP_BEARER_TOKEN")
    if not token:
        raise RuntimeError("KAGGLE_MCP_BEARER_TOKEN is required for Kaggle MCP downloads")
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }


def _mcp_call(name: str, arguments: dict) -> dict:
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    response = requests.post(KAGGLE_MCP_URL, headers=_kaggle_headers(), json=payload, timeout=120)
    response.raise_for_status()
    for line in response.text.splitlines():
        if line.startswith("data: "):
            data = json.loads(line[6:])
            if data["result"].get("isError"):
                raise RuntimeError(data["result"]["content"][0]["text"])
            return json.loads(data["result"]["content"][0]["text"])
    raise RuntimeError(f"No JSON-RPC data frame returned for {name}")


def download_competition_files(out_dir: Path, competition: str = DEFAULT_COMPETITION) -> list[Path]:
    ensure_dir(out_dir)
    listed = _mcp_call("list_competition_data_files", {"request": {"competitionName": competition}})
    written_paths: list[Path] = []
    for entry in listed["files"]:
        file_name = entry["name"]
        signed = _mcp_call(
            "download_competition_data_file",
            {"request": {"competitionName": competition, "fileName": file_name}},
        )
        target_path = out_dir / file_name
        with requests.get(signed["url"], stream=True, timeout=120) as response:
            response.raise_for_status()
            with target_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        written_paths.append(target_path)
    return written_paths


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_messages(messages: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for idx, message in enumerate(messages):
        text = message.get("text", "")
        raw_text = text if isinstance(text, str) else str(text)
        fixed_text = maybe_fix_mojibake(raw_text)
        time_diff = float(message.get("time_diff", 0.0))
        is_reply = int(message.get("is_reply", 0))
        normalized.append(
            {
                "message_idx": idx,
                "raw_text": raw_text,
                "text": fixed_text,
                "time_diff": time_diff,
                "time_bucket": quantile_bucket(time_diff, TIME_BUCKETS),
                "is_reply": is_reply,
            }
        )
    return normalized


def serialize_messages(messages: list[dict]) -> str:
    chunks: list[str] = []
    for message in messages:
        chunks.append(
            " ".join(
                [
                    f"[MSG_{message['message_idx']}]",
                    f"[REPLY_{message['is_reply']}]",
                    f"[TIME_{message['time_bucket']}]",
                    message["text"].replace("\n", " ").strip(),
                ]
            ).strip()
        )
    return " [SEP] ".join(chunks)


def joined_text(messages: list[dict]) -> str:
    return "\n".join(message["text"] for message in messages)


def last_text(messages: list[dict]) -> str:
    if not messages:
        return ""
    return messages[-1]["text"]


def build_frame(path: Path, is_train: bool) -> pd.DataFrame:
    rows: list[dict] = []
    for row in iter_jsonl(path):
        messages = normalize_messages(row["messages"])
        joined = joined_text(messages)
        rows.append(
            {
                "session_id": int(row["session_id"]),
                "messages": messages,
                "serialized_text": serialize_messages(messages),
                "text_joined": joined,
                "last_text": last_text(messages),
                "num_messages": len(messages),
                "fingerprint_group": stable_hash(joined.lower()),
                "target": int(row["target"]) if is_train else -1,
            }
        )
    return pd.DataFrame(rows)


def assign_folds(train_df: pd.DataFrame, seed: int, n_splits: int = 5) -> pd.DataFrame:
    train_df = train_df.copy()
    train_df["fold"] = -1
    train_df["stress_fold"] = -1

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, valid_idx) in enumerate(skf.split(train_df, train_df["target"])):
        train_df.loc[train_df.index[valid_idx], "fold"] = fold

    unique_groups = train_df[["fingerprint_group"]].drop_duplicates().reset_index(drop=True)
    unique_groups["group_target"] = unique_groups["fingerprint_group"].map(
        train_df.groupby("fingerprint_group")["target"].mean().round().astype(int).to_dict()
    )
    unique_groups["stress_fold"] = -1
    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = unique_groups.index.to_numpy()
    for fold, (_, valid_idx) in enumerate(
        gkf.split(dummy_x, unique_groups["group_target"], groups=unique_groups["fingerprint_group"])
    ):
        unique_groups.loc[valid_idx, "stress_fold"] = fold
    group_to_fold = dict(zip(unique_groups["fingerprint_group"], unique_groups["stress_fold"], strict=False))
    train_df["stress_fold"] = train_df["fingerprint_group"].map(group_to_fold).astype(int)
    return train_df


def prepare_data(data_dir: Path, out_dir: Path, seed: int) -> PreparedData:
    ensure_dir(out_dir)
    train_df = build_frame(data_dir / "train.jsonl", is_train=True)
    test_df = build_frame(data_dir / "test.jsonl", is_train=False)
    train_df = assign_folds(train_df, seed=seed)
    train_df.to_pickle(out_dir / "train.pkl")
    test_df.to_pickle(out_dir / "test.pkl")
    metadata = {
        "num_train": int(len(train_df)),
        "num_test": int(len(test_df)),
        "num_positive": int((train_df["target"] == 1).sum()),
        "seed": seed,
    }
    write_json(out_dir / "metadata.json", metadata)
    return PreparedData(train=train_df, test=test_df)


def load_prepared(prepared_dir: Path) -> PreparedData:
    return PreparedData(
        train=pd.read_pickle(prepared_dir / "train.pkl"),
        test=pd.read_pickle(prepared_dir / "test.pkl"),
    )
