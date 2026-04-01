from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd


TRAILING_CONTINUATION_TOKENS = {
    "а",
    "и",
    "или",
    "но",
    "да",
    "чтобы",
    "если",
    "когда",
    "потому",
    "короче",
    "типа",
    "блин",
    "ладно",
}

TERMINAL_PUNCTUATION = ".!?"
CONTINUATION_PUNCTUATION = ",:;…-"
LENGTH_BUCKETS = [0, 2, 4, 8, 16, 32, 64, 128, 256]


def safe_ratio(a: float, b: float) -> float:
    if abs(b) < 1e-9:
        return 0.0
    return a / b


def ending_token(text: str) -> str:
    tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    return tokens[-1] if tokens else ""


def count_pattern(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.UNICODE))


def unmatched_balance(text: str, left: str, right: str) -> int:
    return max(text.count(left) - text.count(right), 0)


def bucketize_length(value: int) -> str:
    for idx, edge in enumerate(LENGTH_BUCKETS):
        if value <= edge:
            return f"len_{idx}"
    return f"len_{len(LENGTH_BUCKETS)}"


def token_list(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def message_stats(messages: list[dict]) -> dict[str, float]:
    texts = [message["text"] for message in messages]
    time_diffs = np.array([float(message["time_diff"]) for message in messages], dtype=float)
    reply_flags = np.array([int(message["is_reply"]) for message in messages], dtype=float)
    lengths = np.array([len(text) for text in texts], dtype=float)
    word_lengths = np.array([len(re.findall(r"\w+", text, flags=re.UNICODE)) for text in texts], dtype=float)
    last = texts[-1] if texts else ""
    prev = texts[-2] if len(texts) > 1 else ""
    last_td = float(time_diffs[-1]) if len(time_diffs) else 0.0
    prev_td = float(time_diffs[-2]) if len(time_diffs) > 1 else 0.0
    token = ending_token(last)
    stripped = last.rstrip()
    suffix_counts = Counter(stripped[-2:].lower() if len(stripped) >= 2 else stripped.lower())

    return {
        "num_messages": float(len(messages)),
        "len_total": float(lengths.sum()),
        "len_mean": float(lengths.mean()) if len(lengths) else 0.0,
        "len_std": float(lengths.std()) if len(lengths) else 0.0,
        "len_last": float(lengths[-1]) if len(lengths) else 0.0,
        "len_prev": float(lengths[-2]) if len(lengths) > 1 else 0.0,
        "len_last_delta": float(lengths[-1] - lengths[-2]) if len(lengths) > 1 else 0.0,
        "words_total": float(word_lengths.sum()),
        "words_last": float(word_lengths[-1]) if len(word_lengths) else 0.0,
        "time_last": last_td,
        "time_prev": prev_td,
        "time_mean": float(time_diffs.mean()) if len(time_diffs) else 0.0,
        "time_max": float(time_diffs.max()) if len(time_diffs) else 0.0,
        "time_std": float(time_diffs.std()) if len(time_diffs) else 0.0,
        "time_last_ratio": safe_ratio(last_td, prev_td),
        "reply_sum": float(reply_flags.sum()),
        "reply_last": float(reply_flags[-1]) if len(reply_flags) else 0.0,
        "reply_any": float(reply_flags.max()) if len(reply_flags) else 0.0,
        "ends_terminal_punct": float(bool(stripped) and stripped[-1] in TERMINAL_PUNCTUATION),
        "ends_continuation_punct": float(bool(stripped) and stripped[-1] in CONTINUATION_PUNCTUATION),
        "ends_ellipsis": float(stripped.endswith("...") or stripped.endswith("…")),
        "ends_question": float(stripped.endswith("?")),
        "ends_exclaim": float(stripped.endswith("!")),
        "has_url_last": float("http://" in last or "https://" in last or "t.me/" in last),
        "digits_last": float(count_pattern(last, r"\d")),
        "emoji_like_last": float(count_pattern(last, r"[^\w\s,.;:!?\"'()\[\]{}<>/-]")),
        "uppercase_ratio_last": safe_ratio(sum(1 for ch in last if ch.isupper()), max(len(last), 1)),
        "newline_count_last": float(last.count("\n")),
        "comma_count_last": float(last.count(",")),
        "colon_count_last": float(last.count(":")),
        "question_count_last": float(last.count("?")),
        "exclaim_count_last": float(last.count("!")),
        "quote_unmatched_last": float(unmatched_balance(last, '"', '"') + unmatched_balance(last, "«", "»")),
        "paren_unmatched_last": float(unmatched_balance(last, "(", ")")),
        "bracket_unmatched_last": float(unmatched_balance(last, "[", "]")),
        "continuation_token_last": float(token in TRAILING_CONTINUATION_TOKENS),
        "same_last_prev_prefix": float(last[:16].lower() == prev[:16].lower() and bool(last and prev)),
        "suffix_repeat_last": float(max(suffix_counts.values(), default=0)),
    }


def extract_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        stats = message_stats(row["messages"])
        stats["session_id"] = int(row["session_id"])
        records.append(stats)
    feature_df = pd.DataFrame.from_records(records).set_index("session_id")
    feature_df = feature_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return feature_df


def extract_catboost_frame(df: pd.DataFrame) -> pd.DataFrame:
    numeric = extract_feature_frame(df).reset_index()
    rows = []
    for _, row in df.iterrows():
        messages = row["messages"]
        last_message = messages[-1] if messages else {"time_bucket": "td_0", "is_reply": 0}
        prev_message = messages[-2] if len(messages) > 1 else {"text": "", "time_bucket": "td_0", "is_reply": 0}
        first_message = messages[0] if messages else {"text": "", "time_bucket": "td_0", "is_reply": 0}
        tokens = token_list(row["text_joined"])
        last_tokens = token_list(row["last_text"])
        prev_tokens = token_list(prev_message["text"])
        first_tokens = token_list(first_message["text"])
        history_text = " ".join(message["text"] for message in messages[:-1]).strip()
        tail2_text = " [SEP] ".join(message["text"] for message in messages[-2:]).strip()
        time_seq = "__".join(message["time_bucket"] for message in messages)
        reply_seq = "__".join(str(int(message["is_reply"])) for message in messages)
        len_seq = "__".join(bucketize_length(len(message["text"])) for message in messages)
        last_text = row["last_text"].rstrip()
        rows.append(
            {
                "session_id": int(row["session_id"]),
                "text_joined_cb": row["text_joined"],
                "last_text_cb": row["last_text"],
                "prev_text_cb": prev_message["text"],
                "first_text_cb": first_message["text"],
                "history_text_cb": history_text,
                "tail2_text_cb": tail2_text,
                "last_token_cb": last_tokens[-1] if last_tokens else "",
                "prev_last_token_cb": prev_tokens[-1] if prev_tokens else "",
                "first_token_cb": first_tokens[0] if first_tokens else "",
                "last_bigram_cb": " ".join(last_tokens[-2:]) if len(last_tokens) >= 2 else (last_tokens[-1] if last_tokens else ""),
                "final_char_cb": last_text[-1:] if last_text else "",
                "final_bigram_cb": last_text[-2:] if len(last_text) >= 2 else last_text,
                "num_messages_cb": str(int(row["num_messages"])),
                "last_time_bucket_cb": last_message["time_bucket"],
                "prev_time_bucket_cb": prev_message["time_bucket"],
                "time_seq_cb": time_seq,
                "len_seq_cb": len_seq,
                "reply_seq_cb": reply_seq,
                "reply_last_cb": str(int(last_message["is_reply"])),
                "reply_sum_cb": str(int(sum(message["is_reply"] for message in messages))),
                "conversation_prefix_cb": " ".join(tokens[:4]) if tokens else "",
                "conversation_suffix_cb": " ".join(tokens[-4:]) if tokens else "",
                "last_len_bucket_cb": bucketize_length(len(last_message["text"])),
                "prev_len_bucket_cb": bucketize_length(len(prev_message["text"])),
                "last_prev_token_combo_cb": f"{prev_tokens[-1] if prev_tokens else ''}__{last_tokens[-1] if last_tokens else ''}",
                "last_prev_time_combo_cb": f"{prev_message['time_bucket']}__{last_message['time_bucket']}",
                "last_prev_reply_combo_cb": f"{int(prev_message['is_reply'])}__{int(last_message['is_reply'])}",
            }
        )
    extra = pd.DataFrame.from_records(rows)
    feature_df = numeric.merge(extra, on="session_id", how="left").set_index("session_id")
    return feature_df
