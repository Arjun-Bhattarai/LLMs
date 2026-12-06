"""Utilities for preparing conversational examples for future GPT-2 SFT.

This module deliberately keeps conversational preprocessing separate from the
plain-text WikiText dataset and introduces no new tokenizer tokens.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import torch
from torch.utils.data import Dataset

from llm.preprocessing.bpe import GPT2Tokenizer


ROLE_MAP = {"system": "system", "human": "user", "gpt": "assistant"}
DEFAULT_DATASET_PATH = Path("data/merged_dataset.jsonl")
DEFAULT_MAX_SEQUENCE_LENGTH = 1024
DEFAULT_VALIDATION_SPLIT = 0.02
DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class Conversation:
    messages: list[dict[str, str]]
    source_id: str | None = None

    def to_dict(self) -> dict:
        result = {"messages": self.messages}
        if self.source_id is not None:
            result["id"] = self.source_id
        return result


def parse_record(record: dict) -> Conversation:
    """Normalize one source record, preserving all supported turns/order."""
    turns = record.get("conversations")
    if not isinstance(turns, list) or not turns:
        raise ValueError("'conversations' must be a non-empty list")
    messages: list[dict[str, str]] = []
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"conversation turn {index} must be an object")
        role = ROLE_MAP.get(str(turn.get("from", "")).strip().lower())
        value = turn.get("value")
        if role is None:
            raise ValueError(f"unsupported speaker at turn {index}: {turn.get('from')!r}")
        if not isinstance(value, str):
            raise ValueError(f"turn {index} value must be a string")
        content = value.strip()
        if not content:
            continue
        messages.append({"role": role, "content": content})
    if not messages or not any(m["role"] == "assistant" for m in messages):
        raise ValueError("conversation has no non-empty assistant response")
    source_id = record.get("id")
    return Conversation(messages, str(source_id) if source_id is not None else None)


def iter_jsonl(path: str | Path) -> Iterator[tuple[int, dict]]:
    """Yield parsed JSON objects with line numbers, decoding strictly as UTF-8."""
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                yield line_number, {"__parse_error__": str(exc)}


def conversation_key(conversation: Conversation) -> str:
    canonical = json.dumps(conversation.messages, ensure_ascii=False,
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split_conversations(conversations: list[Conversation], validation_split: float,
                        seed: int) -> tuple[list[Conversation], list[Conversation]]:
    """Reproducibly split unique conversations; duplicates must be removed first."""
    if not 0 <= validation_split < 1:
        raise ValueError("validation_split must be in [0, 1)")
    ordered = list(conversations)
    random.Random(seed).shuffle(ordered)
    if validation_split == 0 or len(ordered) < 2:
        return ordered, []
    validation_count = min(len(ordered) - 1,
                           max(1, round(len(ordered) * validation_split)))
    return ordered[validation_count:], ordered[:validation_count]


class SFTConversationDataset(Dataset):
    """Tokenize conversations and prepare causal labels masked to assistant text.

    The role markers are ordinary text (no vocabulary changes). Labels are -100
    on all context/role-marker tokens and on padding. Assistant content tokens
    are supervised; a final GPT-2 end-of-text token closes the conversation.
    """

    def __init__(self, conversations: Iterable[Conversation | dict], tokenizer=None,
                 max_length: int = DEFAULT_MAX_SEQUENCE_LENGTH):
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        self.tokenizer = tokenizer or GPT2Tokenizer()
        self.max_length = max_length
        self.examples = []
        for item in conversations:
            conv = item if isinstance(item, Conversation) else Conversation(item["messages"], item.get("id"))
            self.examples.append(self._encode(conv))

    def _encode(self, conversation: Conversation) -> dict[str, torch.Tensor]:
        token_ids: list[int] = []
        labels: list[int] = []
        for message in conversation.messages:
            prefix = f"{message['role']}: "
            prefix_ids = self.tokenizer.encode(prefix)
            content_ids = self.tokenizer.encode(message["content"])
            suffix_ids = self.tokenizer.encode("\n")
            token_ids.extend(prefix_ids + content_ids + suffix_ids)
            if message["role"] == "assistant":
                labels.extend([-100] * len(prefix_ids) + content_ids + [-100] * len(suffix_ids))
            else:
                labels.extend([-100] * (len(prefix_ids) + len(content_ids) + len(suffix_ids)))
        eot_id = self.tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
        token_ids.append(eot_id)
        labels.append(eot_id if conversation.messages[-1]["role"] == "assistant" else -100)
        token_ids = token_ids[:self.max_length]
        labels = labels[:self.max_length]
        if not any(label != -100 for label in labels):
            raise ValueError("assistant text is truncated by max_length")
        return {"input_ids": torch.tensor(token_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_sft_batch(examples: list[dict[str, torch.Tensor]], pad_id: int = 50256):
    """Right-pad examples and mask padded labels for ordinary causal loss."""
    width = max(item["input_ids"].numel() for item in examples)
    input_ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
    for row, item in enumerate(examples):
        size = item["input_ids"].numel()
        input_ids[row, :size] = item["input_ids"]
        labels[row, :size] = item["labels"]
        attention_mask[row, :size] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
