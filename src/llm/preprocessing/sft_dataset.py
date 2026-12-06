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

from llm.gpt.config import GPT_CONFIG_124M
from llm.preprocessing.bpe import GPT2Tokenizer


ROLE_MAP = {"system": "system", "human": "user", "gpt": "assistant"}
DEFAULT_DATASET_PATH = Path("data/merged_dataset.jsonl")
DEFAULT_MAX_SEQUENCE_LENGTH = GPT_CONFIG_124M["context_length"]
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
    """Serialize conversations with assistant-only, unshifted token labels.

    ``labels`` aligns with ``input_ids``: assistant content and the final EOT
    token contain their token IDs; system/user text, role prefixes, newlines,
    and all other positions contain ``-100``. :class:`SFTBatchAdapter` performs
    the single causal shift when it forms model inputs and targets.

    Oversized conversations are split only between complete user turns. A
    single turn that cannot fit is rejected rather than truncated.
    """

    def __init__(self, conversations: Iterable[Conversation | dict], tokenizer=None,
                 max_length: int = DEFAULT_MAX_SEQUENCE_LENGTH):
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        if max_length > DEFAULT_MAX_SEQUENCE_LENGTH:
            raise ValueError(
                f"max_length {max_length} exceeds the GPT-2 context limit "
                f"({DEFAULT_MAX_SEQUENCE_LENGTH})"
            )
        self.tokenizer = tokenizer or GPT2Tokenizer()
        self.max_length = max_length
        self.examples = []
        for item in conversations:
            conv = self._normalize_conversation(item)
            self.examples.extend(self._encode_conversation(conv))

    @staticmethod
    def _normalize_conversation(item: Conversation | dict) -> Conversation:
        if isinstance(item, Conversation):
            messages, source_id = item.messages, item.source_id
        elif isinstance(item, dict):
            messages, source_id = item.get("messages"), item.get("id")
        else:
            raise ValueError("each SFT example must be a Conversation or object")
        if not isinstance(messages, list) or not messages:
            raise ValueError("conversation messages must be a non-empty list")
        normalized = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(f"message {index} must be an object")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"message {index} has unsupported role {role!r}")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"message {index} must contain non-empty text")
            normalized.append({"role": role, "content": content})
        if not any(message["role"] == "user" for message in normalized):
            raise ValueError("conversation has no user message")
        if not any(message["role"] == "assistant" for message in normalized):
            raise ValueError("conversation has no assistant response")
        return Conversation(normalized, str(source_id) if source_id is not None else None)

    def _encode_messages(self, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
        token_ids: list[int] = []
        labels: list[int] = []
        for message in messages:
            prefix_ids = self.tokenizer.encode(f"{message['role']}: ")
            content_ids = self.tokenizer.encode(message["content"])
            suffix_ids = self.tokenizer.encode("\n")
            token_ids.extend(prefix_ids + content_ids + suffix_ids)
            if message["role"] == "assistant":
                labels.extend([-100] * len(prefix_ids) + content_ids + [-100] * len(suffix_ids))
            else:
                labels.extend([-100] * (len(prefix_ids) + len(content_ids) + len(suffix_ids)))
        return token_ids, labels

    @staticmethod
    def _turn_units(messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[list[dict[str, str]]]]:
        prefix = []
        index = 0
        while index < len(messages) and messages[index]["role"] == "system":
            prefix.append(messages[index])
            index += 1
        if index == len(messages) or messages[index]["role"] != "user":
            raise ValueError("conversation must begin with a user turn after system messages")
        units: list[list[dict[str, str]]] = []
        current: list[dict[str, str]] = []
        for message in messages[index:]:
            if message["role"] == "user" and current:
                if current[-1]["role"] != "assistant":
                    raise ValueError("cannot split after an unanswered user turn")
                units.append(current)
                current = [message]
            else:
                current.append(message)
        if current:
            if current[-1]["role"] != "assistant":
                raise ValueError("conversation ends without an assistant response")
            units.append(current)
        return prefix, units

    def _encode_conversation(self, conversation: Conversation) -> list[dict[str, torch.Tensor]]:
        eot_id = self.tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
        full_ids, full_labels = self._encode_messages(conversation.messages)
        if len(full_ids) + 1 <= self.max_length:
            # Only supervise the closing EOT when the conversation ends on an assistant turn.
            eot_label = eot_id if conversation.messages[-1]["role"] == "assistant" else -100
            return [{
                "input_ids": torch.tensor(full_ids + [eot_id], dtype=torch.long),
                "labels": torch.tensor(full_labels + [eot_label], dtype=torch.long),
                "source_id": conversation.source_id,
            }]

        prefix, units = self._turn_units(conversation.messages)
        prefix_ids, prefix_labels = self._encode_messages(prefix)
        encoded_units = [self._encode_messages(unit) for unit in units]

        chunks: list[tuple[list[int], list[int]]] = []
        current_ids, current_labels = list(prefix_ids), list(prefix_labels)
        current_has_turn = False
        for unit_ids, unit_labels in encoded_units:
            if len(prefix_ids) + len(unit_ids) + 1 > self.max_length:
                raise ValueError(
                    f"conversation {conversation.source_id!r} has a complete turn "
                    f"that exceeds the {self.max_length}-token limit; no text was truncated"
                )
            if current_has_turn and len(current_ids) + len(unit_ids) + 1 > self.max_length:
                chunks.append((current_ids + [eot_id], current_labels + [eot_id]))
                current_ids, current_labels = list(prefix_ids), list(prefix_labels)
                current_has_turn = False
            current_ids.extend(unit_ids)
            current_labels.extend(unit_labels)
            current_has_turn = True
        if current_has_turn:
            chunks.append((current_ids + [eot_id], current_labels + [eot_id]))

        output = []
        for token_ids, labels in chunks:
            if len(token_ids) > self.max_length:
                raise RuntimeError("internal SFT packing error exceeded the context limit")
            output.append({"input_ids": torch.tensor(token_ids, dtype=torch.long),
                           "labels": torch.tensor(labels, dtype=torch.long),
                           "source_id": conversation.source_id})
        return output

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        tokenizer=None,
        max_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
        max_examples: int | None = None,
    ) -> "SFTConversationDataset":
        """Load conversations from a UTF-8 JSONL file into an SFT dataset."""
        if max_examples is not None and max_examples < 1:
            raise ValueError("max_examples must be >= 1 when provided")
        records = []
        for line_number, record in iter_jsonl(path):
            if "__parse_error__" in record:
                raise ValueError(
                    f"Invalid JSON at line {line_number} in {path}: {record['__parse_error__']}"
                )
            records.append(parse_record(record) if "conversations" in record else record)
            if max_examples is not None and len(records) >= max_examples:
                break
        return cls(records, tokenizer=tokenizer, max_length=max_length)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class SFTBatchAdapter:
    """Pad aligned dataset rows and apply the causal next-token shift once.

    For serialized tokens ``x[0..L-1]``, model inputs are ``x[:-1]`` and
    targets are the aligned assistant-only labels ``labels[1:]``. The model
    forward pass and SFT loss consume these aligned tensors without shifting.
    """

    def __init__(self, pad_id: int = 50256, context_length: int = DEFAULT_MAX_SEQUENCE_LENGTH):
        if context_length < 2 or context_length > DEFAULT_MAX_SEQUENCE_LENGTH:
            raise ValueError(f"context_length must be in [2, {DEFAULT_MAX_SEQUENCE_LENGTH}]")
        self.pad_id = pad_id
        self.context_length = context_length

    def __call__(self, examples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("cannot collate an empty SFT batch")
        lengths = [item["input_ids"].numel() for item in examples]
        if any(length < 2 for length in lengths):
            raise ValueError("each SFT example must contain at least two serialized tokens")
        if any(length > self.context_length for length in lengths):
            raise ValueError("an SFT example exceeds the configured context length; refusing truncation")
        width = max(lengths)
        full_ids = torch.full((len(examples), width), self.pad_id, dtype=torch.long)
        full_labels = torch.full((len(examples), width), -100, dtype=torch.long)
        full_attention = torch.zeros((len(examples), width), dtype=torch.bool)
        for row, item in enumerate(examples):
            ids, labels = item["input_ids"], item["labels"]
            if ids.ndim != 1 or labels.ndim != 1 or ids.numel() != labels.numel():
                raise ValueError("each example needs one-dimensional, aligned input_ids and labels")
            size = ids.numel()
            full_ids[row, :size] = ids
            full_labels[row, :size] = labels
            full_attention[row, :size] = True

        input_ids = full_ids[:, :-1].contiguous()
        labels = full_labels[:, 1:].contiguous()
        # An input position is valid only when both it and its next-token target
        # belong to the unpadded example.
        attention_mask = (full_attention[:, :-1] & full_attention[:, 1:]).contiguous()
        target_is_real = full_attention[:, 1:]
        labels.masked_fill_(~target_is_real, -100)
        if not torch.any(labels.ne(-100)):
            raise ValueError("batch contains no assistant target tokens")
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def collate_sft_batch(examples: list[dict[str, torch.Tensor]], pad_id: int = 50256):
    """Compatibility function that applies :class:`SFTBatchAdapter`."""
    return SFTBatchAdapter(pad_id=pad_id)(examples)
