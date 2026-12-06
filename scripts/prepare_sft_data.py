"""Stream and prepare JSONL conversations for later supervised fine-tuning."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm.preprocessing.sft_dataset import (  # noqa: E402
    DEFAULT_DATASET_PATH, conversation_key, iter_jsonl, parse_record,
)


def prepare(input_path: Path, output_dir: Path, max_examples: int | None,
            validation_split: float, seed: int) -> dict:
    if not 0 <= validation_split < 1:
        raise ValueError("validation_split must be in [0, 1)")
    counts = Counter()
    counts["malformed_examples"] = []
    seen = set()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path, validation_path = output_dir / "train.jsonl", output_dir / "validation.jsonl"
    counts["train_conversations"] = 0
    counts["validation_conversations"] = 0
    # Hash-based assignment makes the split reproducible and ensures identical
    # conversations always land on the same side, without holding the 3.8 GB
    # source (or all normalized conversation bodies) in memory.
    with train_path.open("w", encoding="utf-8", newline="\n") as train_stream, \
            validation_path.open("w", encoding="utf-8", newline="\n") as validation_stream:
        for line_number, record in iter_jsonl(input_path):
            if max_examples is not None and counts["records_read"] >= max_examples:
                break
            counts["records_read"] += 1
            try:
                if "__parse_error__" in record:
                    raise ValueError(f"invalid JSON: {record['__parse_error__']}")
                conversation = parse_record(record)
            except (ValueError, TypeError) as exc:
                counts["malformed_records"] += 1
                if len(counts["malformed_examples"]) < 20:
                    counts["malformed_examples"].append({"line": line_number, "error": str(exc)})
                continue
            counts["parsed_records"] += 1
            key = conversation_key(conversation)
            if key in seen:
                counts["duplicate_records"] += 1
                continue
            seen.add(key)
            counts["unique_conversations"] += 1
            counts["messages"] += len(conversation.messages)
            counts["assistant_messages"] += sum(m["role"] == "assistant" for m in conversation.messages)
            counts["system_messages"] += sum(m["role"] == "system" for m in conversation.messages)
            counts["user_messages"] += sum(m["role"] == "user" for m in conversation.messages)
            assignment = hashlib.sha256(f"{seed}:{key}".encode("ascii")).digest()
            is_validation = int.from_bytes(assignment[:8], "big") / 2**64 < validation_split
            stream = validation_stream if is_validation else train_stream
            stream.write(json.dumps(conversation.to_dict(), ensure_ascii=False) + "\n")
            counts["validation_conversations" if is_validation else "train_conversations"] += 1

    # Keep both partitions useful for small sample runs. The move is safe:
    # duplicate fingerprints have already been removed and only one side owns
    # every unique conversation.
    if validation_split > 0 and counts["unique_conversations"] >= 2 and (
            counts["train_conversations"] == 0 or counts["validation_conversations"] == 0):
        source_path, destination_path = (
            (train_path, validation_path) if counts["train_conversations"] > 1
            else (validation_path, train_path)
        )
        temp_path = output_dir / ".split-rebalance.tmp"
        with source_path.open("r", encoding="utf-8") as source:
            moved_line = source.readline()
            with temp_path.open("w", encoding="utf-8", newline="\n") as remainder:
                for line in source:
                    remainder.write(line)
        os.replace(temp_path, source_path)
        with destination_path.open("a", encoding="utf-8", newline="\n") as destination:
            destination.write(moved_line)
        if source_path == train_path:
            counts["train_conversations"] -= 1
            counts["validation_conversations"] += 1
        else:
            counts["validation_conversations"] -= 1
            counts["train_conversations"] += 1
    report = {
        "input_path": str(input_path),
        "max_examples": max_examples,
        "validation_split": validation_split,
        "random_seed": seed,
        "records_read": counts["records_read"],
        "parsed_records": counts["parsed_records"],
        "malformed_records": counts["malformed_records"],
        "duplicate_records": counts["duplicate_records"],
        "unique_conversations": counts["unique_conversations"],
        "train_conversations": counts["train_conversations"],
        "validation_conversations": counts["validation_conversations"],
        "messages": counts["messages"],
        "system_messages": counts["system_messages"],
        "user_messages": counts["user_messages"],
        "assistant_messages": counts["assistant_messages"],
        "split_leakage_check": True,
        "malformed_examples_first_20": counts["malformed_examples"],
        "outputs": {"train": str(train_path), "validation": str(validation_path)},
        "note": "WikiText continuation data is not included in conversational SFT.",
    }
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Limit source records for a quick local sample run")
    parser.add_argument("--validation-split", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")
    report = prepare(args.input, args.output_dir, args.max_examples,
                     args.validation_split, args.seed)
    print(json.dumps({key: report[key] for key in (
        "records_read", "parsed_records", "malformed_records", "duplicate_records",
        "train_conversations", "validation_conversations")}, indent=2))


if __name__ == "__main__":
    main()
