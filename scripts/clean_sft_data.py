"""Yo file le prepared SFT JSONL clean garera separate, context-safe dataset directory ma save garcha.

Source train/validation files read-only kholcha; exact duplicate conversation hataunchha.
Assistant answer frequency measure matra garcha, removal criteria ko lagi use gardaina.
Thulo conversation complete turn boundary ma matra pack huncha.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm.gpt.config import GPT_CONFIG_124M  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

VALID_ROLES = {"system", "user", "assistant"}


def conversation_fingerprint(messages: list[dict]) -> str:
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def conversation_token_length(messages: list[dict], tokenizer: GPT2Tokenizer) -> int:
    length = 1  # GPT-2 end-of-text token at the end of each training example
    for message in messages:
        length += len(tokenizer.encode(f"{message['role']}: "))
        length += len(tokenizer.encode(message["content"]))
        length += len(tokenizer.encode("\n"))
    return length


def validate_record(record: object) -> tuple[list[dict] | None, str | None]:
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        return None, "missing_messages_list"
    messages = record["messages"]
    if not messages:
        return None, "empty_conversation"
    normalized = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return None, f"invalid_message_object_at_{index}"
        role, content = message.get("role"), message.get("content")
        if role not in VALID_ROLES or not isinstance(content, str):
            return None, f"invalid_role_or_content_at_{index}"
        if not content.strip():
            return None, f"empty_message_at_{index}"
        normalized.append({"role": role, "content": content})
    if not any(message["role"] == "assistant" for message in normalized):
        return None, "no_assistant_response"
    if not any(message["role"] == "user" for message in normalized):
        return None, "no_user_message"
    return normalized, None


def _turn_units(messages: list[dict]) -> tuple[list[dict], list[list[dict]]]:
    """Return leading systems plus ordered units, each starting at a user turn."""
    prefix = []
    position = 0
    while position < len(messages) and messages[position]["role"] == "system":
        prefix.append(messages[position])
        position += 1
    units: list[list[dict]] = []
    current: list[dict] = []
    for message in messages[position:]:
        if message["role"] == "user" and current:
            units.append(current)
            current = [message]
        elif not current:
            current = [message]
        else:
            current.append(message)
    if current:
        units.append(current)
    return prefix, units


def split_at_turn_boundaries(messages: list[dict], tokenizer: GPT2Tokenizer,
                             context_length: int) -> tuple[list[list[dict]] | None, str | None]:
    """Pack whole turns under context; never truncate a message/assistant answer."""
    if conversation_token_length(messages, tokenizer) <= context_length:
        return [messages], None
    prefix, units = _turn_units(messages)
    if not units:
        return None, "no_complete_turn_units"
    chunks: list[list[dict]] = []
    current_units: list[dict] = []
    for unit in units:
        candidate_messages = prefix + current_units + unit
        if conversation_token_length(prefix + unit, tokenizer) > context_length:
            return None, "complete_turn_exceeds_context"
        if current_units and conversation_token_length(candidate_messages, tokenizer) > context_length:
            chunks.append(prefix + current_units)
            current_units = list(unit)
        else:
            current_units.extend(unit)
    if current_units:
        chunks.append(prefix + current_units)
    return chunks, None


def iter_records(path: Path):
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line), None
            except json.JSONDecodeError as exc:
                yield line_number, None, str(exc)


def _write_jsonl(stream, record: dict) -> None:
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def clean_dataset(input_dir: Path, output_dir: Path, context_length: int | None = None,
                  progress_every: int = 100000) -> dict:
    tokenizer = GPT2Tokenizer()
    context_length = context_length or GPT_CONFIG_124M["context_length"]
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    reasons = Counter()
    original_lengths: list[int] = []
    output_lengths: list[int] = []
    exact_responses: Counter[str] = Counter()
    response_examples: dict[str, str] = {}
    seen_train: set[str] = set()
    seen_validation: set[str] = set()
    retained_train: set[str] = set()
    split_stats = {}

    for split in ("train", "validation"):
        source_path = input_dir / f"{split}.jsonl"
        destination_path = output_dir / f"{split}.jsonl"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing input split: {source_path}")
        seen_current = seen_train if split == "train" else seen_validation
        with destination_path.open("w", encoding="utf-8", newline="\n") as destination:
            split_counts = Counter()
            for line_number, record, parse_error in iter_records(source_path):
                counts["source_records"] += 1
                split_counts["source_records"] += 1
                if parse_error:
                    counts["excluded_records"] += 1
                    split_counts["excluded_records"] += 1
                    reasons["malformed_json"] += 1
                    continue
                messages, invalid_reason = validate_record(record)
                if invalid_reason:
                    counts["excluded_records"] += 1
                    split_counts["excluded_records"] += 1
                    reasons[invalid_reason] += 1
                    continue
                for message in messages:
                    if message["role"] == "assistant":
                        digest = hashlib.sha256(message["content"].encode("utf-8")).hexdigest()
                        exact_responses[digest] += 1
                        response_examples.setdefault(digest, message["content"][:300])

                fingerprint = conversation_fingerprint(messages)
                if split == "validation" and fingerprint in retained_train:
                    counts["removed_duplicates"] += 1
                    counts["validation_leakage_removed"] += 1
                    split_counts["removed_duplicates"] += 1
                    reasons["validation_duplicate_of_train"] += 1
                    continue
                if fingerprint in seen_current:
                    counts["removed_duplicates"] += 1
                    split_counts["removed_duplicates"] += 1
                    reasons[f"duplicate_within_{split}"] += 1
                    continue
                seen_current.add(fingerprint)
                counts["unique_source_conversations"] += 1
                split_counts["unique_source_conversations"] += 1

                length = conversation_token_length(messages, tokenizer)
                original_lengths.append(length)
                if length > context_length:
                    counts["over_context_source_conversations"] += 1
                    split_counts["over_context_source_conversations"] += 1
                chunks, split_reason = split_at_turn_boundaries(messages, tokenizer, context_length)
                if split_reason:
                    counts["excluded_records"] += 1
                    split_counts["excluded_records"] += 1
                    reasons[split_reason] += 1
                    continue

                if split == "train":
                    retained_train.add(fingerprint)

                source_id = record.get("id") if isinstance(record, dict) else None
                if len(chunks) > 1:
                    counts["split_source_conversations"] += 1
                    split_counts["split_source_conversations"] += 1
                    counts["additional_chunks"] += len(chunks) - 1
                else:
                    counts["retained_source_conversations"] += 1
                    split_counts["retained_source_conversations"] += 1

                for chunk_index, chunk in enumerate(chunks):
                    output_record = {"messages": chunk}
                    if source_id is not None:
                        output_record["id"] = source_id
                    if len(chunks) > 1:
                        output_record["source_id"] = source_id
                        output_record["chunk_index"] = chunk_index
                        output_record["chunk_count"] = len(chunks)
                    _write_jsonl(destination, output_record)
                    output_length = conversation_token_length(chunk, tokenizer)
                    output_lengths.append(output_length)
                    counts["output_conversations"] += 1
                    split_counts["output_conversations"] += 1

                if progress_every and split_counts["source_records"] % progress_every == 0:
                    print(f"Cleaned {split}: {split_counts['source_records']:,} records", flush=True)
            split_stats[split] = dict(split_counts)

    repeated = sorted(((count, response_examples[key]) for key, count in exact_responses.items()
                       if count > 1), reverse=True)

    def length_stats(values: list[int]) -> dict:
        if not values:
            return {"count": 0, "average": None, "median": None, "maximum": None}
        return {"count": len(values), "average": sum(values) / len(values),
                "median": median(values), "maximum": max(values)}

    # Every retained source fingerprint is assigned to at most one split.
    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "tokenizer": "existing tiktoken GPT-2 BPE",
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "context_length": context_length,
        "source_records": counts["source_records"],
        "retained_source_conversations": counts["retained_source_conversations"],
        "split_source_conversations": counts["split_source_conversations"],
        "additional_chunks_created": counts["additional_chunks"],
        "output_conversations": counts["output_conversations"],
        "removed_duplicates": counts["removed_duplicates"],
        "validation_leakage_duplicates_removed": counts["validation_leakage_removed"],
        "excluded_records": counts["excluded_records"],
        "exclusion_reasons": dict(reasons),
        "split_stats": split_stats,
        "exact_assistant_response_repetition": {
            "unique_repeated_response_texts": len(repeated),
            "repeated_instances_beyond_first": sum(count - 1 for count, _ in repeated),
            "top_20": [{"count": count, "response": text} for count, text in repeated[:20]],
            "used_for_removal": False,
        },
        "source_token_lengths": length_stats(original_lengths),
        "output_token_lengths": length_stats(output_lengths),
        "validation_leakage_check": not (retained_train & seen_validation),
        "split_policy": "Train duplicates are deduplicated in first-seen order. Exact copies in validation of retained train conversations are removed; remaining validation duplicates are deduplicated within validation.",
        "long_conversation_policy": "Pack complete user-turn groups up to the existing 1024-token context. Leading system messages are repeated as context per chunk. A complete turn that cannot fit causes the whole source conversation to be excluded; no response is truncated.",
        "outputs": {"train": str(output_dir / "train.jsonl"),
                    "validation": str(output_dir / "validation.jsonl")},
    }
    (output_dir / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_text_report(report, output_dir / "cleaning_report.txt")
    return report


def write_text_report(report: dict, path: Path) -> None:
    lines = [
        "SFT Dataset Cleaning Report", "=" * 27,
        f"Input: {report['input_dir']}", f"Output: {report['output_dir']}",
        f"Source records: {report['source_records']:,}",
        f"Retained unsplit conversations: {report['retained_source_conversations']:,}",
        f"Split source conversations: {report['split_source_conversations']:,}",
        f"Additional chunks created: {report['additional_chunks_created']:,}",
        f"Output conversations: {report['output_conversations']:,}",
        f"Removed duplicates: {report['removed_duplicates']:,}",
        f"  Validation leakage duplicates: {report['validation_leakage_duplicates_removed']:,}",
        f"Excluded: {report['excluded_records']:,}", "Exclusion reasons:",
    ]
    lines.extend(f"  {reason}: {count:,}" for reason, count in report["exclusion_reasons"].items())
    lines += ["", "Per split:"]
    for split, values in report["split_stats"].items():
        lines.append(f"  {split}: " + ", ".join(f"{key}={value:,}" for key, value in values.items()))
    repetition = report["exact_assistant_response_repetition"]
    lines += ["", "Repeated assistant responses (measured, not removed):",
              f"  Repeated unique response texts: {repetition['unique_repeated_response_texts']:,}",
              f"  Repeated instances beyond first: {repetition['repeated_instances_beyond_first']:,}",
              "  Frequent-answer counts did not cause example removal.", "", "Token lengths (GPT-2 BPE):"]
    for key in ("source_token_lengths", "output_token_lengths"):
        stats = report[key]
        lines.append(f"  {key}: count={stats['count']:,}, mean={stats['average']}, median={stats['median']}, max={stats['maximum']}")
    lines += ["", f"Validation leakage check: {report['validation_leakage_check']}",
              report["long_conversation_policy"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_clean"))
    parser.add_argument("--context-length", type=int, default=GPT_CONFIG_124M["context_length"])
    parser.add_argument("--progress-every", type=int, default=100000)
    args = parser.parse_args()
    if args.context_length < 2 or args.progress_every < 0:
        parser.error("context length must be >= 2 and progress interval must be >= 0")
    report = clean_dataset(args.input_dir, args.output_dir, args.context_length,
                           args.progress_every)
    print(json.dumps({key: report[key] for key in (
        "source_records", "retained_source_conversations", "split_source_conversations",
        "removed_duplicates", "excluded_records", "output_conversations",
        "validation_leakage_check")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
