"""Read-only quality inspection for prepared conversational SFT JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm.gpt.config import GPT_CONFIG_124M  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402


def _message_language(text: str) -> tuple[bool, bool]:
    has_devanagari = any("\u0900" <= char <= "\u097f" for char in text)
    has_latin = any("LATIN" in unicodedata.name(char, "") and char.isalpha()
                    for char in text)
    return has_devanagari, has_latin


def _normalized_response(text: str) -> str:
    chars = []
    for char in text.casefold():
        category = unicodedata.category(char)
        if category[0] in {"P", "S", "Z", "C"}:
            chars.append(" ")
        else:
            chars.append(char)
    return " ".join("".join(chars).split())


def _jsonl_records(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line), None
            except json.JSONDecodeError as exc:
                yield line_number, None, str(exc)


def inspect_dataset(data_dir: Path, sample_size: int = 30, seed: int = 42,
                    short_response_chars: int = 10) -> dict:
    tokenizer = GPT2Tokenizer()
    context_length = GPT_CONFIG_124M["context_length"]
    rng = random.Random(seed)
    sample_reservoir: list[dict] = []
    message_counts: list[int] = []
    token_lengths: list[int] = []
    users_per_conversation: list[int] = []
    assistants_per_conversation: list[int] = []
    response_counts: Counter[str] = Counter()
    normalized_response_counts: Counter[str] = Counter()
    exact_response_examples: dict[str, str] = {}
    normalized_response_examples: dict[str, str] = {}
    issues: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    split_stats: dict[str, dict] = {}
    totals = Counter()
    low_quality_examples: list[dict] = []
    sample_seen = 0

    for split in ("train", "validation"):
        path = data_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Required processed split not found: {path}")
        split_total = Counter()
        for line_number, record, parse_error in _jsonl_records(path):
            split_total["records"] += 1
            totals["conversations"] += 1
            if parse_error:
                split_total["malformed_json"] += 1
                totals["malformed_json"] += 1
                if len(low_quality_examples) < 100:
                    low_quality_examples.append({"split": split, "line": line_number,
                                                 "issue": "malformed_json", "detail": parse_error})
                continue
            messages = record.get("messages") if isinstance(record, dict) else None
            if not isinstance(messages, list) or not messages:
                issue = "missing_or_empty_messages"
                issues[issue] += 1
                split_total[issue] += 1
                if len(low_quality_examples) < 100:
                    low_quality_examples.append({"split": split, "line": line_number, "issue": issue})
                continue

            users = assistants = systems = 0
            conversation_tokens = 1  # final GPT-2 end-of-text marker
            conversation_text = []
            assistant_texts = []
            malformed = False
            conversation_issue_tags = []
            for message_index, message in enumerate(messages):
                if not isinstance(message, dict) or message.get("role") not in {"user", "assistant", "system"} or not isinstance(message.get("content"), str):
                    malformed = True
                    conversation_issue_tags.append("invalid_message_shape")
                    continue
                role, content = message["role"], message["content"]
                if not content.strip():
                    conversation_issue_tags.append("empty_message")
                if role == "user":
                    users += 1
                elif role == "assistant":
                    assistants += 1
                    assistant_texts.append(content)
                elif role == "system":
                    systems += 1
                if role in {"user", "assistant"}:
                    conversation_text.append(content)
                conversation_tokens += len(tokenizer.encode(f"{role}: "))
                conversation_tokens += len(tokenizer.encode(content))
                conversation_tokens += len(tokenizer.encode("\n"))

            if malformed:
                issues["invalid_message_shape"] += 1
            if systems:
                totals["conversations_with_system"] += 1
                split_total["conversations_with_system"] += 1
            totals["user_messages"] += users
            totals["assistant_messages"] += assistants
            users_per_conversation.append(users)
            assistants_per_conversation.append(assistants)
            message_counts.append(len(messages))
            token_lengths.append(conversation_tokens)
            split_total["valid_conversations"] += 1

            has_dev, has_latin = _message_language("\n".join(conversation_text))
            language = "mixed_devanagari_latin" if has_dev and has_latin else (
                "devanagari_script" if has_dev else "latin_script" if has_latin else "other_or_no_letters")
            language_counts[language] += 1

            if conversation_tokens > context_length:
                totals["over_context_conversations"] += 1
                split_total["over_context_conversations"] += 1

            if not assistants:
                issue = "no_assistant_response"
                issues[issue] += 1
                conversation_issue_tags.append(issue)
            for response_index, response in enumerate(assistant_texts):
                stripped = response.strip()
                if not stripped:
                    issues["empty_assistant_response"] += 1
                    conversation_issue_tags.append("empty_assistant_response")
                elif len(stripped) < short_response_chars:
                    issues["very_short_assistant_response"] += 1
                    conversation_issue_tags.append("very_short_assistant_response")
                digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
                response_counts[digest] += 1
                exact_response_examples.setdefault(digest, stripped[:300])
                normalized = _normalized_response(stripped)
                if normalized:
                    normalized_digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    normalized_response_counts[normalized_digest] += 1
                    normalized_response_examples.setdefault(normalized_digest, stripped[:300])
                if len(stripped) >= 5000:
                    issues["very_long_assistant_response"] += 1
                    conversation_issue_tags.append("very_long_assistant_response")
            compact = {"split": split, "line": line_number,
                       "id": record.get("id") if isinstance(record, dict) else None,
                       "issues": sorted(set(conversation_issue_tags)),
                       "preview": [{"role": m.get("role", "?"),
                                    "content": m.get("content", "")[:180]}
                                   for m in messages[:8] if isinstance(m, dict)]}
            if conversation_issue_tags and len(low_quality_examples) < 100:
                low_quality_examples.append(compact)

            sample_seen += 1
            sample = {"split": split, "line": line_number,
                      "id": record.get("id"), "messages": [
                          {"role": m.get("role", "?"), "content": m.get("content", "")[:180]}
                          for m in messages[:8] if isinstance(m, dict)]}
            if len(sample_reservoir) < sample_size:
                sample_reservoir.append(sample)
            elif sample_size > 0:
                chosen = rng.randrange(sample_seen)
                if chosen < sample_size:
                    sample_reservoir[chosen] = sample

            if split_total["records"] % 100000 == 0:
                print(f"Scanned {split}: {split_total['records']:,} conversations", flush=True)
        split_stats[split] = dict(split_total)

    def distribution(values: list[int]) -> dict:
        if not values:
            return {"average": None, "median": None, "maximum": None}
        ordered = sorted(values)
        middle = len(ordered) // 2
        median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        return {"average": sum(ordered) / len(ordered), "median": median, "maximum": ordered[-1]}

    repeated_exact = [(response_counts[key], exact_response_examples[key])
                      for key in response_counts if response_counts[key] > 1]
    repeated_exact.sort(reverse=True)
    normalized_repeats = [(normalized_response_counts[key], normalized_response_examples[key])
                          for key in normalized_response_counts if normalized_response_counts[key] > 1]
    normalized_repeats.sort(reverse=True)
    n_conversations = sum(split_stats[s].get("valid_conversations", 0) for s in split_stats)
    all_language_counts = {key: value for key, value in language_counts.items()}

    return {
        "dataset_dir": str(data_dir),
        "tokenizer": "existing tiktoken GPT-2 BPE",
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "model_context_length": context_length,
        "random_seed": seed,
        "conversation_count": totals["conversations"],
        "valid_conversation_count": n_conversations,
        "split_counts": split_stats,
        "message_counts": {"user": totals["user_messages"], "assistant": totals["assistant_messages"]},
        "messages_per_conversation": {
            "total": distribution(message_counts),
            "user": distribution(users_per_conversation),
            "assistant": distribution(assistants_per_conversation),
        },
        "empty_or_short_assistant_responses": {
            "empty": issues["empty_assistant_response"],
            f"shorter_than_{short_response_chars}_characters": issues["very_short_assistant_response"],
        },
        "language_proportions_by_script": {
            key: {"conversations": count, "proportion": count / n_conversations if n_conversations else 0}
            for key, count in all_language_counts.items()
        },
        "language_classification_note": "Script heuristic over user and assistant messages (system messages excluded): Devanagari and Latin presence; Latin includes English and romanized Nepali, so this is not semantic language identification.",
        "repeated_responses": {
            "exact_repeated_unique_texts": len(repeated_exact),
            "exact_repeated_response_instances_beyond_first": sum(count - 1 for count, _ in repeated_exact),
            "top_exact": [{"count": count, "response": text} for count, text in repeated_exact[:20]],
            "case_punctuation_whitespace_normalized_unique_texts": len(normalized_repeats),
            "top_near_identical_normalized": [{"count": count, "representative_response": text}
                                               for count, text in normalized_repeats[:20]],
            "near_identical_definition": "Responses matching after case-folding and replacing punctuation, symbols, spacing, and control characters with whitespace.",
        },
        "conversations_with_system_messages": {
            "count": totals["conversations_with_system"],
            "proportion": totals["conversations_with_system"] / n_conversations if n_conversations else 0,
        },
        "potential_quality_issues": {
            **dict(issues),
            "malformed_json_records": totals["malformed_json"],
            "flagged_examples_included": len(low_quality_examples),
            "examples": low_quality_examples,
        },
        "token_length": {
            "definition": "GPT-2 BPE tokens for each serialized role/content turn plus one end-of-text token.",
            **distribution(token_lengths),
            "over_model_context": totals["over_context_conversations"],
            "over_model_context_percentage": (100 * totals["over_context_conversations"] / len(token_lengths)
                                              if token_lengths else 0),
            "context_length": context_length,
        },
        "random_samples": sample_reservoir,
        "sample_count": len(sample_reservoir),
        "sample_selection": "Seeded reservoir sampling across train and validation; at most 8 messages and 180 characters per message shown.",
    }


def write_text_report(report: dict, path: Path) -> None:
    def pct(value):
        return f"{value:.2f}%"

    msg = report["messages_per_conversation"]
    tok = report["token_length"]
    lines = [
        "Nepali SFT Dataset Quality Report",
        "=" * 34,
        f"Directory: {report['dataset_dir']}",
        f"Conversations scanned: {report['conversation_count']:,}",
        f"GPT-2 tokenizer vocabulary: {report['tokenizer_vocab_size']:,}",
        f"Model context length: {report['model_context_length']:,} tokens",
        "",
        "Split counts:",
    ]
    for split, stats in report["split_counts"].items():
        lines.append(f"  {split}: {stats.get('records', 0):,} records; {stats.get('malformed_json', 0):,} malformed JSON")
    lines += ["", "Messages per conversation:"]
    for kind, stats in msg.items():
        lines.append(f"  {kind}: mean {stats['average']:.2f}, median {stats['median']}, max {stats['maximum']}")
    lines += ["", "Language proportions (Unicode script heuristic):"]
    for lang, stats in report["language_proportions_by_script"].items():
        lines.append(f"  {lang}: {stats['conversations']:,} ({pct(100 * stats['proportion'])})")
    lines += ["", "Assistant response checks:",
              f"  Empty: {report['empty_or_short_assistant_responses']['empty']:,}",
              f"  Short: {report['empty_or_short_assistant_responses']['shorter_than_10_characters']:,}",
              f"  Conversations with system messages: {report['conversations_with_system_messages']['count']:,} ({pct(100 * report['conversations_with_system_messages']['proportion'])})",
              f"  Exact repeated unique responses: {report['repeated_responses']['exact_repeated_unique_texts']:,}",
              f"  Normalized near-identical groups: {report['repeated_responses']['case_punctuation_whitespace_normalized_unique_texts']:,}",
              "", "Token lengths:",
              f"  Mean {tok['average']:.2f}, median {tok['median']}, max {tok['maximum']}",
              f"  Over {tok['context_length']} tokens: {tok['over_model_context']:,} ({tok['over_model_context_percentage']:.2f}%)",
              "", "Potential issue counts:"]
    for issue, count in report["potential_quality_issues"].items():
        if isinstance(count, int) and issue not in {"flagged_examples_included"}:
            lines.append(f"  {issue}: {count:,}")
    lines += ["", f"Random sample previews ({report['sample_count']}):"]
    for index, sample in enumerate(report["random_samples"], 1):
        lines.append(f"\n[{index}] {sample['split']} line {sample['line']} id={sample.get('id')}")
        for message in sample["messages"]:
            content = re.sub(r"\s+", " ", message["content"])
            lines.append(f"  {message['role']}: {content[:180]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--short-response-chars", type=int, default=10)
    args = parser.parse_args()
    if args.sample_size < 0 or args.short_response_chars < 1:
        parser.error("sample size must be >= 0 and short-response-chars must be >= 1")
    report = inspect_dataset(args.data_dir, args.sample_size, args.seed, args.short_response_chars)
    json_path = args.data_dir / "quality_report.json"
    text_path = args.data_dir / "quality_report.txt"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_text_report(report, text_path)
    print(f"Saved {json_path} and {text_path}")
    print(f"Conversations: {report['conversation_count']:,}; context overflow: "
          f"{report['token_length']['over_model_context']:,} "
          f"({report['token_length']['over_model_context_percentage']:.2f}%)")


if __name__ == "__main__":
    main()
