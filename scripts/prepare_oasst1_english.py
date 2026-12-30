"""Prepare English OASST1 root-to-leaf paths for the project's GPT-2 SFT data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from clean_sft_data import conversation_fingerprint, conversation_token_length, split_at_turn_boundaries  # noqa: E402
from llm.gpt.config import GPT_CONFIG_124M  # noqa: E402
from llm.preprocessing.bpe import GPT2Tokenizer  # noqa: E402

SOURCE_URL = "https://huggingface.co/datasets/OpenAssistant/oasst1"
LICENSE = "Apache-2.0 (as stated by the OpenAssistant/oasst1 Hugging Face dataset card)"
DEFAULT_MESSAGES = "data/oasst1_raw/2023-04-12_oasst_all.messages.jsonl.gz"
DEFAULT_TREES = "data/oasst1_raw/2023-04-12_oasst_all.trees.jsonl.gz"
DEFAULT_NEPALI = "data/sft_clean"
DEFAULT_OUTPUT = "data/oasst1_english"


class LiteralSafeTokenizer:
    """Existing GPT-2 BPE that treats reserved-token spellings as source text."""

    def __init__(self):
        self.base = GPT2Tokenizer()
        self.literal_special_text_encounters = 0

    @property
    def vocab_size(self):
        return self.base.vocab_size

    def encode(self, text: str, allowed_special=None):
        allowed_special = set() if allowed_special is None else allowed_special
        try:
            return self.base.encode(text, allowed_special=allowed_special)
        except ValueError as exc:
            if "disallowed special token" not in str(exc):
                raise
            self.literal_special_text_encounters += 1
            # Use the same tiktoken encoding with no text treated as a special
            # token. This preserves literal source text and leaves IDs unchanged.
            return self.base.tokenizer.encode(text, allowed_special=allowed_special,
                                               disallowed_special=())


def iter_gzip_jsonl(path: str | Path, stats: Counter | None = None):
    """Read UTF-8 compressed JSONL and yield line, object, parse error."""
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line), None
            except json.JSONDecodeError as exc:
                if stats is not None:
                    stats["malformed_json_records"] += 1
                yield line_number, None, str(exc)


def load_message_index(path: str | Path, report: Counter) -> dict[str, dict]:
    """Index flat message rows; flat rows are authoritative for metadata/text."""
    records: dict[str, dict] = {}
    for line_number, record, error in iter_gzip_jsonl(path, report):
        report["source_message_records"] += 1
        if error:
            continue
        if not isinstance(record, dict) or not isinstance(record.get("message_id"), str):
            report["malformed_message_records"] += 1
            continue
        message_id = record["message_id"]
        if message_id in records:
            report["duplicate_message_ids"] += 1
            continue
        records[message_id] = record
        report[f"source_message_lang:{record.get('lang') or 'MISSING'}"] += 1
    return records


def reconstruct_tree_paths(tree: dict, message_index: dict[str, dict],
                           report: Counter) -> list[list[dict]]:
    """Yo function le nested replies bata valid root-to-leaf path reconstruct garcha.

    Nested tree le branch order/structure dincha; node lai flat message row sanga ID bata join garcha.
    Flat text ra metadata authoritative huncha. Invalid branch count garera exclude garcha, valid sibling chodidaina.
    """
    tree_id = tree.get("message_tree_id") if isinstance(tree, dict) else None
    root = tree.get("prompt") if isinstance(tree, dict) else None
    if not isinstance(tree_id, str) or not isinstance(root, dict):
        report["invalid_tree_records"] += 1
        report["invalid_path:invalid_tree_root"] += 1
        return []
    if root.get("message_id") != tree_id:
        report["invalid_path:root_id_mismatch"] += 1
        return []

    paths: list[list[dict]] = []

    def visit(node: dict, parent_id: str | None, ancestry: set[str], prefix: list[dict]):
        if not isinstance(node, dict):
            report["invalid_path:malformed_tree_node"] += 1
            return
        message_id = node.get("message_id")
        if not isinstance(message_id, str):
            report["invalid_path:missing_message_id"] += 1
            return
        if message_id in ancestry:
            report["cycle_paths"] += 1
            report["invalid_path:cycle"] += 1
            return
        flat = message_index.get(message_id)
        if flat is None:
            report["missing_message_references"] += 1
            report["invalid_path:missing_message_reference"] += 1
            return
        if flat.get("message_tree_id") != tree_id:
            report["invalid_path:tree_id_mismatch"] += 1
            return
        expected_parent = flat.get("parent_id")
        nested_parent = node.get("parent_id")
        if parent_id is None:
            if expected_parent not in (None, ""):
                report["invalid_parent_references"] += 1
                report["invalid_path:root_has_parent"] += 1
                return
        elif expected_parent != parent_id or nested_parent not in (None, parent_id):
            report["invalid_parent_references"] += 1
            report["invalid_path:parent_mismatch"] += 1
            return
        if not isinstance(flat.get("text"), str) or flat.get("role") not in {"prompter", "assistant"}:
            report["invalid_path:invalid_flat_message"] += 1
            return
        if node.get("text") != flat.get("text"):
            report["tree_flat_text_mismatches"] += 1
        if node.get("role") != flat.get("role"):
            report["tree_flat_role_mismatches"] += 1
            report["invalid_path:role_mismatch"] += 1
            return
        role = "user" if flat["role"] == "prompter" else "assistant"
        message = {
            "role": role,
            "content": flat["text"],
            "_lang": flat.get("lang") or node.get("lang"),
            "_deleted": bool(flat.get("deleted", node.get("deleted", False))),
            "_review_result": flat.get("review_result", node.get("review_result")),
            "_message_id": message_id,
        }
        next_path = prefix + [message]
        replies = node.get("replies", [])
        if not isinstance(replies, list):
            report["invalid_path:replies_not_list"] += 1
            return
        next_ancestry = set(ancestry)
        next_ancestry.add(message_id)
        if not replies:
            paths.append(next_path)
            return
        for reply in replies:
            visit(reply, message_id, next_ancestry, next_path)

    visit(root, None, set(), [])
    return paths


def _public_messages(path: list[dict]) -> list[dict[str, str]]:
    return [{"role": message["role"], "content": message["content"]} for message in path]


def _path_language(path: list[dict], report: Counter) -> tuple[str | None, str | None]:
    langs = []
    missing = False
    for message in path:
        language = message.get("_lang")
        if not isinstance(language, str) or not language.strip():
            missing = True
        else:
            langs.append(language.strip())
    if missing:
        report["paths_with_missing_language_metadata"] += 1
    unique = sorted(set(langs))
    if missing:
        return None, "missing_language_metadata"
    if unique == ["en"]:
        return "en", None
    if len(unique) == 1:
        return unique[0], None
    return "+".join(unique), None


def _valid_role_sequence(messages: list[dict[str, str]]) -> bool:
    return bool(messages and messages[0]["role"] == "user" and
                messages[-1]["role"] == "assistant" and
                all(message["role"] != messages[index - 1]["role"]
                    for index, message in enumerate(messages) if index > 0))


def _normalize_for_near_duplicate(messages: list[dict[str, str]]) -> str:
    normalized = [{"role": message["role"],
                   "content": " ".join(message["content"].casefold().split())}
                  for message in messages]
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load_nepali_fingerprints(nepali_dir: Path, report: Counter) -> tuple[set[str], set[str]]:
    exact: set[str] = set()
    normalized: set[str] = set()
    for split in ("train", "validation"):
        path = nepali_dir / f"{split}.jsonl"
        if not path.is_file():
            report["nepali_fingerprint_files_missing"] += 1
            continue
        with path.open("r", encoding="utf-8") as source:
            for line in source:
                try:
                    row = json.loads(line)
                    messages = row["messages"]
                    if not isinstance(messages, list):
                        continue
                    public = [{"role": item["role"], "content": item["content"]} for item in messages]
                    exact.add(conversation_fingerprint(public))
                    normalized.add(hashlib.sha256(_normalize_for_near_duplicate(public).encode("utf-8")).hexdigest())
                except (json.JSONDecodeError, KeyError, TypeError):
                    report["malformed_nepali_records"] += 1
    return exact, normalized


def _assign_tree_split(tree_id: str, seed: int, validation_fraction: float) -> str:
    value = int.from_bytes(hashlib.sha256(f"{seed}:{tree_id}".encode("utf-8")).digest()[:8], "big")
    return "validation" if value / 2**64 < validation_fraction else "train"


def _percentiles(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "minimum": None, "maximum": None, "average": None,
                "median": None, "percentiles": {}}
    ordered = sorted(values)

    def nearest_rank(p: float) -> int:
        return ordered[max(0, min(len(ordered) - 1, int((len(ordered) - 1) * p + 0.5)))]

    from statistics import median
    return {"count": len(ordered), "minimum": ordered[0], "maximum": ordered[-1],
            "average": sum(ordered) / len(ordered), "median": median(ordered),
            "percentiles": {f"p{int(p * 100)}": nearest_rank(p) for p in (0.25, 0.5, 0.75, 0.90, 0.95, 0.99)}}


def prepare_oasst1(messages_path: Path, trees_path: Path, nepali_dir: Path,
                   output_dir: Path, seed: int = 42, validation_fraction: float = 0.05,
                   context_length: int = 1024, sample_count: int = 30) -> dict:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    tokenizer = LiteralSafeTokenizer()
    report = Counter()
    message_index = load_message_index(messages_path, report)
    report["unique_source_messages"] = len(message_index)
    nepali_exact, nepali_normalized = _load_nepali_fingerprints(nepali_dir, report)
    report["unique_nepali_conversation_fingerprints"] = len(nepali_exact)

    candidates = {"train": [], "validation": []}
    source_tree_records = 0
    tree_states = Counter()
    english_preclean_lengths: list[int] = []
    preclean_over_context = 0
    reconstructed_path_count = 0
    language_excluded = Counter()
    sample_reservoir: list[dict] = []
    sample_rng = random.Random(seed)
    valid_english_seen = 0

    for line_number, tree, parse_error in iter_gzip_jsonl(trees_path, report):
        source_tree_records += 1
        if parse_error:
            report["malformed_tree_records"] += 1
            continue
        if not isinstance(tree, dict):
            report["malformed_tree_records"] += 1
            continue
        tree_states[str(tree.get("tree_state", "MISSING"))] += 1
        paths = reconstruct_tree_paths(tree, message_index, report)
        report["reconstructed_paths"] += len(paths)
        reconstructed_path_count += len(paths)
        tree_id = tree["message_tree_id"]
        split = _assign_tree_split(tree_id, seed, validation_fraction)
        for path in paths:
            language, language_reason = _path_language(path, report)
            if language_reason:
                report[f"excluded:{language_reason}"] += 1
                continue
            if language != "en":
                language_excluded[language or "unknown"] += 1
                report["non_english_paths_excluded"] += 1
                continue
            public = _public_messages(path)
            if not _valid_role_sequence(public):
                roles = [message["role"] for message in public]
                alternates = bool(roles and roles[0] == "user" and
                                  all(roles[index] != roles[index - 1]
                                      for index in range(1, len(roles))))
                if alternates and roles[-1] == "user":
                    report["invalid_path:incomplete_final_user_turn"] += 1
                else:
                    report["invalid_path:invalid_role_sequence"] += 1
                continue
            if any(message["_deleted"] for message in path):
                report["excluded:deleted_message_in_path"] += 1
                continue
            if any(message["_review_result"] is False for message in path):
                report["excluded:negative_review_in_path"] += 1
                continue
            fingerprint = conversation_fingerprint(public)
            report["valid_english_conversations"] += 1
            valid_english_seen += 1
            special_count_before = tokenizer.literal_special_text_encounters
            token_length = conversation_token_length(public, tokenizer)
            if tokenizer.literal_special_text_encounters > special_count_before:
                report["excluded:literal_reserved_token_spelling"] += 1
                report["literal_reserved_token_paths_excluded"] += 1
                continue
            english_preclean_lengths.append(token_length)
            if token_length > context_length:
                preclean_over_context += 1
            candidates[split].append({"messages": public, "tree_id": tree_id,
                                      "leaf_id": path[-1]["_message_id"],
                                      "fingerprint": fingerprint,
                                      "source_token_length": token_length})
        if source_tree_records % 5000 == 0:
            print(f"Inspected {source_tree_records:,} trees; reconstructed {reconstructed_path_count:,} paths", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    nepali_duplicate_count = 0
    cross_split_duplicate_count = 0
    duplicate_oasst_count = report["duplicate_exact_paths"]
    output_path_fingerprints: set[str] = set()
    written_train_fingerprints: set[str] = set()
    written_validation_fingerprints: set[str] = set()
    written_train_chunk_fingerprints: set[str] = set()
    written_validation_chunk_fingerprints: set[str] = set()
    near_duplicate_seen: set[str] = set()
    output_lengths: list[int] = []
    output_counts = Counter()
    split_counts = Counter()
    split_source_trees = {"train": set(), "validation": set()}
    sample_seen = 0
    sample_reservoir = []

    for split in ("train", "validation"):
        destination_path = output_dir / f"{split}.jsonl"
        with destination_path.open("w", encoding="utf-8", newline="\n") as destination:
            for candidate in candidates[split]:
                messages = candidate["messages"]
                fingerprint = candidate["fingerprint"]
                if fingerprint in nepali_exact:
                    nepali_duplicate_count += 1
                    report["duplicate_against_nepali"] += 1
                    continue
                if split == "validation" and fingerprint in written_train_fingerprints:
                    cross_split_duplicate_count += 1
                    report["cross_split_duplicates_removed"] += 1
                    continue
                if fingerprint in output_path_fingerprints:
                    if split == "validation" and fingerprint in written_validation_fingerprints:
                        report["duplicate_exact_paths"] += 1
                    elif split == "train":
                        report["duplicate_exact_paths"] += 1
                    else:
                        cross_split_duplicate_count += 1
                        report["cross_split_duplicates_removed"] += 1
                    continue
                normalized_hash = hashlib.sha256(_normalize_for_near_duplicate(messages).encode("utf-8")).hexdigest()
                if normalized_hash in near_duplicate_seen and normalized_hash != fingerprint:
                    report["possible_near_duplicate_paths"] += 1
                near_duplicate_seen.add(normalized_hash)

                chunks, split_reason = split_at_turn_boundaries(messages, tokenizer, context_length)
                if split_reason:
                    report["excluded_long_conversations"] += 1
                    report[f"excluded_long_reason:{split_reason}"] += 1
                    continue
                output_path_fingerprints.add(fingerprint)
                (written_train_fingerprints if split == "train" else written_validation_fingerprints).add(fingerprint)
                if len(chunks) > 1:
                    report["split_conversations"] += 1
                    report["additional_split_chunks"] += len(chunks) - 1
                split_source_trees[split].add(candidate["tree_id"])
                for chunk_index, chunk in enumerate(chunks):
                    chunk_fingerprint = conversation_fingerprint(chunk)
                    if split == "validation" and chunk_fingerprint in written_train_chunk_fingerprints:
                        report["cross_split_duplicate_chunks_removed"] += 1
                        continue
                    written_current_chunks = (written_train_chunk_fingerprints if split == "train"
                                              else written_validation_chunk_fingerprints)
                    if chunk_fingerprint in written_current_chunks:
                        report["duplicate_output_chunks_removed"] += 1
                        continue
                    written_current_chunks.add(chunk_fingerprint)
                    path_id = f"{candidate['tree_id']}:{candidate['leaf_id']}"
                    if len(chunks) > 1:
                        path_id += f":{chunk_index}"
                    row = {"messages": chunk, "id": path_id}
                    destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                    token_length = conversation_token_length(chunk, tokenizer)
                    output_lengths.append(token_length)
                    output_counts[split] += 1
                    report[f"{split}_conversations"] += 1
                    sample_seen += 1
                    sample = {"split": split, "id": path_id,
                              "messages": [{"role": m["role"], "content": m["content"][:500]}
                                           for m in chunk[:8]]}
                    if len(sample_reservoir) < sample_count:
                        sample_reservoir.append(sample)
                    elif sample_count > 0:
                        selected = sample_rng.randrange(sample_seen)
                        if selected < sample_count:
                            sample_reservoir[selected] = sample

    report_data = {
        "source_dataset": "OpenAssistant Conversations Dataset (OASST1)",
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "source_files": {"messages": messages_path.name, "trees": trees_path.name},
        "source_message_records": report["source_message_records"],
        "unique_source_messages": report["unique_source_messages"],
        "source_conversation_trees": source_tree_records,
        "tree_states": dict(tree_states),
        "reconstructed_paths": report["reconstructed_paths"],
        "valid_english_conversations": report["valid_english_conversations"],
        "non_english_conversations_excluded": report["non_english_paths_excluded"],
        "excluded_by_language": dict(language_excluded),
        "conversations_with_missing_language_metadata": report["paths_with_missing_language_metadata"],
        "malformed_records": {
            "message_json": report["malformed_json_records"],
            "message_schema": report["malformed_message_records"],
            "tree_json": report["malformed_json_records"],
            "tree_schema": report["invalid_tree_records"],
        },
        "invalid_paths": {key.removeprefix("invalid_path:"): value
                          for key, value in report.items() if key.startswith("invalid_path:")},
        "invalid_parent_references": report["invalid_parent_references"],
        "cycle_paths": report["cycle_paths"],
        "missing_message_references": report["missing_message_references"],
        "tree_flat_text_mismatches": report["tree_flat_text_mismatches"],
        "literal_reserved_token_paths_excluded": report["literal_reserved_token_paths_excluded"],
        "duplicate_conversations": {
            "exact_duplicate_paths_removed": report["duplicate_exact_paths"],
            "cross_split_duplicates_removed": cross_split_duplicate_count,
            "duplicates_against_nepali_removed": nepali_duplicate_count,
            "possible_near_duplicate_paths_reported": report["possible_near_duplicate_paths"],
            "duplicate_output_chunks_removed": report["duplicate_output_chunks_removed"],
            "cross_split_duplicate_chunks_removed": report["cross_split_duplicate_chunks_removed"],
        },
        "split_strategy": {
            "kind": "deterministic tree-level hash split; all paths from one tree stay together",
            "reason": "The supplied flat messages and tree JSONL files contain no official train/validation field. A deterministic seeded split was used.",
            "seed": seed,
            "validation_fraction": validation_fraction,
            "official_split_metadata_found": False,
            "english_source_trees": {split: len(values) for split, values in split_source_trees.items()},
        },
        "train_conversations": output_counts["train"],
        "validation_conversations": output_counts["validation"],
        "split_conversations": report["split_conversations"],
        "additional_split_chunks": report["additional_split_chunks"],
        "excluded_long_conversations": report["excluded_long_conversations"],
        "other_exclusions": {key.removeprefix("excluded:"): value
                             for key, value in report.items() if key.startswith("excluded:") and not key.startswith("excluded_long")},
        "tokenizer": "existing tiktoken GPT-2 BPE",
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "literal_reserved_token_spellings_encoded_as_text": tokenizer.literal_special_text_encounters,
        "context_length": context_length,
        "token_lengths_before_cleaning": _percentiles(english_preclean_lengths),
        "conversations_over_context_before_cleaning": preclean_over_context,
        "token_lengths_after_cleaning": _percentiles(output_lengths),
        "conversations_over_context_after_cleaning": sum(length > context_length for length in output_lengths),
        "maximum_token_length_after_cleaning": max(output_lengths, default=None),
        "all_output_conversations_fit_context": all(length <= context_length for length in output_lengths),
        "samples_file": "samples.json",
        "outputs": {"train": "train.jsonl", "validation": "validation.jsonl"},
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(report_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "samples.json").write_text(json.dumps(sample_reservoir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_text_report(report_data, output_dir / "dataset_report.txt")
    return report_data


def write_text_report(report: dict, path: Path) -> None:
    before = report["token_lengths_before_cleaning"]
    after = report["token_lengths_after_cleaning"]
    lines = [
        "OpenAssistant OASST1 English SFT Dataset Report", "=" * 48,
        f"Source: {report['source_dataset']} ({report['source_url']})",
        f"License: {report['license']}",
        f"Message records: {report['source_message_records']:,}",
        f"Conversation trees: {report['source_conversation_trees']:,}",
        f"Reconstructed root-to-leaf paths: {report['reconstructed_paths']:,}",
        f"Valid English conversations before duplicate/length filtering: {report['valid_english_conversations']:,}",
        f"Non-English paths excluded: {report['non_english_conversations_excluded']:,}",
        f"Missing-language paths excluded: {report['conversations_with_missing_language_metadata']:,}",
        f"Train conversations: {report['train_conversations']:,}",
        f"Validation conversations: {report['validation_conversations']:,}",
        f"Long paths split: {report['split_conversations']:,} (+{report['additional_split_chunks']:,} chunks)",
        f"Long paths excluded: {report['excluded_long_conversations']:,}",
        f"Official split metadata available: {report['split_strategy']['official_split_metadata_found']}",
        f"Split strategy: {report['split_strategy']['kind']}", "",
        "Duplicates:",
    ]
    lines.extend(f"  {key}: {value:,}" for key, value in report["duplicate_conversations"].items())
    lines += ["", "Token lengths before cleaning:",
              f"  min={before['minimum']}, max={before['maximum']}, mean={before['average']}, median={before['median']}",
              f"  percentiles={before['percentiles']}",
              f"  over context={report['conversations_over_context_before_cleaning']:,}",
              "Token lengths after cleaning:",
              f"  min={after['minimum']}, max={after['maximum']}, mean={after['average']}, median={after['median']}",
              f"  percentiles={after['percentiles']}",
              f"  over context={report['conversations_over_context_after_cleaning']:,}",
              f"All output conversations fit {report['context_length']} tokens: {report['all_output_conversations_fit_context']}",
              "", "Excluded by language:"]
    lines.extend(f"  {language}: {count:,}" for language, count in report["excluded_by_language"].items())
    lines += ["", "Exclusion details:"]
    lines.extend(f"  {key}: {value:,}" for key, value in report["other_exclusions"].items())
    lines.extend(f"  invalid path {key}: {value:,}" for key, value in report["invalid_paths"].items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", type=Path, default=Path(DEFAULT_MESSAGES))
    parser.add_argument("--trees", type=Path, default=Path(DEFAULT_TREES))
    parser.add_argument("--nepali-dir", type=Path, default=Path(DEFAULT_NEPALI))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--context-length", type=int, default=GPT_CONFIG_124M["context_length"])
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.context_length < 2 or args.samples < 20:
        parser.error("context length must be >= 2 and --samples must be at least 20")
    report = prepare_oasst1(args.messages, args.trees, args.nepali_dir, args.output_dir,
                            args.seed, args.validation_fraction, args.context_length, args.samples)
    print(json.dumps({key: report[key] for key in (
        "source_message_records", "source_conversation_trees", "reconstructed_paths",
        "valid_english_conversations", "train_conversations", "validation_conversations",
        "split_conversations", "excluded_long_conversations", "all_output_conversations_fit_context")},
        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
